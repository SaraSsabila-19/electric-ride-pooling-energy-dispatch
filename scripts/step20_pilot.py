#!/usr/bin/env python3
"""Development-only paired pilot. Never authorizes confirmatory runs."""
from dataclasses import asdict, replace
from pathlib import Path
from functools import lru_cache
import hashlib, json, math, random, os, tempfile, platform, shutil
import numpy as np
import scipy
from scipy.stats import t, nct, norm
import networkx as nx
from step19_chicago import ROOT, BASE, SEED, sample_requests, digest, dump, require
from step17e_calibrate import read_manifest
from fleets.config import RunConfig, ServiceParams, DispatchParams, EnergyParams
from fleets.network import RoadNetwork, RoadSegment
from fleets.charging import ChargingStation, ChargingPolicy
from fleets.dispatch.insertion import RideRequest
from fleets.dispatch.placebo import PlaceboPolicy, calibration_probability
from fleets.energy.information import InformationPolicy, build_information_predictor
from fleets.energy.learned import load_model
from fleets.state import FleetState
from fleets.vehicle import Vehicle
from fleets.runner import run_simulation

CAL_SEEDS=tuple(range(20001,20011)); PILOT_SEEDS=tuple(range(21001,21031))
SENS_SEEDS=PILOT_SEEDS[:3]
SERVICE=ServiceParams(900,2,600,20,15,'stay')
CHARGE=ChargingPolicy(350,.25,.8)
STANDARD=DispatchParams(60,60,'hungarian','time_ride',0,1,1,0,100,600,4)
ENERGY=replace(STANDARD,objective='energy_weighted',alpha=1)
# Rolling-only marginal passenger load at reference speed, normalized to objective.
BETA_EQ=BASE.passenger_mass_kg*9.81*BASE.c_rr*10/BASE.eta_drive/3600*STANDARD.time_ref_s/STANDARD.energy_ref_wh
ARMS=('time_only','time_ride_equivalent','time_ride','energy_learned','energy_only','placebo','energy_oracle','error_100','error_300','error_1000')

class PilotNetwork(RoadNetwork):
    """Exact existing shortest-time routing with precomputed pair weights and bounded segment cache.
    Same graph order, weights and parallel-edge tie resolution as RoadNetwork.
    """
    def __init__(self, graph):
        super().__init__(graph)
        self.weights={(u,v):min(self._travel_time_for_attrs(a) for a in self.graph[u][v].values())
                      for u,v in self.graph.edges()}  # MultiDiGraph, parallel edges share pair
        self._segments=lru_cache(maxsize=4096)(super().route_segments)
    def shortest_time_path(self, source, target):
        key=('time',source,target)
        if key not in self._path_cache:
            if len(self._path_cache)>=8192: self._path_cache.clear()
            self._path_cache[key]=tuple(nx.shortest_path(self.graph,source,target,
                weight=lambda u,v,data:self.weights[u,v],method='dijkstra'))
        return list(self._path_cache[key])
    def route_segments(self,source,target,*,objective='time'):
        return self._segments(source,target,objective=objective)
    def clear_cache(self):
        super().clear_cache(); self._segments.cache_clear()

def inputs(net,mapped,seed):
    selected=sample_requests(mapped,24,seed)
    nodes=random.Random(seed+2).sample(sorted(net.graph.nodes),12)
    return {'seed':seed,'requests':selected,'initial_nodes':nodes,'stations':nodes[:2]}

def arm(name,model_path,model_hash,p=None,cal_id=None):
    physics=InformationPolicy('physics'); oracle=InformationPolicy('oracle')
    learned=InformationPolicy('learned',model_path=str(model_path),model_sha256=model_hash)
    if name=='time_ride': return STANDARD,physics,None
    if name=='time_only': return replace(STANDARD,objective='time_only',beta_ride=0),physics,None
    if name=='time_ride_equivalent': return replace(STANDARD,beta_ride=BETA_EQ),physics,None
    if name=='energy_learned': return ENERGY,learned,None
    if name=='energy_only': return replace(ENERGY,objective='energy_only',beta=0,beta_ride=0),learned,None
    if name=='energy_oracle': return ENERGY,oracle,None
    if name=='calibrate': return STANDARD,learned,PlaceboPolicy('calibrate',target_dispatch=ENERGY)
    if name=='placebo': return STANDARD,physics,PlaceboPolicy('apply',p,cal_id)
    if name.startswith('error_'): return ENERGY,InformationPolicy('degraded_oracle',float(name.split('_')[1])),None
    raise ValueError('unknown arm '+name)

def audit_run(s,info,placebo,n=24):
    require(s['information_policy']==info.metadata(),'wrong active predictor')
    require(s.get('placebo_policy')==(placebo.metadata() if placebo else None),'wrong placebo policy')
    require(s['requests']==n==sum(s[k] for k in ('completed','rejected','onboard_at_end','unpicked_at_end')),'request balance')
    require(abs(s['initial_battery_wh']+s['battery_added_wh']-s['battery_net_depletion_wh']-s['final_battery_wh'])<1e-4,'SOC balance')
    require(s['unaccounted_vehicle_seconds']<1e-4,'vehicle time balance')
    require(s['battery_deficit_wh']<1e-6 and s['stranded_vehicles']==0,'deficit/stranding')
    require(s['dispatch_assignments']==s['dispatch_maximum_matches'],'Hungarian cardinality')
    require(s['plant_residual_wh']==0,'unexpected empirical residual')
    if info.mode=='oracle' and s['prediction_n']:
        require(s['prediction_mae_wh']<1e-6,'oracle/plant mismatch')

def execute(net,case,network_id,name,model_path,model_hash,p=None,cal_id=None,params=BASE):
    d,info,placebo=arm(name,model_path,model_hash,p,cal_id)
    seed=case['seed']; nodes=case['initial_nodes']
    spec={'phase':'step20_development','input_sha256':object_hash(case),'network_sha256':network_id}
    config=RunConfig(seed,params,SERVICE,d,EnergyParams('physics','physics','none',0),network_id,spec)
    rs=[RideRequest(r['trip_id'],r['pickup_node'],r['dropoff_node'],r['arrival_s'],r['pooling_allowed']) for r in case['requests']]
    fleet=FleetState(seed,[Vehicle(str(i),n,n,params.battery_wh*.8,params) for i,n in enumerate(nodes)])
    stations=[ChargingStation(n,36000,.9) for n in case['stations']]
    result=run_simulation(config,fleet,net,rs,horizon_s=2700,stations=stations,charging_policy=CHARGE,
                          trace=True,information_policy=info,placebo_policy=placebo)
    s=result.summary; audit_run(s,info,placebo,len(rs))
    # Independently audit observed passenger timing (includes incomplete onboard rides only in counts).
    arrivals={r.request_id:r.arrival_s for r in rs}; picked={}; dropped={}; assignment={}
    for e in result.events:
        k=e['kind']; rid=e.get('request_id')
        if k=='assignment': require(rid not in assignment,'duplicate assignment'); assignment[rid]=e['vehicle_id']
        if k=='pickup':
            require(rid not in picked and assignment[rid]==e['vehicle_id'],'pickup mismatch')
            require(-1e-7<=e['time_s']-arrivals[rid]<=SERVICE.max_wait_s+1e-7,'wait bound')
            picked[rid]=e['time_s']
        if k=='dropoff':
            require(rid not in dropped and assignment[rid]==e['vehicle_id'],'dropoff mismatch')
            dropped[rid]=e['time_s']
    require(len(picked)==s['picked_up'] and len(dropped)==s['completed'],'trace totals')
    for r in rs:
        if r.request_id in dropped:
            direct=math.fsum(e.travel_time_s for e in net.route_segments(r.pickup_node,r.dropoff_node))
            observed=dropped[r.request_id]-picked[r.request_id]
            require(observed>=-1e-7 and observed<=min(SERVICE.max_ride_factor*direct,direct+SERVICE.max_extra_ride_s)+1e-6,'ride bound')
    return {'summary':s,'dispatch':asdict(d),'vehicle':asdict(params),'assignment_sha256':object_hash(assignment),
            'assignments':assignment,'completed_ids':sorted(dropped),'pickup_times':picked,'dropoff_times':dropped}

def object_hash(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def atomic(path,obj):
    with tempfile.NamedTemporaryFile(dir=path.parent,mode='w',delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump(obj,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno()); f.close()
            os.replace(tmp,path)
        finally:
            if tmp.exists(): tmp.unlink()

def checkpoint(directory,key,identity,fn):
    path=directory/(key+'.json')
    if path.exists():
        obj=json.loads(path.read_text());require(obj['identity']==identity and object_hash(obj['result'])==obj['result_sha256'],'checkpoint identity/hash mismatch: '+key)
        return obj['result']
    result=fn(); atomic(path,{'identity':identity,'result':result,'result_sha256':object_hash(result)})
    return result

def paired_power(sd,effect=.5,alpha=.05/6,target=.8,cap=1_000_000):
    if not math.isfinite(sd) or sd<=0: return None
    def power(n):
        crit=t.ppf(1-alpha/2,n-1); nc=effect*math.sqrt(n)/sd
        return float(nct.sf(crit,n-1,-nc)+nct.sf(crit,n-1,nc))
    lo,hi=2,2
    while True:
        value=power(hi)
        if not math.isfinite(value): return None
        if value>=target: break
        if hi==cap: return None
        lo=hi+1; hi=min(cap,hi*2)
    while lo<hi:
        mid=(lo+hi)//2
        value=power(mid)
        if not math.isfinite(value): return None
        if value>=target: hi=mid
        else: lo=mid+1
    return lo

def describe(values):
    a=np.asarray(values,dtype=float); n=len(a)
    if not n: return {'n':0,'mean':None,'sd':None,'ci95':None}
    require(np.isfinite(a).all(),'nonfinite metric')
    mean=float(a.mean()); sd=float(a.std(ddof=1)) if n>1 else None
    ci=None if sd is None else [mean-t.ppf(.975,n-1)*sd/math.sqrt(n),mean+t.ppf(.975,n-1)*sd/math.sqrt(n)]
    return {'n':n,'mean':mean,'sd':sd,'ci95':ci}

def compare(base,other):
    energy=[]; total=[]; service=[]; waits=[]; rides=[]; common=[]
    for b,a in zip(base,other,strict=True):
        x,y=b['summary'],a['summary']; require(x['seed']==y['seed'],'unpaired seed')
        if x['battery_net_depletion_wh']>0:
            total.append(100*(1-y['battery_net_depletion_wh']/x['battery_net_depletion_wh']))
        if x['battery_wh_per_completed'] is not None and x['battery_wh_per_completed']>0 and y['battery_wh_per_completed'] is not None:
            energy.append(100*(1-y['battery_wh_per_completed']/x['battery_wh_per_completed']))
        service.append(100*(y['completion_rate']-x['completion_rate']))
        common.append(len(set(b['completed_ids'])&set(a['completed_ids'])))
        for key,out in [('wait_s_picked',waits),('ride_s_completed',rides)]:
            if x[key]['mean'] is not None and y[key]['mean'] is not None: out.append(y[key]['mean']-x[key]['mean'])
    e=describe(energy); e['n_for_80pct_power_0p5pp_bonferroni6']=paired_power(e['sd']) if e['sd'] is not None and len(energy)==len(base) else None
    # Approximate equivalence sizing only (normal approximation with observed mean as assumed true effect).
    eq={}; ds=describe(service)
    for margin in (1,2,5):
        sd=ds['sd']; mu=ds['mean']; gap=margin-abs(mu)
        eq[str(margin)]=math.ceil(((norm.ppf(.95)+norm.ppf(.9))*sd/gap)**2) if sd is not None and sd>0 and gap>0 else None
    return {'per_completed_saving_pp':e,'total_fleet_saving_pp':describe(total),'completion_difference_pp':ds,
            'wait_mean_difference_s_conditional':describe(waits),'ride_mean_difference_s_conditional':describe(rides),'common_completed_count':describe(common),
            'completion_equivalence_approx_n_by_margin_pp':eq,'undefined_energy_pairs':len(base)-len(energy)}

def fixed_edge_audit(net,model_path,model_hash,seed,network_id):
    # Common preselected edge/load evaluation, not endogenous executed-edge errors or insertion deltas.
    edges=sorted(net.graph.edges(keys=True,data=True),key=lambda e:(e[0],e[1],e[2]))
    sample=random.Random(20000).sample(edges,min(512,len(edges)))
    cfg=RunConfig(seed,BASE,SERVICE,STANDARD,EnergyParams('physics','physics','none',0),network_id,{})
    modes={'oracle':InformationPolicy('oracle'),'physics':InformationPolicy('physics'),'learned':InformationPolicy('learned',model_path=str(model_path),model_sha256=model_hash),**{f'error_{v}':InformationPolicy('degraded_oracle',v) for v in (100,300,1000)}}
    pred={k:build_information_predictor(cfg,net,v) for k,v in modes.items()}; model=load_model(model_path,model_hash)
    rows=[]
    for u,v,k,a in sample:
        d=a['length']; dur=net._travel_time_for_attrs(a); z0=net.graph.nodes[u].get('elevation');z1=net.graph.nodes[v].get('elevation');g=None if z0 is None or z1 is None else (z1-z0)/d
        seg=RoadSegment(u,v,k,d,dur,g); probe=Vehicle('probe',u,u,BASE.battery_wh/2,BASE)
        support=g is not None and model.correction(d,dur,g)[1]
        for load in (0,2,4):
            vals={name:f(probe,seg,load) for name,f in pred.items()}; rows.append({'edge':[u,v,k],'load':load,'distance_m':d,'supported':bool(support),'predicted_wh':vals})
    total_km=sum(r['distance_m'] for r in rows)/1000; stats={}
    for name in modes:
        errors=[r['predicted_wh'][name]-r['predicted_wh']['oracle'] for r in rows]
        stats[name]={'mae_wh':float(np.mean(np.abs(errors))),'rmse_wh':float(np.sqrt(np.mean(np.square(errors)))),'distance_weighted_absolute_error_wh_per_km':sum(map(abs,errors))/total_km}
    return {'seed':seed,'n':len(rows),'learned_support_fraction':sum(r['supported'] for r in rows)/len(rows),'errors':stats,'rows':rows}

def main():
    require(shutil.disk_usage(ROOT).free>1024**3,'need >1 GiB free')
    parent=ROOT/'data/processed/chicago/step19'; m=json.loads((parent/'manifest.json').read_text())
    for name,sha in m['outputs'].items(): require(Path(name).name==name and digest(parent/name)==sha,'STEP19 output integrity failure: '+name)
    require(m['source_script_sha256']==digest(ROOT/'scripts/step19_chicago.py'),'STEP19 source mismatch')
    modeldir=ROOT/'data/eved/processed/step18'; read_manifest(modeldir); lock=json.loads((modeldir/'selection_lock.json').read_text()); mh=lock['model_sha256']; mp=modeldir/'learned_model.json'; load_model(mp,mh)
    require(mh==m['model_sha256'] and lock['validation_beats_distance_grade'],'model lineage/selection mismatch')
    mapped=json.loads((parent/'mapped_trips.json').read_text()); require(len(mapped)==689,'unexpected mapped demand')
    net=PilotNetwork(nx.read_graphml(parent/'chicago.graphml',force_multigraph=True)); nh=m['outputs']['chicago.graphml']
    flat=PilotNetwork(nx.read_graphml(parent/'chicago_flat_counterfactual.graphml',force_multigraph=True)); fh=m['outputs']['chicago_flat_counterfactual.graphml']
    require(set(net.graph.nodes)==set(flat.graph.nodes) and set(net.graph.edges(keys=True))==set(flat.graph.edges(keys=True)),'flat topology mismatch')
    out=ROOT/'results/step20'; out.mkdir(parents=True,exist_ok=True); cache=out/'runs'; cache.mkdir(exist_ok=True)
    sources={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src/fleets').rglob('*.py'))}; sources.update({name:digest(ROOT/name) for name in ('scripts/step20_pilot.py','scripts/step19_chicago.py','scripts/step17e_calibrate.py','scripts/step17d_eved_partitions.py')})
    design={'status':'engineering_pilot_only','step19_manifest_sha256':digest(parent/'manifest.json'),'step18_manifest_sha256':digest(modeldir/'manifest.json'),'sources':sources,'calibration_seeds':CAL_SEEDS,'pilot_seeds':PILOT_SEEDS,'sensitivity_seeds':SENS_SEEDS,'arms':ARMS,'beta_equivalent':BETA_EQ,'beta_standard':1,'service':asdict(SERVICE),'charging':asdict(CHARGE),'requests':24,'vehicles':12,'horizon_s':2700,'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'networkx':nx.__version__}}
    did=object_hash(design); plan=out/'pilot_design.json'
    if plan.exists(): require(object_hash(json.loads(plan.read_text()))==did,'existing pilot design differs; do not overwrite')
    else: atomic(plan,design)
    def run(net,case,nid,name,tag,p=None,cal_id=None,params=BASE):
        identity=object_hash({'design':did,'case':case,'network':nid,'arm':name,'p':p,'cal_id':cal_id,'params':asdict(params)})
        result=checkpoint(cache,tag,identity,lambda:execute(net,case,nid,name,mp,mh,p,cal_id,params))
        s=result['summary'];print(tag,'completed',s['completed'],'Wh',round(s['battery_net_depletion_wh'],3),flush=True);return result
    # Correction of historical STEP19 labeling omission: use exact same input and seed, now pass policies.
    c=inputs(net,mapped,SEED); require(c['requests']==json.loads((parent/'requests.json').read_text()),'STEP19 replay request mismatch')
    correction={a:run(net,c,nh,a,f'correction_{a}') for a in ('time_ride','energy_learned','energy_oracle')}
    historical=json.loads((parent/'smoke_results.json').read_text())['summaries']['time_ride']
    corrected=correction['time_ride']['summary']
    for k in ('completed','rejected','battery_net_depletion_wh','vehicle_km'):
        require(math.isclose(corrected[k],historical[k],rel_tol=1e-9,abs_tol=1e-6),'STEP19 baseline replay mismatch: '+k)
    net.clear_cache(); cal=[]
    for seed in CAL_SEEDS:
        r=run(net,inputs(net,mapped,seed),nh,'calibrate',f'cal_{seed}');cal.append(r['summary']);net.clear_cache()
    p=calibration_probability(cal); calrecord={'calibration_seeds':CAL_SEEDS,'eligible_rounds':sum(s['placebo_diagnostics']['eligible_rounds'] for s in cal),'changed_rounds':sum(s['placebo_diagnostics']['energy_changed_rounds'] for s in cal),'probability':p,'design':did};cid=object_hash(calrecord);atomic(out/'placebo_calibration.json',calrecord);print('PLACEBO CALIBRATION',json.dumps(calrecord),flush=True)
    runs={a:[] for a in ARMS}
    for seed in PILOT_SEEDS:
        case=inputs(net,mapped,seed)
        for name in ARMS:
            runs[name].append(run(net,case,nh,name,f'pilot_{seed}_{name}',p,cid) if name=='placebo' else run(net,case,nh,name,f'pilot_{seed}_{name}'))
        net.clear_cache()
    comparisons={a:compare(runs['time_ride'],rs) for a,rs in runs.items() if a!='time_ride'}
    # Limited terrain/regen diagnostics; not a fully crossed scientific pilot.
    sensitivity={}
    for label,network,nid,params in [('flat',flat,fh,BASE),('no_regen',net,nh,replace(BASE,eta_regen=0)),('flat_no_regen',flat,fh,replace(BASE,eta_regen=0))]:
        b=[];a=[]
        for seed in SENS_SEEDS:
            case=inputs(network,mapped,seed)
            b.append(run(network,case,nid,'time_ride',f'{label}_{seed}_time_ride',params=params));a.append(run(network,case,nid,'energy_oracle',f'{label}_{seed}_energy_oracle',params=params));network.clear_cache()
        sensitivity[label]=compare(b,a)
    # Fixed preselected edge panel, two independent seeds, no test-set refit.
    edge=[checkpoint(cache,f'edge_{seed}',object_hash([did,seed,nh]),lambda seed=seed:fixed_edge_audit(net,mp,mh,seed,nh)) for seed in SENS_SEEDS[:2]]
    counts=[r['summary']['placebo_diagnostics'] for r in runs['placebo']];eligible=sum(x['eligible_rounds'] for x in counts);changed=sum(x['placebo_changed_rounds'] for x in counts)
    report={'status':'pilot_complete_scientific_acceptance_pending','design_sha256':did,'step19_correction':{a:r['summary'] for a,r in correction.items()},'comparisons_vs_time_ride':comparisons,'sensitivity_3_seed':sensitivity,'placebo':{'target':p,'eligible':eligible,'changed':changed,'actual_rate':changed/eligible if eligible else None},'fixed_edge_panel':[dict((k,v) for k,v in x.items() if k!='rows') for x in edge], 'limitations':['Small 24-request/12-vehicle instance; all seeds sample one rounded historical bin; no independent second city or temporal demand windows.','Constant speed; no kinetic braking or realistic acceleration. Ground DEM grades and default speeds unvalidated.','Oracle predicts deterministic plant demand, not measured truth. Learned model is not validated for regeneration-off; not used there. No empirical plant residual injection.','Energy per completed request is a ratio with potentially different served populations; total energy and common completion counts also reported. No confirmatory tests.','Power assumes paired independent seed effects conditional on fixed mapped demand, 0.5 pp effect, 80% target, two-sided Bonferroni planning alpha=0.05/6. Zero SD/undefined endpoints not treated as proof. Equivalence margins illustrative, not approved.','Pilot size estimate is conditional on this engineering instance, not transferable to final campaign without same-scale pilot.']}
    atomic(out/'pilot_report.json',report)
    atomic(out/'manifest.json',{'design_sha256':did,'files':{str(f.relative_to(out)):digest(f) for f in sorted(out.rglob('*.json')) if f.name!='manifest.json'}})
    for a,r in comparisons.items(): print('COMPARISON',a,json.dumps(r['per_completed_saving_pp']), 'completion pp',r['completion_difference_pp']['mean'],flush=True)
    print('PLACEBO APPLICATION',json.dumps(report['placebo']),flush=True)
    print('FIXED EDGE AUDIT',json.dumps(report['fixed_edge_panel']),flush=True)
    print('Outputs:',out);print('STEP 20 PASS: engineering pilot and conditional power estimates complete; protocol and scientific acceptance pending')

if __name__=='__main__': main()
