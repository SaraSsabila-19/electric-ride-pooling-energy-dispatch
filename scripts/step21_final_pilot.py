#!/usr/bin/env python3
"""Pre-freeze sizing pilot for a proposed controlled, deterministic pooling study."""
from dataclasses import asdict, replace
from pathlib import Path
import json, math, random, shutil, platform
import numpy as np
import scipy
import networkx as nx
from fleets.config import RunConfig, EnergyParams
from fleets.vehicle import Vehicle
from fleets.state import FleetState
from fleets.dispatch.insertion import RideRequest
from fleets.dispatch.placebo import PlaceboPolicy, calibration_probability
from fleets.charging import ChargingStation
from fleets.energy.information import InformationPolicy
from fleets.runner import run_simulation
import step21_pooling as pooling
import step21_memo as memo
import step21_scale as scale
import step21_workload as work
import step20_pilot as pilot
from step21_readiness import read, digest, verify_files, require, stats

ROOT=pilot.ROOT
SEEDS=tuple(range(22101,22131))
CAL=tuple(range(22001,22011))
HIST=tuple(range(22201,22203))
CAP=90
MAX_CAPS_PER_ARM=3
ON=('time_ride','energy_oracle','energy_physics','energy_learned','error_100','error_300','error_1000')
OFF=('time_ride','energy_oracle')
FLAT=('time_ride','time_only','time_ride_equivalent','energy_oracle','oracle_only','placebo')
N=80; FLEET=20

def case_for(net,source,seed,fleet=FLEET):
    # Sample templates and starting locations independently of all energy outcomes.
    a=pooling.anchors(net,source,n=2*fleet,seed=seed)
    c=pooling.waves(source,a,seed=seed,fleet=fleet)
    c['initial_nodes']=random.Random(seed+7919).sample(sorted(source['initial_nodes']),fleet)
    return c

def arm(name,mp,mh,p=None,cal_id=None):
    if name=='energy_physics':return pilot.ENERGY,InformationPolicy('physics'),None
    if name=='oracle_only':return replace(pilot.ENERGY,objective='energy_only',beta=0,beta_ride=0),InformationPolicy('oracle'),None
    if name=='calibrate_oracle':return pilot.STANDARD,InformationPolicy('oracle'),PlaceboPolicy('calibrate',target_dispatch=pilot.ENERGY)
    return pilot.arm(name,mp,mh,p,cal_id)

def execute(net,c,nid,name,mp,mh,regen,p=None,cal_id=None):
    require(regen in (0.,pilot.BASE.eta_regen),'unsupported regen setting')
    require(name!='energy_learned' or regen==pilot.BASE.eta_regen,'learned model not validated for regen-off')
    params=replace(pilot.BASE,eta_regen=regen)
    d,info,placebo=arm(name,mp,mh,p,cal_id)
    seed=c['seed'];cfg=RunConfig(seed,params,pilot.SERVICE,d,EnergyParams('physics','physics','none',0),nid,{'phase':'step21_sizing_only','input_sha256':pilot.object_hash(c),'network_sha256':nid})
    rs=[RideRequest(r['trip_id'],r['pickup_node'],r['dropoff_node'],r['arrival_s'],r['pooling_allowed']) for r in c['requests']]
    fleet=FleetState(seed,[Vehicle(str(i),n,n,params.battery_wh*.8,params) for i,n in enumerate(c['initial_nodes'])])
    stations=[ChargingStation(n,36000,.9) for n in c['stations']]
    result=run_simulation(cfg,fleet,net,rs,horizon_s=c['horizon_s'],stations=stations,charging_policy=pilot.CHARGE,trace=True,information_policy=info,placebo_policy=placebo)
    s=result.summary;pilot.audit_run(s,info,placebo,len(rs))
    arrivals={r.request_id:r.arrival_s for r in rs};picked={};dropped={};assignments={}
    for e in result.events:
        k=e['kind'];rid=e.get('request_id')
        if k=='assignment': require(rid not in assignments,'duplicate assignment');assignments[rid]=e['vehicle_id']
        if k=='pickup':
            require(rid not in picked and assignments[rid]==e['vehicle_id'],'pickup mismatch');picked[rid]=e['time_s'];require(-1e-7<=picked[rid]-arrivals[rid]<=pilot.SERVICE.max_wait_s+1e-6,'wait bound')
        if k=='dropoff':require(rid in picked and rid not in dropped and assignments[rid]==e['vehicle_id'],'dropoff mismatch');dropped[rid]=e['time_s']
    require(len(picked)==s['picked_up'] and len(dropped)==s['completed'],'trace counts')
    for r in rs:
        if r.request_id in dropped:
            direct=math.fsum(x.travel_time_s for x in net.route_segments(r.pickup_node,r.dropoff_node));actual=dropped[r.request_id]-picked[r.request_id]
            require(-1e-7<=actual<=min(pilot.SERVICE.max_ride_factor*direct,direct+pilot.SERVICE.max_extra_ride_s)+1e-6,'ride bound')
    return {'summary':s,'completed_ids':sorted(dropped),'assignment_sha256':pilot.object_hash(assignments)}

def run(net,c,nid,name,mp,mh,regen,p=None,cal_id=None,cap=CAP):
    net.clear_cache()
    with memo.optimized():
        r=scale.bounded(lambda:execute(net,c,nid,name,mp,mh,regen,p,cal_id),cap)
    # Do not retain massive event traces or partial outcomes.
    return r

def completed(rows):return all(r['status']=='completed' for r in rows)

def comparison(base,other):
    require(len(base)==len(other),'unpaired cells')
    if not completed(base+other):return {'status':'incomplete_or_unavailable','n_expected':len(base),'n_complete_pairs':sum(completed([a,b]) for a,b in zip(base,other)),'power_n':None}
    b=[r['result'] for r in base];a=[r['result'] for r in other];x=pilot.compare(b,a)
    svc=stats([100*(y['summary']['completion_rate']-z['summary']['completion_rate']) for z,y in zip(b,a)],.90)
    x['completion_difference_pp_90ci']=svc;x['illustrative_tost_1pp_pass']=svc['ci'][0]>-1 and svc['ci'][1]<1
    x['status']='development_only';x['pooled_rate_base_mean']=float(np.mean([r['summary']['pooling_rate_completed'] or 0 for r in b]));x['pooled_rate_arm_mean']=float(np.mean([r['summary']['pooling_rate_completed'] or 0 for r in a]))
    x['power_n']=x['per_completed_saving_pp']['n_for_80pct_power_0p5pp_bonferroni6']
    return x

def runtime_gate(rows):
    return sum(r['status']=='runtime_cap' for r in rows)<MAX_CAPS_PER_ARM

def effects(base,other):
    if not completed(base+other):return None
    values=[]
    for b,a in zip(base,other,strict=True):
        x,y=b['result']['summary'],a['result']['summary'];require(x['seed']==y['seed'],'unpaired seed')
        u,v=x['battery_wh_per_completed'],y['battery_wh_per_completed']
        if u is None or u<=0 or v is None:return None
        values.append(100*(1-v/u))
    return np.asarray(values)

def power_summary(values):
    if values is None:return {'status':'undefined_or_incomplete','power_n':None}
    s=pilot.describe(values);s['power_n']=pilot.paired_power(s['sd']) if s['sd'] is not None else None;return s

def difference(x,y):return None if x is None or y is None else x-y

def primary(cells):
    f=cells['chicago_flat_off'];c=cells['chicago_on'];a=cells['ann_arbor_on'];co=cells['chicago_off'];ao=cells['ann_arbor_off']
    ce=effects(c['time_ride'],c['energy_oracle']);ae=effects(a['time_ride'],a['energy_oracle']);cf=effects(co['time_ride'],co['energy_oracle']);af=effects(ao['time_ride'],ao['energy_oracle'])
    r1=difference(ce,cf);r2=difference(ae,af)
    l1=effects(c['time_ride'],c['energy_learned']);l2=effects(a['time_ride'],a['energy_learned'])
    return {k:power_summary(v) for k,v in {'flat_oracle_vs_standard':effects(f['time_ride'],f['energy_oracle']), 'flat_oracle_vs_equivalent':effects(f['time_ride_equivalent'],f['energy_oracle']), 'flat_oracle_vs_placebo':effects(f['placebo'],f['energy_oracle']), 'network_contrast_on':difference(ae,ce), 'regen_interaction_mean_networks':None if r1 is None or r2 is None else (r1+r2)/2, 'learned_vs_standard_mean_networks':None if l1 is None or l2 is None else (l1+l2)/2}.items()}

def main():
    require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free')
    sources,paths,hashes,mp,mh,prior=work.input_data(ROOT)
    pooldir=ROOT/'results/step21/pooling';pm=read(pooldir/'manifest.json');verify_files(pooldir,pm['files']);pd=read(pooldir/'design.json');pr=read(pooldir/'pooling_report.json')
    require(pilot.object_hash(pd)==pm['design_sha256']==pr['design_sha256'] and pd['networks']==hashes and pd['model_sha256']==mh,'pooling lineage mismatch')
    require(pr['authorization_for_main_campaign'] is False,'unexpected authorization')
    for city in sources:
        for kind,expected in [('positive',2),('negative',0)]:
            row=pr['rows'][f'{city}_{kind}_time_ride'];require(row['status']=='completed' and row['pooled_completed']==expected,'pooling controls incomplete')
    verify_files(ROOT,pd['source_sha256'])
    prep=ROOT/'results/step21/preparation';historical=read(prep/'candidate_cases.json');require(len(historical)==2,'expected two Chicago windows')
    flatpath=ROOT/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml';flatsha=digest(flatpath)
    out=ROOT/'results/step21/final_pilot';out.mkdir(parents=True,exist_ok=True);runs=out/'runs';runs.mkdir(exist_ok=True)
    src={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src/fleets').rglob('*.py'))}
    for name in ('step21_final_pilot.py','step21_pooling.py','step21_memo.py','step21_scale.py','step21_workload.py','step20_pilot.py','step21_readiness.py','step21_prepare.py','step19_chicago.py'):src['scripts/'+name]=digest(ROOT/'scripts'/name)
    design=dict(status='development_sizing_only',authorization_for_main_campaign=False,scope='proposed controlled synthetic paired waves; steady speed deterministic grade recovery only',n=N,fleet=FLEET,cap_s=CAP,max_caps_per_arm=MAX_CAPS_PER_ARM,seeds=SEEDS,calibration_seeds=CAL,historical_seeds=HIST,arms_on=ON,arms_off=OFF,arms_flat=FLAT,regeneration=[0.,pilot.BASE.eta_regen],vehicle=asdict(pilot.BASE),service=asdict(pilot.SERVICE),standard=asdict(pilot.STANDARD),energy=asdict(pilot.ENERGY),beta_equivalent=pilot.BETA_EQ,charging=asdict(pilot.CHARGE),model_sha256=mh,networks=hashes,flat_sha256=flatsha,prior_pool_manifest=digest(pooldir/'manifest.json'),source_sha256=src,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
    did=pilot.object_hash(design)
    if (out/'manifest.json').exists():
        m=read(out/'manifest.json');require(m['design_sha256']==did,'existing design differs');verify_files(out,m['files']);print('Existing verified sizing pilot',out);return
    if (out/'design.json').exists():require(pilot.object_hash(read(out/'design.json'))==did,'existing design differs')
    else:pilot.atomic(out/'design.json',design)
    count=0
    def job(label,net,c,nid,name,regen,p=None,cal_id=None):
        nonlocal count
        key=f'{label}_{c["seed"]}_{name}';identity=pilot.object_hash(dict(design=did,case=c,network=nid,arm=name,regen=regen,p=p,cal_id=cal_id))
        def fn():
            require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free');return run(net,c,nid,name,mp,mh,regen,p,cal_id)
        r=pilot.checkpoint(runs,key,identity,fn);count+=1;s=r.get('result',{}).get('summary',{})
        print('SIZING',count,key,r['status'],'seconds',round(r['wall_s'],2),'completed',s.get('completed'),'pooled',s.get('pooled_completed'),'Wh',s.get('battery_net_depletion_wh'),flush=True);return r
    cells={};history={};calibration=None
    for city in ('chicago','ann_arbor'):
        net=scale.TreeNetwork(nx.read_graphml(paths[city],force_multigraph=True))
        # All paired arms and regen settings use the exact same case for a seed.
        cases={s:case_for(net,sources[city],s) for s in SEEDS}
        for label,names,regen in [('on',ON,pilot.BASE.eta_regen),('off',OFF,0.)]:
            cell=f'{city}_{label}';rows={a:[] for a in names}
            for s,c in cases.items():
                for a in names:
                    if not runtime_gate(rows[a]):rows[a].append({'status':'not_started_runtime_gate'});continue
                    rows[a].append(job(cell,net,c,hashes[city],a,regen))
            cells[cell]=rows
        if city=='chicago':
            for i,(day,source) in enumerate(sorted(historical.items())):
                for s in HIST:
                    c=scale.subset(source,200,50,s)
                    for a in OFF:history[f'{day}_{s}_{a}']=job('historical_'+str(i),net,c,hashes[city],a,pilot.BASE.eta_regen)
            cc={s:case_for(net,sources[city],s) for s in CAL}
            net.clear_cache();del net
            flat=scale.TreeNetwork(nx.read_graphml(flatpath,force_multigraph=True))
            calrows=[job('flat_cal',flat,c,flatsha,'calibrate_oracle',0.) for c in cc.values()]
            if completed(calrows):
                ss=[r['result']['summary'] for r in calrows];eligible=sum(s['placebo_diagnostics']['eligible_rounds'] for s in ss)
                if eligible:
                    p=calibration_probability(ss);calibration={'probability':p,'eligible':eligible,'changed':sum(s['placebo_diagnostics']['energy_changed_rounds'] for s in ss),'seeds':CAL};cid=pilot.object_hash(calibration)
            rows={a:[] for a in FLAT}
            for s,c in cases.items():
                for a in FLAT:
                    if a=='placebo' and calibration is None:rows[a].append({'status':'calibration_unavailable'});continue
                    if not runtime_gate(rows[a]):rows[a].append({'status':'not_started_runtime_gate'});continue
                    rows[a].append(job('chicago_flat_off',flat,c,flatsha,a,0.,p if a=='placebo' else None,cid if a=='placebo' else None))
            cells['chicago_flat_off']=rows;flat.clear_cache();del flat
        else:net.clear_cache();del net
    comparisons={cell:{a:comparison(rows['time_ride'],r) for a,r in rows.items() if a!='time_ride'} for cell,rows in cells.items()}
    if calibration is not None:
        applied=[r['result']['summary']['placebo_diagnostics'] for r in cells['chicago_flat_off']['placebo'] if r['status']=='completed'];en=sum(d['eligible_rounds'] for d in applied);ch=sum(d['placebo_changed_rounds'] for d in applied);calibration.update(application_completed_runs=len(applied),application_eligible=en,application_changed=ch,application_rate=ch/en if en else None)
        print('PLACEBO SIZING',json.dumps(calibration),flush=True)
    prim=primary(cells);print('PRIMARY SIZING',json.dumps(prim),flush=True)
    for cell,rs in comparisons.items():
        for arm_name,r in rs.items():print('COMPARISON',cell,arm_name,json.dumps(r),flush=True)
    expected=len(SEEDS)*(2*(len(ON)+len(OFF))+len(FLAT))+len(CAL)+2*len(HIST)*len(OFF)
    report=dict(status='SIZING_COMPLETE_NOT_FROZEN',authorization_for_main_campaign=False,design_sha256=did,planned_runs=expected,attempted_runs=count,calibration=calibration,primary=prim,comparisons=comparisons,historical_sensitivity={k:{'status':r['status'],'summary':r.get('result',{}).get('summary')} for k,r in history.items()},runtime_cap_count=sum(read(p)['result']['status']=='runtime_cap' for p in runs.glob('*.json')),limitations=['After three timeouts in a cell/arm, remaining trials for that arm are skipped; incomplete pairs never used for sizing.','All primary demand deliberately constructed identical OD pairs, universal synthetic opt-in, two waves; no real-world pooling prevalence claim.','Historical Chicago sensitivity is descriptive; two windows, two seeds each. Ann Arbor OD synthetic.','Steady speed deterministic grade recovery; no kinetic braking, congestion or empirical plant residual transfer; oracle is modeled truth only.','Error scales are persistent edge/load perturbation SD parameters, not realized MAE; threshold not guaranteed.','Learned predictor evaluated only with regeneration on.','Power conditional on this proposed scale; no confirmatory inference. Zero SD and incomplete/undefined pairs yield no sizing claim.','Service equivalence margins and budget require approval; no automatic main authorization.'])
    pilot.atomic(out/'pilot_report.json',report);pilot.atomic(out/'manifest.json',dict(design_sha256=did,files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*.json')) if p.name!='manifest.json'}))
    print('RUN COUNTS',count,'planned',expected,'runtime caps',report['runtime_cap_count'],flush=True);print('Outputs:',out,flush=True);print('STEP 21 SIZING COMPLETE: PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__':main()
