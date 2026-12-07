#!/usr/bin/env python3
"""Post hoc A2–A5: additive sensitivity studies; frozen results are read-only."""
import argparse, json, math, random, time
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch
import networkx as nx
import step24a_comparator as x
import step24_evidence as ev
from step21_readiness import read, digest, require, verify_files
from fleets.motion import StopToStopNetwork
from fleets.charging import ReserveScreen
from fleets.energy.information import InformationPolicy
from fleets.runner import run_simulation

a=x.a; m=x.m; f=m.f; p=x.p; ROOT=m.ROOT
OUT='results/step24/amendments_A2_A5_v1'
A1='results/step24/amendment_A1_v1'
MAIN='results/step22/main'
W={'w005':.05,'w010':.10,'w020':.20,'w050':.50,'w075':.75,'time_ride_implied':x.derive()['beta_ride']}
SWEEP={'chicago_flat_off':('w005','w010','w020','w050','w075'), 'chicago_on':('time_only','time_ride_implied','w050'), 'ann_arbor_on':('time_only','time_ride_implied','w050')}
LOW=('time_ride','time_ride_implied','energy_oracle','energy_learned')
HIST=('time_ride','time_only','time_ride_implied','energy_oracle','energy_learned')
MOTION=('time_ride','energy_oracle')
S2=tuple(range(310001,310361)); S3=S2[:30]; S4=tuple(range(340001,340013)); S5=tuple(range(350001,350031))
CAP={'A2':90,'A3':180,'A4':300,'A5':180}
CITY=('chicago','ann_arbor')

def grid():
    g=[]
    def add(stage,cell,city,seed,arms,regen,soc=.8,dynamic=False,load=80,day=None):
        for arm in arms:
            g.append(dict(stage=stage,cell=cell,city=city,seed=seed,arm=arm,regen=regen,soc=soc,dynamic=dynamic,load=load,day=day,key=f'{stage}_{cell}_{seed}_{arm}'))
    for cell,arms in SWEEP.items():
        for seed in S2:add('A2',cell,'ann_arbor' if cell.startswith('ann') else 'chicago',seed,arms,0. if cell.endswith('_off') else p.BASE.eta_regen)
    for city in CITY:
        for seed in S3:add('A3',city+'_low_soc',city,seed,LOW,p.BASE.eta_regen,.32)
    for city in CITY:
        for dynamic in (False,True):
            for regen in (0.,p.BASE.eta_regen):
                cell=f'{city}_{"stop" if dynamic else "steady"}_{"on" if regen else "off"}'
                for seed in S4:add('A4',cell,city,seed,MOTION,regen,dynamic=dynamic,load=24)
    for day in (0,1):
        for load in (80,200):
            for seed in S5:add('A5',f'window{day+1}_{load}', 'chicago',seed,HIST,p.BASE.eta_regen,load=load,day=day)
    require(len(g)==4992 and len({j['key'] for j in g})==len(g),'grid count/duplicate')
    return g

@contextmanager
def arms():
    original=f.arm
    def arm(name,mp,mh,p_=None,cal_id=None):
        if name in W:return replace(p.STANDARD,beta_ride=W[name]),InformationPolicy('physics'),None
        return original(name,mp,mh,p_,cal_id)
    with patch.object(f,'arm',arm):yield

class DynamicTree(StopToStopNetwork,f.scale.TreeNetwork):
    """Native stop profiles, exact static time-tree routing with native tie fallback."""
    def __init__(self,graph):
        self._motion_parameters=(p.BASE.accel_max,p.BASE.brake_max,1.)
        f.scale.TreeNetwork.__init__(self,graph)
        self.reference=StopToStopNetwork(graph,accel_mps2=p.BASE.accel_max,brake_mps2=p.BASE.brake_max,max_step_s=1.)
    def route_audit(self,cases):
        pairs=[]
        for c in cases:
            for r in c['requests'][::2][:4]:pairs.append((r['pickup_node'],r['dropoff_node']))
        for u,v in pairs:require(self.route_segments(u,v)==self.reference.route_segments(u,v),'dynamic route mismatch')
        self.clear_cache();return len(pairs)


def historical_case(source,n,seed):
    # Draw from the already mapped 1000-trip historical window, no consent edits.
    r=random.Random(seed);rows=r.sample(sorted(source['requests'],key=lambda z:z['trip_id']),n)
    nodes=random.Random(seed+7919).sample(sorted(source['initial_nodes']),n//4)
    return dict(source,seed=seed,requests=sorted(rows,key=lambda z:(z['arrival_s'],z['trip_id'])),initial_nodes=nodes)

@contextmanager
def count_reserve():
    old=ReserveScreen.__call__; counts={'reserve_screen_calls':0,'reserve_screen_rejections':0}
    def call(self,*args,**kwargs):
        yes=old(self,*args,**kwargs);counts['reserve_screen_calls']+=1;counts['reserve_screen_rejections']+=int(not yes);return yes
    with patch.object(ReserveScreen,'__call__',call):yield counts


def config(j,c,nid,mp,mh):
    params=replace(p.BASE,eta_regen=j['regen']);d,info,placebo=f.arm(j['arm'],mp,mh)
    cfg=f.RunConfig(c['seed'],params,p.SERVICE,d,f.EnergyParams('physics','physics','none',0),nid,{'phase':'step24_post_hoc_A2_A5','stage':j['stage'],'cell':j['cell'],'input_sha256':p.object_hash(c),'network_sha256':nid,'initial_soc_fraction':j['soc'],'dynamic':j['dynamic']})
    return cfg,info,placebo


def execute(j,c,nid,mp,mh,net):
    cfg,info,placebo=config(j,c,nid,mp,mh);params=cfg.vehicle
    rs=[f.RideRequest(r['trip_id'],r['pickup_node'],r['dropoff_node'],r['arrival_s'],r['pooling_allowed']) for r in c['requests']]
    fleet=f.FleetState(c['seed'],[f.Vehicle(str(i),n,n,params.battery_wh*j['soc'],params) for i,n in enumerate(c['initial_nodes'])])
    stations=[f.ChargingStation(n,36000,.9) for n in c['stations']]
    with count_reserve() as counts:
        result=run_simulation(cfg,fleet,net,rs,horizon_s=c['horizon_s'],stations=stations,charging_policy=p.CHARGE,trace=True,information_policy=info,placebo_policy=placebo)
    s=result.summary;arrivals={r.request_id:r.arrival_s for r in rs};picked={};dropped={};assign={}
    for e in result.events:
        k=e['kind'];rid=e.get('request_id')
        if k=='assignment':require(rid not in assign,'duplicate assignment');assign[rid]=e['vehicle_id']
        if k=='pickup':
            require(rid not in picked and assign[rid]==e['vehicle_id'],'pickup identity');picked[rid]=e['time_s'];require(-1e-7<=picked[rid]-arrivals[rid]<=p.SERVICE.max_wait_s+1e-6,'wait bound')
        if k=='dropoff':require(rid in picked and rid not in dropped and assign[rid]==e['vehicle_id'],'dropoff identity');dropped[rid]=e['time_s']
    require(len(picked)==s['picked_up'] and len(dropped)==s['completed'],'event counts')
    for r in rs:
        if r.request_id in dropped:
            dt=math.fsum(e.travel_time_s for e in net.route_segments(r.pickup_node,r.dropoff_node));actual=dropped[r.request_id]-picked[r.request_id];require(-1e-7<=actual<=min(p.SERVICE.max_ride_factor*dt,dt+p.SERVICE.max_extra_ride_s)+1e-6,'ride bound')
    return dict(summary=s,completed_ids=sorted(dropped),assignment_sha256=p.object_hash(assign),reserve_counts=counts,authorized_requests=sum(r.pooling_allowed for r in rs))


def validate(row,j,c,nid,mp,mh):
    require(row['status']=='completed' and math.isfinite(row['wall_s']) and row['wall_s']>=0,'runtime incomplete')
    r=row['result'];s=r['summary'];cfg,info,placebo=config(j,c,nid,mp,mh)
    require(s['config_fingerprint']==cfg.fingerprint() and s['seed']==c['seed'],'configuration/seed mismatch')
    require(s['runner_model']==('node_event_stop_to_stop_v1' if j['dynamic'] else 'node_event_constant_speed_v1'),'motion mismatch')
    require(s['horizon_s']==c['horizon_s'] and s['vehicle_count']==len(c['initial_nodes']) and s['requests_outside_horizon']==0,'scope mismatch')
    require(s['charging_policy']==asdict(p.CHARGE),'charging mismatch')
    # Stranding in low-SOC stress is an observed adverse outcome, not discarded.
    # All original ledger, cardinality, predictor checks still apply; deficits are technical failures.
    if j['stage']=='A3':
        require(s['information_policy']==info.metadata() and s.get('placebo_policy') is None,'active policy mismatch')
        require(s['requests']==len(c['requests'])==sum(s[k] for k in ('completed','rejected','onboard_at_end','unpicked_at_end')),'request balance')
        require(abs(s['initial_battery_wh']+s['battery_added_wh']-s['battery_net_depletion_wh']-s['final_battery_wh'])<1e-4,'SOC balance')
        require(s['unaccounted_vehicle_seconds']<1e-4 and s['battery_deficit_wh']<1e-6,'time balance/deficit')
        require(s['dispatch_assignments']==s['dispatch_maximum_matches'] and s['plant_residual_wh']==0,'cardinality/plant residual')
        if info.mode=='oracle' and s['prediction_n']:require(s['prediction_mae_wh']<1e-6,'oracle/plant mismatch')
    else:p.audit_run(s,info,placebo,len(c['requests']))
    require(math.isclose(s['initial_battery_wh'],len(c['initial_nodes'])*cfg.vehicle.battery_wh*j['soc'],abs_tol=1e-5),'initial SOC mismatch')
    ids=r['completed_ids'];require(ids==sorted(set(ids)) and len(ids)==s['completed'] and set(ids)<={z['trip_id'] for z in c['requests']},'completed IDs')
    require(r['authorized_requests']==sum(z['pooling_allowed'] for z in c['requests']),'consent mismatch')
    require(0<=r['reserve_counts']['reserve_screen_rejections']<=r['reserve_counts']['reserve_screen_calls'],'reserve audit')
    require(math.isclose(s['completion_rate'],s['completed']/len(c['requests']),abs_tol=1e-12),'completion ratio')
    if s['completed']:require(math.isclose(s['battery_wh_per_completed'],s['battery_net_depletion_wh']/s['completed'],abs_tol=1e-8),'energy ratio')
    else:require(s['battery_wh_per_completed'] is None,'undefined ratio')
    p.object_hash(row)


def custom_job(path,failed,spec,j,c,mp,net):
    nid=spec['network_sha256'];mh=spec['model_sha256']
    require(not failed.exists(),'prior failure requires review')
    if path.exists():
        z=read(path);require(z['job']==spec and z['identity']==p.object_hash(spec) and z['result_sha256']==p.object_hash(z['result']),'supplementary checkpoint mismatch');row=z['result'];validate(row,j,c,nid,mp,mh);return row
    try:
        net.clear_cache()
        with f.memo.optimized(),m.rec.screening():row=f.scale.bounded(lambda:execute(j,c,nid,mp,mh,net),CAP[j['stage']])
        validate(row,j,c,nid,mp,mh)
    except Exception as e:
        m.record(failed,spec,dict(status='failure',exception_type=type(e).__name__,reason=str(e),attempt=locals().get('row')));raise ValueError('extension paused at '+j['key']) from e
    m.record(path,spec,row);return row


def a1_rows(root,plan,cases,mp):
    folder=root/A1;manifest=read(folder/'manifest.json');verify_files(folder,manifest['files']);d=read(folder/'design.json')
    require(d['seeds']==list(S2) and d['original']['protocol_sha256']==m.EXPECTED and d['original']['main_manifest_sha256']==digest(root/MAIN/'manifest.json'),'A1 lineage')
    result=[]
    for seed in S2:
        c=cases[seed];spec=m.job_spec(plan,x.CELL,seed,x.ARM,c)|dict(amendment_design_sha256=p.object_hash(d),beta_ride=W[x.ARM]);result.append(m.load(folder/'runs'/f'{x.CELL}_{seed}_{x.ARM}.json',spec,c,mp)['result'])
    return result


def contrasts(cells):
    out={};family=[]
    for cell,rr in cells.items():
        seed_lists=[[r['summary']['seed'] for r in rs] for rs in rr.values()]
        require(all(z==seed_lists[0] for z in seed_lists),'unpaired extension seeds: '+cell)
        if cell in SWEEP:
            targets=['energy_oracle']+(['energy_learned'] if cell.endswith('_on') else [])
            for b in rr:
                if b not in ('time_ride','time_only','time_ride_equivalent',*W):continue
                for target in targets:
                    if target in rr:family.append((cell,b,target))
        else:
            for target in rr:
                if target!='time_ride':out[f'{cell}:time_ride:{target}']=a.direct(cells,cell,'time_ride',target)
            if 'time_ride_implied' in rr:
                for target in ('energy_oracle','energy_learned'):
                    if target in rr:out[f'{cell}:time_ride_implied:{target}']=a.direct(cells,cell,'time_ride_implied',target)
            if 'time_only' in rr:
                for target in ('energy_oracle','energy_learned'):
                    if target in rr:out[f'{cell}:time_only:{target}']=a.direct(cells,cell,'time_only',target)
    for cell,b,target in family:
        d=a.direct(cells,cell,b,target);d['simultaneous_energy_ci']=a.summary(a.effects(cells,cell,b,target),.05/len(family))['ci'];out[f'{cell}:{b}:{target}']=d
    return out,len(family)


def main(root=ROOT,execute_runs=False):
    out=root/OUT
    with m.lock(out),m.lock(root/MAIN),m.lock(root/A1):
        plan,old,identity=a.audit(root);sources,paths,hashes,mp,mh,sh=m.f.work.input_data(root)
        require(hashes==plan['networks'] and mh==plan['model_sha256'] and sh==plan['lineage']['scale_manifest'],'input lineage')
        flat=root/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml';require(digest(flat)==plan['flat_sha256'],'flat lineage')
        histpath=root/'results/step21/preparation/candidate_cases.json';history=read(histpath);days=sorted(history);require(len(days)==2,'historical windows')
        verify_files(root/A1,read(root/A1/'manifest.json')['files'])
        require(all(len(history[d]['requests'])>=200 and len(history[d]['initial_nodes'])>=50 for d in days),'historical case inventory')
        jobs=grid();design=dict(status='POST_HOC_SUPPLEMENTARY',original=identity,a1_manifest_sha256=digest(root/A1/'manifest.json'),history_sha256=digest(histpath),history_windows=days,doc_sha256=digest(root/'docs/STEP24B_EXTENSIONS.md'),script_sha256=digest(Path(__file__)),jobs=jobs,weights=W,cap=CAP,analysis='paired descriptive intervals; A2 Bonferroni across all tested energy-vs-time contrasts; original family unchanged',missing='no replacement; failures retained; stop on technical failure; undefined ratios retained')
        designpath=out/'design.json'
        if designpath.exists():require(read(designpath)==design,'existing extension design differs')
        else:p.atomic(designpath,design)
        did=p.object_hash(design)
        print('EXTENSION DESIGN',did,'jobs',len(jobs),'windows',days,flush=True)
        require(m.budget(root,32768,len(jobs))['launch_storage_ok'],'storage budget')
        if not execute_runs:print('PREFLIGHT ONLY — no simulations launched');return
        runs=out/'runs';fails=out/'failures';runs.mkdir(exist_ok=True);fails.mkdir(exist_ok=True)
        require(not list(fails.iterdir()),'recorded failure requires review');require({q.name for q in runs.iterdir()}<={j['key']+'.json' for j in jobs},'foreign checkpoint')
        cases={};small={}
        for city in CITY:
            net=m.network(paths[city]);cases[city]={seed:f.case_for(net,sources[city],seed) for seed in S2}
            for seed,c in cases[city].items():m.validate_case(c,seed,plan)
            small[city]={seed:f.case_for(net,sources[city],seed,fleet=6) for seed in S4};net.clear_cache()
        with arms():old[x.CELL][x.ARM]=a1_rows(root,plan,cases['chicago'],mp)
        cells={k:old[k].copy() for k in SWEEP};counter=0;start=time.monotonic();net=None;current=None
        with arms():
            for j in jobs:
                stage,cell,city,seed,arm=[j[k] for k in ('stage','cell','city','seed','arm')]
                nk=(city,j['dynamic'],cell=='chicago_flat_off')
                if nk!=current:
                    if net is not None:net.clear_cache()
                    path=flat if nk[2] else paths[city]
                    net=DynamicTree(nx.read_graphml(path,force_multigraph=True)) if nk[1] else m.network(path)
                    if nk[1]:print('DYNAMIC ROUTE CHECK',city,net.route_audit(list(small[city].values())[:3]),flush=True)
                    current=nk
                c=historical_case(history[days[j['day']]],j['load'],seed) if stage=='A5' else small[city][seed] if stage=='A4' else cases[city][seed]
                nid=plan['flat_sha256'] if nk[2] else hashes[city]
                if stage in ('A2','A3'):
                    basecell=cell if stage=='A2' else city+'_on';z=read(root/MAIN/'runs'/f'{basecell}_{seed}_time_ride.json');require(z['job']['case_sha256']==p.object_hash(c),'paired original case differs')
                require(m.budget(root,32768,len(jobs)-counter)['launch_storage_ok'],'storage gate')
                path=runs/(j['key']+'.json');failed=fails/path.name
                if stage=='A2':
                    spec=m.job_spec(plan,cell,seed,arm,c)|dict(extension_design_sha256=did,beta_ride=W.get(arm,0.))
                    row=m.execute_job(path,failed,spec,c,mp,net)
                else:
                    spec=dict(extension_design_sha256=did,job=j,case_sha256=p.object_hash(c),network_sha256=nid,model_sha256=mh);row=custom_job(path,failed,spec,j,c,mp,net)
                cells.setdefault(cell,{}).setdefault(arm,[]).append(row['result']);counter+=1
                if counter%20==0 or counter==len(jobs):print('EXTENSION',counter,'/',len(jobs),j['key'],'elapsed_min',round((time.monotonic()-start)/60,2),flush=True)
        require(counter==len(jobs) and len(list(runs.glob('*.json')))==len(jobs),'incomplete extension')
        if net is not None:net.clear_cache()
        require(digest(root/MAIN/'manifest.json')==identity['main_manifest_sha256'],'original manifest changed');verify_files(root/MAIN,read(root/MAIN/'manifest.json')['files']);verify_files(root,plan['source_sha256']);require(digest(root/A1/'manifest.json')==design['a1_manifest_sha256'],'A1 manifest changed');verify_files(root/A1,read(root/A1/'manifest.json')['files'])
        comparisons,nfamily=contrasts(cells);require(nfamily==25,'unexpected sweep contrast family');metrics=[];diagnostics={}
        for cell,rr in cells.items():
            for arm,rs in rr.items():
                s=[r['summary'] for r in rs];diagnostics[cell+':'+arm]={k:a.summary([r.get(k) for r in s]) for k in ('battery_net_depletion_wh','battery_wh_per_completed','grid_charging_wh','battery_added_wh','final_battery_wh','charge_sessions','charging_loss_wh','battery_deficit_wh','battery_overflow_wh','vehicles_ever_below_reserve','stranded_vehicles','completion_rate','pooling_rate_completed','regen_before_soc_clipping_wh')};diagnostics[cell+':'+arm].update(authorized_requests=a.summary([r.get('authorized_requests') for r in rs]),reserve_rejections=a.summary([r.get('reserve_counts',{}).get('reserve_screen_rejections') for r in rs]))
                for r in rs:metrics.append(a.metric_row(cell,arm,r)|dict(authorized_requests=r.get('authorized_requests'),reserve_screen_rejections=r.get('reserve_counts',{}).get('reserve_screen_rejections'),reserve_screen_calls=r.get('reserve_counts',{}).get('reserve_screen_calls')))
        # Matched small-motion interaction; not a causal realistic traffic claim.
        motion={}
        for city in CITY:
            for mode in ('steady','stop'):
                on=a.effects(cells,f'{city}_{mode}_on','time_ride','energy_oracle');off=a.effects(cells,f'{city}_{mode}_off','time_ride','energy_oracle');motion[f'{city}:{mode}:regen_interaction']=a.summary(a.combine(on,off,weights=(1,-1)))
            for flag in ('on','off'):
                stop=a.effects(cells,f'{city}_stop_{flag}','time_ride','energy_oracle');steady=a.effects(cells,f'{city}_steady_{flag}','time_ride','energy_oracle');motion[f'{city}:{flag}:stop_minus_steady']=a.summary(a.combine(stop,steady,weights=(1,-1)))
        low={}
        for city in CITY:
            for arm in ('energy_oracle','energy_learned'):
                ref={city+'_on':{k:old[city+'_on'][k][:len(S3)] for k in ('time_ride',arm)}};v=a.effects(ref,city+'_on','time_ride',arm);l=a.effects(cells,city+'_low_soc','time_ride',arm);low[city+':'+arm]=a.summary(a.combine(l,v,weights=(1,-1)))
        report=dict(status='POST_HOC_COMPLETE',design_sha256=did,original=identity,new_jobs=counter,sweep_family=nfamily,comparisons=comparisons,diagnostics=diagnostics,motion_interactions=motion,low_soc_minus_original=low,limitations=['A2 fixed finite grid, not universal optimal weights or independent confirmation.','A3 low initial SOC stress; charging/no charging and reserve rejection evidence reported, not operational charging validation.','A4 full stop at every road graph node, including shape nodes; deliberately severe stylized stress, not calibrated traffic. Small matched 24/6 workload, 12 seeds per city; no learned dynamic predictor.','A5 two historical mapped windows, overlapping subsamples; observed OD/consent, modeled arrival jitter and simulated dispatch, not observed pooling outcomes.','All secondary intervals exploratory except descriptive simultaneous A2 family; no change to frozen six tests.'])
        rp=out/'report.json';csv=out/'run_metrics.csv';mf=out/'manifest.json'
        if mf.exists():verify_files(out,read(mf)['files']);require(read(rp)==report,'existing extension report differs')
        else:
            p.atomic(rp,report);a.write_csv(csv,metrics);p.atomic(mf,dict(status='POST_HOC_COMPLETE',files={str(q.relative_to(out)):digest(q) for q in [designpath,rp,csv,*sorted(runs.glob('*.json'))]}))
        print('EXTENSION COMPARISONS',json.dumps({k:dict(saving=v['energy']['mean'],ci=v['energy']['ci'],simultaneous=v.get('simultaneous_energy_ci'),service=v['service']['all_pass']) for k,v in comparisons.items()}),flush=True)
        print('A2–A5 COMPLETE — 4992/4992 VERIFIED; ORIGINAL 9000 UNCHANGED',flush=True)
        # Include every new and A1 checkpoint; original main run-level table and manifest remain compact.
        names,_=ev.evidence(root);am=read(root/A1/'manifest.json');names += [A1+'/'+n for n in (*am['files'],'manifest.json')];names += [OUT+'/'+n for n in (*read(mf)['files'],'manifest.json')];names += ['scripts/step24a_comparator.py','scripts/test_step24a_comparator.py','scripts/step24b_extensions.py','scripts/test_step24b_extensions.py']
        bundle=root/'results/step24/Fleets_EXTENDED_evidence.zip';expected={n:digest(root/n) for n in names};ev.verify_archive(bundle,expected) if bundle.exists() else ev.archive(root,names,bundle)
        print('EXTENDED EVIDENCE',bundle,'SHA256',digest(bundle),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args();main(execute_runs=args.execute)
