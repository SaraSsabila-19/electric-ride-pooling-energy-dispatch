#!/usr/bin/env python3
"""Bounded pooling diagnostics, not a main experiment or change to dispatcher."""
from contextlib import contextmanager
from collections import Counter
from pathlib import Path
import json, random, shutil, math, platform
import networkx as nx
import numpy as np
import scipy
import fleets.dispatch.dispatcher as dispatcher
import step21_memo as memo
import step21_workload as work
import step21_scale as scale
import step20_pilot as pilot
from step21_readiness import read, digest, verify_files, require

ROOT=pilot.ROOT
SEED=21170
N=80
FLEET=20
MIN_AUTH=20
CAP=90
ARMS=('time_ride','energy_oracle')

def consent_audit(case):
    requests=case['requests']
    require(all(type(r['pooling_allowed']) is bool for r in requests),'invalid consent')
    counts=Counter(r['pooling_allowed'] for r in requests)
    return dict(requests=len(requests),authorized=counts[True],not_authorized=counts[False],authorized_fraction=counts[True]/len(requests) if requests else None)

def consent_case(case,seed=SEED,n=N,fleet=FLEET):
    """Conditional selected demand; no changes to observed consent, OD, time."""
    consent_audit(case)
    eligible=sorted((r for r in case['requests'] if r['pooling_allowed']),key=lambda r:r['trip_id'])
    if len(eligible)<n:return None
    chosen=random.Random(seed).sample(eligible,n)
    return dict(case,seed=seed,requests=sorted(chosen,key=lambda r:(r['arrival_s'],r['trip_id'])),initial_nodes=case['initial_nodes'][:fleet],demand_source=case.get('demand_source','unspecified')+'; authorized-only selected subset, not representative')

def anchors(net,case,n=40,seed=SEED,max_s=600):
    """Predeclared duration-only eligibility; independent of energy outcomes."""
    ordered=sorted(case['requests'],key=lambda r:r['trip_id']);random.Random(seed).shuffle(ordered)
    result=[]
    for r in ordered:
        if r['pickup_node']==r['dropoff_node']:continue
        direct=math.fsum(s.travel_time_s for s in net.route_segments(r['pickup_node'],r['dropoff_node']))
        if 120<=direct<=max_s:result.append(r)
        if len(result)==n:break
    require(len(result)==n,f'insufficient eligible OD templates (120-{max_s} modeled seconds)')
    return result

def waves(case,templates,seed=SEED,fleet=FLEET):
    """80 artificial opt-in requests, two 40-request waves, identical OD pairs."""
    require(len(templates)==2*fleet,'two waves need 2*fleet templates')
    rs=[]
    for i,r in enumerate(templates):
        for j in range(2):
            rs.append(dict(trip_id=f'synthetic-pair-{i}-{j}',pickup_node=r['pickup_node'],dropoff_node=r['dropoff_node'],arrival_s=float(900+1800*(i//fleet)),pooling_allowed=True,template_id=r['trip_id']))
    return dict(seed=seed,requests=rs,initial_nodes=case['initial_nodes'][:fleet],stations=case['stations'],arrival_window_s=3600,horizon_s=5400,demand_source='synthetic controlled paired waves; 100% constructed opt-in; OD templates only; not observed demand')

def positive(case,template,consent=True):
    p=template['pickup_node'];q=template['dropoff_node']
    return dict(seed=SEED,requests=[dict(trip_id=f'control-{j}',pickup_node=p,dropoff_node=q,arrival_s=0.,pooling_allowed=consent if j==1 else True) for j in range(2)],initial_nodes=[p],stations=[p],arrival_window_s=3600,horizon_s=5400,demand_source='synthetic one-vehicle consent control')

def shared_new_leg(vehicle,request,candidate):
    # Stops describe legs before the stop; count only legs carrying the NEW passenger with another.
    onboard=set(vehicle.onboard_request_ids)
    for t in candidate.evaluation.stops:
        if request.request_id in onboard and t.passengers_before>=2 and any(s.distance_m>0 for s in t.segments):return True
        if t.stop.kind=='pickup':onboard.add(t.stop.request_id)
        else:onboard.remove(t.stop.request_id)
    return False

@contextmanager
def instrument():
    original=dispatcher.enumerate_insertions
    counts=Counter()
    def measured(vehicle,request,*args,**kwargs):
        result=original(vehicle,request,*args,**kwargs)
        counts['evaluated_pairs']+=1
        if vehicle.onboard_request_ids or vehicle.planned_stops:counts['committed_vehicle_pairs']+=1
        if result:counts['service_feasible_pairs']+=1
        if result and request.pooling_allowed and (vehicle.onboard_request_ids or vehicle.planned_stops):
            if any(shared_new_leg(vehicle,request,c) for c in result):counts['service_feasible_shared_pairs']+=1
        return result
    dispatcher.enumerate_insertions=measured
    try:yield counts
    finally:dispatcher.enumerate_insertions=original

def run(net,case,nid,arm,mp,mh,cap=CAP):
    net.clear_cache()
    with instrument() as counts:
        with memo.optimized():
            outcome=scale.bounded(lambda:scale.execute(net,case,nid,arm,mp,mh),cap)
    s=outcome.get('result',{}).get('summary',{})
    keys=('requests','completed','rejected','onboard_at_end','unpicked_at_end','completion_rate','pooled_completed','pooling_rate_completed','pooled_vehicle_km','passenger_km','battery_net_depletion_wh','battery_wh_per_completed','vehicles_ever_below_reserve','wait_s_picked','ride_s_completed')
    row={k:s.get(k) for k in keys}
    row.update(status=outcome['status'],wall_s=outcome['wall_s'],input_requests=len(case['requests']),vehicles=len(case['initial_nodes']),diagnostics={k:counts[k] for k in ('evaluated_pairs','committed_vehicle_pairs','service_feasible_pairs','service_feasible_shared_pairs')},diagnostics_partial=outcome['status']!='completed')
    if s:row['summary_sha256']=pilot.object_hash(s)
    return row

def main():
    require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free')
    cases,paths,hashes,mp,mh,prior=work.input_data(ROOT)
    old=ROOT/'results/step21/memo';m=read(old/'manifest.json');verify_files(old,m['files']);d=read(old/'design.json');r=read(old/'memo_report.json')
    require(pilot.object_hash(d)==m['design_sha256']==r['design_sha256'] and r['previous_exact_matches']==6,'memo lineage mismatch')
    require(d['networks']==hashes and d['model_sha256']==mh and r['authorization_for_main_campaign'] is False,'memo inputs mismatch')
    out=ROOT/'results/step21/pooling';out.mkdir(parents=True,exist_ok=True);runs=out/'runs';runs.mkdir(exist_ok=True)
    src={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src/fleets').rglob('*.py'))}
    for name in ('step21_pooling.py','step21_memo.py','step21_scale.py','step21_workload.py','step20_pilot.py','step21_readiness.py'):src['scripts/'+name]=digest(ROOT/'scripts'/name)
    design=dict(status='development_only',authorization_for_main_campaign=False,seed=SEED,n=N,fleet=FLEET,min_authorized=MIN_AUTH,cap=CAP,arms=ARMS,prior_manifest_sha256=prior,memo_manifest_sha256=digest(old/'manifest.json'),model_sha256=mh,networks=hashes,source_sha256=src,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
    did=pilot.object_hash(design)
    if (out/'manifest.json').exists():
        previous=read(out/'manifest.json');require(previous['design_sha256']==did,'existing design differs');verify_files(out,previous['files']);print('Existing verified pooling audit',out);return
    if (out/'design.json').exists():require(pilot.object_hash(read(out/'design.json'))==did,'existing design differs')
    else:pilot.atomic(out/'design.json',design)
    report=dict(status='development_only',authorization_for_main_campaign=False,design_sha256=did,consent={},rows={})
    prep=ROOT/'results/step21/preparation'
    for key,c in sorted(read(prep/'candidate_cases.json').items()):
        a=consent_audit(c);report['consent']['chicago_window_'+key]=a;print('CONSENT','chicago_window_'+key,json.dumps(a),flush=True)
    for city in ('chicago','ann_arbor'):
        net=scale.TreeNetwork(nx.read_graphml(paths[city],force_multigraph=True));case=cases[city]
        audit=dict(full_candidate=consent_audit(case),previous_200=consent_audit(scale.subset(case,200,50,work.SEED)),previous_400=consent_audit(scale.subset(case,400,100,work.SEED)))
        report['consent'][city]=audit;print('CONSENT',city,json.dumps(audit),flush=True)
        templates=anchors(net,case);control=anchors(net,case,n=1,max_s=360)[0]
        scenarios={'positive':positive(case,control),'negative':positive(case,control,False),'paired_waves':waves(case,templates)}
        available=audit['full_candidate']['authorized']; n=min(N,available)
        selected=consent_case(case,n=n,fleet=math.ceil(n/4)) if n>=MIN_AUTH else None
        if selected is not None:scenarios['authorized_subset']=selected
        else:report['rows'][city+'_authorized_subset']=dict(status='insufficient_authorized_requests',required=MIN_AUTH,available=available);print('POOLING',city+'_authorized_subset',json.dumps(report['rows'][city+'_authorized_subset']),flush=True)
        for name,c in scenarios.items():
            for arm in (('time_ride',) if name in ('positive','negative') else ARMS):
                key=f'{city}_{name}_{arm}'
                def job():
                    require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free');print('START',key,flush=True);return run(net,c,hashes[city],arm,mp,mh)
                row=pilot.checkpoint(runs,key,pilot.object_hash({'design':did,'case':c,'arm':arm}),job);report['rows'][key]=row
                print('POOLING',key,json.dumps(row),flush=True)
                if name=='positive':require(row['status']=='completed' and row['completed']==2 and row['pooled_completed']==2 and row['pooled_vehicle_km']>0,'positive pooling control failed')
                if name=='negative':require(row['status']=='completed' and row['completed']==2 and row['pooled_completed']==0 and row['pooled_vehicle_km']==0,'negative consent control failed')
        net.clear_cache()
    report['limitations']=['Development-only; no test or main seeds.','Synthetic paired waves deliberately construct opt-in and identical OD, not evidence of observed pooling prevalence.','Authorized-only subset, if available, is consent-selected and not representative; Ann Arbor always synthetic.','Service-feasible shared-pair counts are before common battery screening, repeated across rounds, not unique pairs or assignments.','Same dispatch and constant-speed plant as prior development; no motion or empirical residual validation.','Runtime caps preserve unknown outcomes.']
    pilot.atomic(out/'pooling_report.json',report);pilot.atomic(out/'manifest.json',dict(design_sha256=did,files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*.json')) if p.name!='manifest.json'}))
    print('Outputs:',out,flush=True);print('STEP 21 POOLING AUDIT COMPLETE: PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__':main()
