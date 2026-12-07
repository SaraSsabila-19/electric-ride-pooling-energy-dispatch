#!/usr/bin/env python3
"""Recover the same development pilot using conservative feasibility screening.
No source mutation, no new seeds, no change to dispatch cadence, no main authorization.
"""
from contextlib import contextmanager
from pathlib import Path
import json, math, shutil, platform
import networkx as nx
import numpy as np
import scipy
import fleets.dispatch.dispatcher as dispatcher
import fleets.dispatch.insertion as insertion
from fleets.vehicle import PassengerStop, stop_plan_masses
from fleets.dispatch.objectives import InsertionDelta
import step21_final_pilot as f
from step21_readiness import read, digest, verify_files, require

ROOT=f.ROOT
MARGIN=0.001  # seconds; conservatively retain all numerically borderline candidates
CAP=90
REPLAY=('chicago_on_22102_time_ride','chicago_on_22102_energy_learned',
        'chicago_flat_off_22104_energy_oracle','chicago_flat_off_22103_placebo',
        'ann_arbor_on_22102_time_ride','ann_arbor_off_22105_energy_oracle')
PROBE=('chicago_on_22104_time_ride','chicago_flat_off_22120_placebo',
       'ann_arbor_on_22101_time_ride','ann_arbor_on_22101_energy_learned',
       'ann_arbor_off_22101_energy_oracle','ann_arbor_on_22103_error_1000')


def distance(net,u,v):
    if u==v:return 0.0
    return float(net.trees(net.index[v])[0][net.index[u]])


def late_pickup(net,v,r,service,now):
    return now+distance(net,v.node,r.pickup_node)+service.board_dwell_s-r.arrival_s > service.max_wait_s+MARGIN


def plausible(net,v,plan,service,registry,picked,now):
    """Time/consent rejection only. Tree times approximate to well inside 1ms
    on the bounded validated networks. Surviving candidates use original exact
    evaluation and unchanged common reserve screen. Do not use on dynamic graphs.
    """
    elapsed=now;node=v.node;onboard=set(v.onboard_request_ids);starts=dict(picked)
    for stop in plan:
        r=registry[stop.request_id];dt=distance(net,node,stop.node)
        if not math.isfinite(dt):return True  # preserve original error semantics
        elapsed+=dt;node=stop.node
        if stop.kind=='pickup':
            elapsed+=service.board_dwell_s
            if elapsed-r.arrival_s>service.max_wait_s+MARGIN:return False
            starts[r.request_id]=elapsed;onboard.add(r.request_id)
            if len(onboard)>1 and any(not registry[rid].pooling_allowed for rid in onboard):return False
        else:
            direct=distance(net,r.pickup_node,r.dropoff_node)
            limit=min(service.max_ride_factor*direct,direct+service.max_extra_ride_s)
            if elapsed-starts.pop(r.request_id)>limit+MARGIN:return False
            onboard.remove(r.request_id);elapsed+=service.alight_dwell_s
    return True


def screened(original,counts,vehicle,request,*,network,service,requests,onboard_pickup_s,now_s,edge_predictor):
    kwargs=dict(network=network,service=service,requests=requests,onboard_pickup_s=onboard_pickup_s,now_s=now_s,edge_predictor=edge_predictor)
    # Opt-in for the immutable, strongly connected, bounded static networks only.
    if (type(network) is not f.scale.TreeNetwork or not getattr(network,'_recovery_screen_ok',False)
            or not 0<=now_s<=10000 or len(vehicle.planned_stops)>198):
        return original(vehicle,request,**kwargs)
    old=tuple(vehicle.planned_stops)
    if late_pickup(network,vehicle,request,service,now_s):
        counts['pairs_pruned']+=1;return ()
    registry=dict(requests);registry[request.request_id]=request;kwargs['requests']=registry
    pickup=PassengerStop(request.request_id,'pickup',request.pickup_node)
    dropoff=PassengerStop(request.request_id,'dropoff',request.dropoff_node)
    viable=[]
    for i in range(len(old)+1):
        with_pickup=old[:i]+(pickup,)+old[i:]
        for j in range(i+1,len(with_pickup)+1):
            plan=with_pickup[:j]+(dropoff,)+with_pickup[j:]
            try:stop_plan_masses(vehicle,plan)
            except ValueError:continue
            if not plausible(network,vehicle,plan,service,registry,onboard_pickup_s,now_s):
                counts['plans_pruned']+=1;continue
            viable.append((i,j,plan))
    if not viable:return ()
    baseline=insertion.evaluate_plan(vehicle,old,**kwargs)
    if len(baseline.stops)!=len(old):raise ValueError('existing plan unreachable')
    out=[]
    for i,j,plan in viable:
        evaluation=insertion.evaluate_plan(vehicle,plan,**kwargs)
        counts['plans_evaluated']+=1
        if evaluation.feasible:
            delta=InsertionDelta(evaluation.route_time_s-baseline.route_time_s,evaluation.passenger_ride_s-baseline.passenger_ride_s,evaluation.predicted_energy_wh-baseline.predicted_energy_wh)
            out.append(insertion.InsertionCandidate(plan,evaluation,delta,i,j))
    return tuple(out)


def enable(net):
    # Error margin exceeds conservative binary64 accumulated time rounding
    # for these network sizes, route length bounds and simulation horizons.
    require(len(net.nodes)<=50000 and nx.is_strongly_connected(net.graph),'screen requires bounded connected network')
    require(all(0<s.travel_time_s<=3600 for s in net.segments.values()) and math.fsum(s.travel_time_s for s in net.segments.values())<=1e6,'unsupported edge times or aggregate weight')
    net._recovery_screen_ok=True
    return net


@contextmanager
def screening():
    old=dispatcher.enumerate_insertions;counts=dict(pairs_pruned=0,plans_pruned=0,plans_evaluated=0)
    def wrapper(*a,**kw):return screened(old,counts,*a,**kw)
    dispatcher.enumerate_insertions=wrapper
    try:yield counts
    finally:dispatcher.enumerate_insertions=old


def run(net,c,nid,name,mp,mh,regen,p=None,cid=None):
    with screening() as counts:
        r=f.run(net,c,nid,name,mp,mh,regen,p,cid,cap=CAP)
    r['screen']=counts.copy();return r


def result_matches(a,b):
    return a['status']==b['status']=='completed' and f.pilot.object_hash(a['result'])==f.pilot.object_hash(b['result'])


def main():
    require(shutil.disk_usage(ROOT).free>f.scale.MIN_FREE,'less than 2 GiB free')
    old=ROOT/'results/step21/final_pilot'; om=read(old/'manifest.json');verify_files(old,om['files'])
    d=read(old/'design.json');did=f.pilot.object_hash(d);old_report=read(old/'pilot_report.json')
    require(did==om['design_sha256']==old_report['design_sha256'] and d['authorization_for_main_campaign'] is False,'old design mismatch')
    verify_files(ROOT,d['source_sha256'])
    require(d['seeds']==list(f.SEEDS) and d['arms_on']==list(f.ON) and d['arms_off']==list(f.OFF) and d['arms_flat']==list(f.FLAT),'old grid mismatch')
    require(d['versions']==dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__),'environment changed')
    sources,paths,hashes,mp,mh,_=f.work.input_data(ROOT)
    require(hashes==d['networks'] and mh==d['model_sha256'],'input mismatch')
    flat=ROOT/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml';require(digest(flat)==d['flat_sha256'],'flat mismatch')
    require(digest(ROOT/'results/step21/pooling/manifest.json')==d['prior_pool_manifest'],'pool lineage mismatch')
    historical=read(ROOT/'results/step21/preparation/candidate_cases.json')
    out=ROOT/'results/step21/recovery';out.mkdir(parents=True,exist_ok=True);runs=out/'runs';runs.mkdir(exist_ok=True)
    spec=dict(status='development_recovery_only',authorization_for_main_campaign=False,prior_manifest=digest(old/'manifest.json'),prior_design=did,script_sha256=digest(Path(__file__)),cap=CAP,replay=list(REPLAY),probe=list(PROBE),margin_s=MARGIN)
    sid=f.pilot.object_hash(spec)
    if (out/'design.json').exists():require(read(out/'design.json')==spec,'recovery design mismatch')
    else:f.pilot.atomic(out/'design.json',spec)
    # Build cases once from the same sources, as in original design.
    nets={};jobs={};cells={};caljobs=[];history={}
    def add(label,city,c,arm,regen,p=None,cid=None):
        nid=d['flat_sha256'] if city=='flat' else hashes[city];key=f'{label}_{c["seed"]}_{arm}'
        identity=f.pilot.object_hash(dict(design=did,case=c,network=nid,arm=arm,regen=regen,p=p,cal_id=cid))
        require(key not in jobs,'duplicate job')
        jobs[key]=(city,c,nid,arm,regen,p,cid,identity)
        return key
    def oldrow(key):
        path=old/'runs'/(key+'.json')
        if not path.exists():return {'status':'not_started_runtime_gate'}
        x=read(path);require(x['identity']==jobs[key][-1] and f.pilot.object_hash(x['result'])==x['result_sha256'],'old checkpoint identity mismatch: '+key)
        return x['result']
    for city in ('chicago','ann_arbor'):
        net=enable(f.scale.TreeNetwork(nx.read_graphml(paths[city],force_multigraph=True)));nets[city]=net
        cases={s:f.case_for(net,sources[city],s) for s in f.SEEDS}
        for label,arms,regen in [('on',f.ON,f.pilot.BASE.eta_regen),('off',f.OFF,0.)]:
            cell=f'{city}_{label}';cells[cell]={a:[] for a in arms}
            for c in cases.values():
                for a in arms:cells[cell][a].append(add(cell,city,c,a,regen))
        if city=='chicago':
            for i,(day,source) in enumerate(sorted(historical.items())):
                for s in f.HIST:
                    c=f.scale.subset(source,200,50,s)
                    for a in f.OFF:history[f'{day}_{s}_{a}']=add('historical_'+str(i),city,c,a,f.pilot.BASE.eta_regen)
            for s in f.CAL:caljobs.append(add('flat_cal','flat',f.case_for(net,sources[city],s),'calibrate_oracle',0.))
            ss=[oldrow(k)['result']['summary'] for k in caljobs];eligible=sum(s['placebo_diagnostics']['eligible_rounds'] for s in ss)
            p=f.calibration_probability(ss);calibration=dict(probability=p,eligible=eligible,changed=sum(s['placebo_diagnostics']['energy_changed_rounds'] for s in ss),seeds=list(f.CAL));cid=f.pilot.object_hash(calibration)
            cells['chicago_flat_off']={a:[] for a in f.FLAT}
            for c in cases.values():
                for a in f.FLAT:cells['chicago_flat_off'][a].append(add('chicago_flat_off','flat',c,a,0.,p if a=='placebo' else None,cid if a=='placebo' else None))
        net.clear_cache()
    nets['flat']=enable(f.scale.TreeNetwork(nx.read_graphml(flat,force_multigraph=True)))
    require(len(jobs)==old_report['planned_runs']==738,'planned run mismatch')
    prior={k:oldrow(k) for k in jobs};status_counts={s:sum(r['status']==s for r in prior.values()) for s in ('completed','runtime_cap','not_started_runtime_gate')}
    require(status_counts['completed']+status_counts['runtime_cap']==old_report['attempted_runs'] and status_counts['runtime_cap']==old_report['runtime_cap_count'],'prior run counts mismatch')
    print('ORIGINAL COUNTS',json.dumps(status_counts),flush=True)
    def job(k):
        city,c,nid,a,regen,p,cid,ident=jobs[k]
        def fn():
            require(shutil.disk_usage(ROOT).free>f.scale.MIN_FREE,'less than 2 GiB free')
            return run(nets[city],c,nid,a,mp,mh,regen,p,cid)
        r=f.pilot.checkpoint(runs,k,f.pilot.object_hash(dict(recovery=sid,original=ident)),fn)
        nets[city].clear_cache()
        print('RECOVERY',k,r['status'],round(r['wall_s'],2),'seconds',r['screen'],flush=True);return r
    def blocked(reason):
        f.pilot.atomic(out/'gate_report.json',dict(status='BLOCKED',reason=reason,authorization_for_main_campaign=False));print('RECOVERY BLOCKED:',reason,flush=True)
    for k in REPLAY:
        require(prior[k]['status']=='completed','replay fixture not completed: '+k)
        if not result_matches(prior[k],job(k)):blocked('exact replay failed: '+k);return
    print('EXACT REPLAYS',len(REPLAY),flush=True)
    recovered={}
    for k in PROBE:
        require(prior[k]['status']=='runtime_cap','probe was not capped: '+k)
        r=job(k);recovered[k]=r
        if r['status']!='completed':blocked('runtime probe failed: '+k);return
    print('RUNTIME PROBES',len(PROBE),flush=True)
    caps=0
    for k in jobs:
        if prior[k]['status']=='completed' or k in recovered:continue
        r=job(k);recovered[k]=r
        if r['status']!='completed':caps+=1
        if caps>=3:break
    merged={k:(recovered.get(k,r)) for k,r in prior.items()}
    crows={cell:{a:[merged[k] for k in keys] for a,keys in arms.items()} for cell,arms in cells.items()}
    prim=f.primary(crows);comp={cell:{a:f.comparison(rows['time_ride'],r) for a,r in rows.items() if a!='time_ride'} for cell,rows in crows.items()}
    counts={s:sum(r['status']==s for r in merged.values()) for s in status_counts}
    applied=[r['result']['summary']['placebo_diagnostics'] for r in crows['chicago_flat_off']['placebo'] if r['status']=='completed']
    en=sum(x['eligible_rounds'] for x in applied);ch=sum(x['placebo_changed_rounds'] for x in applied)
    calibration.update(application_completed_runs=len(applied),application_eligible=en,application_changed=ch,application_rate=ch/en if en else None)
    print('PLACEBO SIZING',json.dumps(calibration),flush=True)
    report=dict(calibration=calibration,historical_sensitivity=old_report['historical_sensitivity'],status='RECOVERY_COMPLETE_NOT_FROZEN' if counts['completed']==len(jobs) else 'RECOVERY_INCOMPLETE',authorization_for_main_campaign=False,original_counts=status_counts,merged_counts=counts,exact_replays=len(REPLAY),runtime_probes=len(PROBE),new_results=len(recovered),primary=prim,comparisons=comp,prior_manifest=spec['prior_manifest'])
    f.pilot.atomic(out/'recovery_report.json',report)
    f.pilot.atomic(out/'manifest.json',dict(design_sha256=sid,prior_manifest=spec['prior_manifest'],files={str(q.relative_to(out)):digest(q) for q in sorted(out.rglob('*.json')) if q.name!='manifest.json'}))
    print('PRIMARY SIZING',json.dumps(prim),flush=True)
    for cell,arms in comp.items():
        for a,r in arms.items():print('COMPARISON',cell,a,json.dumps(r),flush=True)
    print('MERGED COUNTS',json.dumps(counts),flush=True)
    print('STEP 21 RECOVERY',report['status'],'PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__':main()
