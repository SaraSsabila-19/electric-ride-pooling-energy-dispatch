#!/usr/bin/env python3
"""Opt-in, development-only exact memoization of built-in ranking predictors."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
import json, shutil, platform
import networkx as nx
import numpy as np
import scipy
import fleets.runner as runner
from fleets.vehicle import Vehicle
from fleets.network import RoadSegment
import step21_workload as work
import step21_scale as scale
import step20_pilot as pilot
from step21_readiness import read, digest, verify_files, require

ROOT=pilot.ROOT
CACHE_LIMIT=131072
CAP=90
ARMS=('time_ride','energy_oracle','energy_learned','error_1000')
# Fixed development design, chosen for runtime diagnostics, not energy outcomes.
JOBS=((200,50,ARMS),(400,100,ARMS[:2]),(200,20,ARMS[:2]))

def memoize_builtin(base,limit=CACHE_LIMIT):
    """Built-in pure adapters only; fixed vehicle params and per-run lifetime.
    Cache original scalar exactly, never sum or change candidate order.
    """
    if type(limit) is not int or limit<=0: raise ValueError('invalid cache limit')
    probe=None
    @lru_cache(maxsize=limit)
    def cached(segment,load): return base(probe,segment,load)
    def estimate(vehicle,segment,load):
        nonlocal probe
        if probe is None:
            p=vehicle.params
            probe=Vehicle('memo-probe','memo-probe','memo-probe',p.battery_wh/2,p)
        # The runner uses a homogeneous fleet. Other parameter identities,
        # unusual inputs and invalid loads follow the original adapter path.
        if (vehicle.params is not probe.params or type(segment) is not RoadSegment
                or type(load) is not int or not 0<=load<=probe.params.capacity):
            return base(vehicle,segment,load)
        return cached(segment,load)
    estimate.cache_info=cached.cache_info
    estimate.cache_clear=cached.cache_clear
    return estimate

@contextmanager
def optimized():
    """Scope instrumentation to one sequential simulation, restore on errors."""
    original_info=runner.build_information_predictor
    original_physics=runner.physics_edge_predictor
    caches=[]
    def wrap(base):
        p=memoize_builtin(base);caches.append(p);return p
    def info(*args,**kwargs):return wrap(original_info(*args,**kwargs))
    def physics(*args,**kwargs):return wrap(original_physics(*args,**kwargs))
    runner.build_information_predictor=info
    runner.physics_edge_predictor=physics
    try: yield caches
    finally:
        runner.build_information_predictor=original_info
        runner.physics_edge_predictor=original_physics
        for p in caches: p.cache_clear()

def measured(net,case,nid,arm,mp,mh,limit=CAP):
    net.clear_cache()
    with optimized() as caches:
        r=scale.bounded(lambda:scale.execute(net,case,nid,arm,mp,mh),limit)
        stats=[p.cache_info()._asdict() for p in caches]
    row=dict(status=r['status'],wall_s=r['wall_s'],requests=len(case['requests']),vehicles=len(case['initial_nodes']),prediction_cache=stats,routing_cache=net.stats())
    keys=('completed','rejected','onboard_at_end','unpicked_at_end','completion_rate','battery_net_depletion_wh','battery_wh_per_completed','vehicles_ever_below_reserve','dispatch_rounds','dispatch_feasible_pairs','dispatch_assignments','wait_s_picked','ride_s_completed','pooled_completed','pooling_rate_completed','pooled_vehicle_km')
    result=r.get('result',{});s=result.get('summary',{})
    row.update({k:s.get(k) for k in keys})
    if r['status']=='completed':
        row.update(summary_sha256=pilot.object_hash(s),assignment_sha256=pilot.object_hash(result['assignments']),completed_ids_sha256=pilot.object_hash(result['completed_ids']))
    return row

def verify_previous(row,old):
    if old is None or old['status']!='completed':return None
    require(row['status']=='completed','previously completed workload did not complete under new cap')
    for k in ('summary_sha256','assignment_sha256','completed_ids_sha256'):
        require(row[k]==old[k],'optimized replay mismatch: '+k)
    return True

def run_grid(net,case,city,nid,mp,mh,old,cache):
    rows={}
    for n,f,arms in JOBS:
        c=scale.subset(case,n,f,work.SEED)
        for arm in arms:
            name=f'{city}_{n}_{f}_{arm}'
            def job():
                require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free')
                print('START',name,flush=True)
                r=measured(net,c,nid,arm,mp,mh)
                r['previous_exact_match']=verify_previous(r,old.get(name))
                if r['previous_exact_match']:r['previous_wall_s']=old[name]['wall_s']
                return r
            row=cache(name,pilot.object_hash({'case':c,'arm':arm}),job)
            require(row['previous_exact_match']==verify_previous(row,old.get(name)),'saved replay mismatch')
            rows[name]=row
            print('MEMO',name,json.dumps(row),flush=True)
    return rows

def main():
    require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free')
    cases,paths,hashes,mp,mh,prior=work.input_data(ROOT)
    olddir=ROOT/'results/step21/workload';oldm=read(olddir/'manifest.json');verify_files(olddir,oldm['files'])
    oldd=read(olddir/'design.json');oldr=read(olddir/'workload_report.json')
    require(pilot.object_hash(oldd)==oldm['design_sha256']==oldr['design_sha256'],'old workload design mismatch')
    require(oldd['prior_manifest_sha256']==prior and oldd['networks']==hashes and oldd['model_sha256']==mh and oldd['seed']==work.SEED,'old workload inputs changed')
    require(oldd['authorization_for_main_campaign'] is False and oldr['authorization_for_main_campaign'] is False,'unexpected authorization')
    verify_files(ROOT,oldd['source_sha256'])
    out=ROOT/'results/step21/memo';out.mkdir(parents=True,exist_ok=True);runs=out/'runs';runs.mkdir(exist_ok=True)
    design=dict(status='development_only',authorization_for_main_campaign=False,seed=work.SEED,jobs=JOBS,cap_s=CAP,cache_limit=CACHE_LIMIT,prior_sha256=digest(olddir/'manifest.json'),networks=hashes,model_sha256=mh,script_sha256=digest(Path(__file__)),versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
    did=pilot.object_hash(design)
    if (out/'manifest.json').exists():
        m=read(out/'manifest.json');require(m['design_sha256']==did,'existing design mismatch');verify_files(out,m['files']);print('Existing verified memo audit',out);return
    if (out/'design.json').exists():require(pilot.object_hash(read(out/'design.json'))==did,'existing design mismatch')
    else:pilot.atomic(out/'design.json',design)
    def cache(k,i,f):return pilot.checkpoint(runs,k,pilot.object_hash({'design':did,'identity':i}),f)
    rows={}
    for city in ('chicago','ann_arbor'):
        net=scale.TreeNetwork(nx.read_graphml(paths[city],force_multigraph=True))
        rows.update(run_grid(net,cases[city],city,hashes[city],mp,mh,oldr['workloads'],cache));net.clear_cache()
    matches=sum(r['previous_exact_match'] is True for r in rows.values())
    require(matches==6,'expected six previously completed workload matches')
    report=dict(status='development_only',authorization_for_main_campaign=False,design_sha256=did,previous_exact_matches=matches,rows=rows,limitations=['Exact scalar caching only; event cadence and physical plant unchanged.','One reused development seed, not scientific inference.','Synthetic Ann Arbor demand; constant speed and no empirical plant residual.','Pooling diagnostics are descriptive; no scale selection on energy results.','90s cap, timeouts have no outcomes; no main authorization.'])
    pilot.atomic(out/'memo_report.json',report);pilot.atomic(out/'manifest.json',dict(design_sha256=did,files={str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*.json')) if p.name!='manifest.json'}))
    print('EXACT PREVIOUS REPLAYS',matches,flush=True);print('Outputs:',out,flush=True);print('STEP 21 MEMO AUDIT COMPLETE: PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__':main()
