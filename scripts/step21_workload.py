#!/usr/bin/env python3
"""Bounded development workload audit. No changed simulator semantics or main runs."""
import cProfile, json, pstats, platform, shutil
from pathlib import Path
import networkx as nx
import numpy as np
import scipy
import step21_scale as scale
import step20_pilot as pilot
from step21_readiness import read, digest, verify_files, require, checkpoint

ROOT=pilot.ROOT
ARMS=('time_ride','energy_oracle')
PROFILE_S=15
RUN_CAP_S=60
EXPANSION_MAX_S=30
SEED=scale.SEED+2 # reuse prior scale seed and source, not an independent trial
# Match previous 100/25 load ratio and failed 1000/100 load ratio separately.
LOADS=((4,200,50,400,100),(10,200,20,400,40))


def profile_job(fn, limit_s=PROFILE_S):
    profiler=cProfile.Profile()
    def work():
        profiler.enable()
        try: return fn()
        finally: profiler.disable()
    outcome=scale.bounded(work,limit_s)
    stats=pstats.Stats(profiler)
    def ranking(metric):
        ordered=sorted(stats.stats.items(),key=lambda p:p[1][metric],reverse=True)[:20]
        return [dict(file=str(Path(k[0]).name),line=k[1],function=k[2],primitive_calls=v[0],calls=v[1],self_s=v[2],cumulative_s=v[3]) for k,v in ordered]
    return dict(status=outcome['status'],wall_s=outcome['wall_s'],profiled=True,
                total_calls=stats.total_calls,total_self_s=stats.total_tt,
                top_self=ranking(2),top_cumulative=ranking(3))


def expansion_allowed(rows):
    return len(rows)==len(ARMS) and all(r['status']=='completed' and r['wall_s']<=EXPANSION_MAX_S for r in rows)


def measured_run(net,case,nid,arm,mp,mh,limit_s=RUN_CAP_S):
    net.clear_cache()
    r=scale.bounded(lambda:scale.execute(net,case,nid,arm,mp,mh),limit_s)
    row=dict(status=r['status'],wall_s=r['wall_s'],requests=len(case['requests']),vehicles=len(case['initial_nodes']),routing_cache=net.stats())
    keys=('completed','rejected','onboard_at_end','unpicked_at_end','completion_rate','battery_net_depletion_wh','battery_wh_per_completed','vehicles_ever_below_reserve','dispatch_rounds','dispatch_feasible_pairs','dispatch_assignments','wait_s_picked','ride_s_completed')
    s=r.get('result',{}).get('summary',{})
    row.update({k:s.get(k) for k in keys})
    if r['status']=='completed':
        row['assignment_sha256']=pilot.object_hash(r['result']['assignments'])
        row['completed_ids_sha256']=pilot.object_hash(r['result']['completed_ids'])
        row['summary_sha256']=pilot.object_hash(s)
    return row


def run_grid(net,case,city,nid,mp,mh,cache):
    rows={}
    for ratio,n,f,big,bigf in LOADS:
        previous=[]
        for size,vehicles in ((n,f),(big,bigf)):
            if size==big and not expansion_allowed(previous):
                for arm in ARMS:
                    key=f'{city}_{size}_{vehicles}_{arm}'
                    rows[key]=dict(status='not_started_runtime_gate',requests=size,vehicles=vehicles,arm=arm,ratio=ratio)
                    print('WORKLOAD',key,json.dumps(rows[key]),flush=True)
                continue
            c=scale.subset(case,size,vehicles,SEED)
            for arm in ARMS:
                key=f'{city}_{size}_{vehicles}_{arm}'
                def job():
                    require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free')
                    print('START',key,flush=True)
                    return measured_run(net,c,nid,arm,mp,mh)
                row=cache(key,pilot.object_hash({'case':c,'arm':arm}),job)
                rows[key]=dict(row,arm=arm,ratio=ratio)
                print('WORKLOAD',key,json.dumps(rows[key]),flush=True)
                if size==n: previous.append(row)
    return rows


def input_data(root):
    prior=root/'results/step21/scale'; sm=read(prior/'manifest.json'); verify_files(prior,sm['files'])
    sd=read(prior/'design.json'); require(pilot.object_hash(sd)==sm['design_sha256'],'prior scale design mismatch')
    require(sd['authorization_for_main_campaign'] is False,'unexpected authorization')
    prep=root/'results/step21/preparation'; m=read(prep/'manifest.json')
    require(digest(prep/'manifest.json')==sd['preparation_sha256'],'prior prep mismatch')
    verify_files(prep,m['outputs']);verify_files(root,m['inputs'])
    require(m['authorization_for_main_campaign'] is False,'unexpected authorization')
    c19=root/'data/processed/chicago/step19'; m19=read(c19/'manifest.json');verify_files(c19,m19['outputs'])
    modeldir=root/'data/eved/processed/step18';pilot.read_manifest(modeldir)
    lock=read(modeldir/'selection_lock.json');mp=modeldir/'learned_model.json';mh=lock['model_sha256']
    require(digest(mp)==mh==sd['model_sha256'],'model mismatch')
    hashes={'chicago':m19['outputs']['chicago.graphml'],'ann_arbor':m['outputs']['ann_arbor.graphml']}
    require(hashes==sd['networks'],'network mismatch')
    cases=read(prep/'candidate_cases.json'); source=cases[sorted(cases)[0]]
    aa=checkpoint(prior/'runs/synthetic_demand.json')['case']
    require(len(source['requests'])>=1000 and len(aa['requests'])>=1000,'candidate demand incomplete')
    paths={'chicago':c19/'chicago.graphml','ann_arbor':prep/'ann_arbor.graphml'}
    return {'chicago':source,'ann_arbor':aa},paths,hashes,mp,mh,digest(prior/'manifest.json')


def main():
    require(shutil.disk_usage(ROOT).free>scale.MIN_FREE,'less than 2 GiB free')
    cases,paths,hashes,mp,mh,prior_hash=input_data(ROOT)
    out=ROOT/'results/step21/workload';out.mkdir(parents=True,exist_ok=True);runs=out/'runs';runs.mkdir(exist_ok=True)
    # Bind the additive audit to every active simulator source file.
    src={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'src/fleets').rglob('*.py'))}
    for name in ('step21_workload.py','step21_scale.py','step20_pilot.py','step21_readiness.py'):
        src['scripts/'+name]=digest(ROOT/'scripts'/name)
    design=dict(status='development_only',authorization_for_main_campaign=False,seed=SEED,
                prior_manifest_sha256=prior_hash,model_sha256=mh,networks=hashes,source_sha256=src,
                loads=LOADS,arms=ARMS,profile_s=PROFILE_S,run_cap_s=RUN_CAP_S,expansion_max_s=EXPANSION_MAX_S,
                versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
    did=pilot.object_hash(design)
    if (out/'manifest.json').exists():
        m=read(out/'manifest.json'); require(m['design_sha256']==did,'existing workload design mismatch');verify_files(out,m['files'])
        print('Existing verified workload audit',out);print('STEP 21 WORKLOAD AUDIT COMPLETE: PROTOCOL NOT FROZEN');return
    if (out/'design.json').exists(): require(pilot.object_hash(read(out/'design.json'))==did,'existing workload design mismatch')
    else: pilot.atomic(out/'design.json',design)
    def cache(key,identity,fn):return pilot.checkpoint(runs,key,pilot.object_hash({'design':did,'identity':identity}),fn)
    report=dict(status='development_only',authorization_for_main_campaign=False,design_sha256=did,profiles={},workloads={})
    for city in ('chicago','ann_arbor'):
        net=scale.TreeNetwork(nx.read_graphml(paths[city],force_multigraph=True));case=cases[city];nid=hashes[city]
        target=scale.subset(case,1000,100,SEED)
        def job():
            net.clear_cache();print('START PROFILE',city,flush=True)
            row=profile_job(lambda:scale.execute(net,target,nid,'time_ride',mp,mh));row['routing_cache']=net.stats();return row
        profile=cache(city+'_profile',pilot.object_hash(target),job);report['profiles'][city]=profile
        print('PROFILE',city,json.dumps({k:v for k,v in profile.items() if k not in ('top_self','top_cumulative')}),flush=True)
        for row in profile['top_self'][:10]:print('HOTSPOT',city,json.dumps(row),flush=True)
        report['workloads'].update(run_grid(net,case,city,nid,mp,mh,cache));net.clear_cache()
    report['limitations']=['Profile is truncated and instrumented; timings are not comparable to unprofiled runs.','One development seed reused, not statistical evidence.','No energy-outcome-based scale gate; expansion based only on completion of the computational job and wall time.','Different request/fleet counts alter congestion and utilization; no claim of scale invariance.','Ann Arbor demand is synthetic; motion remains constant speed; deterministic plant unchanged.','Timeouts and skipped runs have no passenger or energy outcomes.','No protocol freeze, final scale selection or power calculation.']
    pilot.atomic(out/'workload_report.json',report);pilot.atomic(out/'manifest.json',{'design_sha256':did,'files':{str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*.json')) if p.name!='manifest.json'}})
    print('Outputs:',out,flush=True);print('STEP 21 WORKLOAD AUDIT COMPLETE: PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__':main()
