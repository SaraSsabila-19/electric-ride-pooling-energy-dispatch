#!/usr/bin/env python3
"""Execute the prospectively frozen STEP21 grid; no outcome-based stopping or analysis."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
import fcntl, json, math, os, shutil, time
import networkx as nx
import step21_freeze as z
from step21_readiness import read, digest, verify_files, require

f=z.f; rec=z.rec; pilot=f.pilot; ROOT=z.ROOT
EXPECTED='30a460dbd9bc16b20a675307909d8e481e0120b6c08efd766f1ce2790f1f5456'
RESERVE=2*z.GIB

@contextmanager
def lock(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'campaign.lock').open('a') as fp:
        try:fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('another STEP22 process holds the campaign lock')
        yield


def freeze(root):
    directory=root/'results/step21/freeze'; m=read(directory/'manifest.json');verify_files(directory,m['files'])
    plan=read(directory/'protocol.json')
    require(pilot.object_hash(plan)==m['protocol_sha256']==EXPECTED,'unexpected frozen protocol hash')
    require(plan['status']=='FROZEN_DESIGN' and plan['authorization_for_main_campaign'] is False,'unexpected freeze status')
    require(plan['seeds']==list(z.SEEDS)==read(directory/'seed_list.json'),'seed list mismatch')
    require(plan['job_keys']==z.grid(z.SEEDS) and plan['core_runs']==8640,'job grid mismatch')
    require(plan['cells']=={k:list(v) for k,v in z.CELLS.items()},'arm grid mismatch')
    require(plan['execution']['engine']=='step21_recover.run' and plan['execution']['runtime_cap_s']==rec.CAP==90,'engine/cap mismatch')
    verify_files(root,plan['source_sha256'])
    d,r,power,cal,largest,lineage=z.validate_evidence(root)
    require(plan['lineage']==lineage and plan['primary_power']==power and plan['placebo_calibration']==cal,'pilot lineage or statistics mismatch')
    require(plan['placebo_calibration_id']==pilot.object_hash(cal),'calibration identity mismatch')
    for field in ('networks','flat_sha256','model_sha256','versions','vehicle','service','standard','energy','charging','beta_equivalent','regeneration'):
        require(plan[field]==d[field],'frozen setting mismatch: '+field)
    for field,value in [('vehicle',asdict(pilot.BASE)),('service',asdict(pilot.SERVICE)),('standard',asdict(pilot.STANDARD)),('energy',asdict(pilot.ENERGY)),('charging',asdict(pilot.CHARGE)),('beta_equivalent',pilot.BETA_EQ)]:
        require(plan[field]==value,'active setting mismatch: '+field)
    require(plan['request_count']==f.N==80 and plan['fleet_size']==f.FLEET==20 and plan['horizon_s']==5400,'scope mismatch')
    return plan,largest,digest(directory/'manifest.json')


def budget(root,largest,remaining):
    return z.storage_budget(largest,os.statvfs(root).f_frsize,shutil.disk_usage(root).free,remaining)


def network(path):return rec.enable(f.scale.TreeNetwork(nx.read_graphml(path,force_multigraph=True)))


def validate_case(c,seed,plan):
    rs=c['requests'];require(c['seed']==seed and c['horizon_s']==plan['horizon_s'],'case identity mismatch')
    require(len(c['initial_nodes'])==len(set(c['initial_nodes']))==plan['fleet_size'],'fleet mismatch')
    require(len(rs)==len({r['trip_id'] for r in rs})==plan['request_count'],'request identities mismatch')
    require(all(r['pooling_allowed'] is True and r['pickup_node']!=r['dropoff_node'] for r in rs),'invalid constructed request')
    require(sum(r['arrival_s']==900 for r in rs)==sum(r['arrival_s']==2700 for r in rs)==len(rs)//2,'wave mismatch')
    for i in range(0,len(rs),2):
        a,b=rs[i:i+2];require(all(a[k]==b[k] for k in ('pickup_node','dropoff_node','arrival_s','template_id')),'pair mismatch')
    require(len({r['template_id'] for r in rs})==len(rs)//2,'duplicate OD template identity')


def job_spec(plan,cell,seed,arm,c):
    city='ann_arbor' if cell.startswith('ann_arbor') else 'chicago'
    flat=cell=='chicago_flat_off'; regen=0. if cell.endswith('_off') else plan['regeneration'][1]
    return dict(protocol_sha256=EXPECTED,cell=cell,seed=seed,arm=arm,case_sha256=pilot.object_hash(c),network_sha256=plan['flat_sha256'] if flat else plan['networks'][city],model_sha256=plan['model_sha256'],regen=regen,p=plan['placebo_calibration']['probability'] if arm=='placebo' else None,cal_id=plan['placebo_calibration_id'] if arm=='placebo' else None)


def check_result(row,spec,c,mp):
    require(row['status']=='completed','job incomplete')
    require(math.isfinite(row['wall_s']) and row['wall_s']>=0,'invalid runtime')
    r=row['result'];s=r['summary'];arm=spec['arm'];nid=spec['network_sha256']
    d,info,placebo=f.arm(arm,mp,spec['model_sha256'],spec['p'],spec['cal_id'])
    params=replace(pilot.BASE,eta_regen=spec['regen'])
    cfg=f.RunConfig(c['seed'],params,pilot.SERVICE,d,f.EnergyParams('physics','physics','none',0),nid,{'phase':'step21_sizing_only','input_sha256':spec['case_sha256'],'network_sha256':nid})
    require(s['config_fingerprint']==cfg.fingerprint() and s['seed']==c['seed'],'result config/seed mismatch')
    require(s['horizon_s']==c['horizon_s'] and s['vehicle_count']==len(c['initial_nodes']),'result scope mismatch')
    require(s['runner_model']=='node_event_constant_speed_v1' and s['requests_outside_horizon']==0,'runner scope mismatch')
    require(s['charging_policy']==asdict(pilot.CHARGE),'result charging mismatch')
    pilot.audit_run(s,info,placebo,len(c['requests']))
    require(s['vehicles_ever_below_reserve']==0 and s['reserve_breach_steps']==0,'battery reserve violation')
    ids=r['completed_ids'];require(ids==sorted(set(ids)) and len(ids)==s['completed'] and set(ids)<={x['trip_id'] for x in c['requests']},'completed ID mismatch')
    require(isinstance(r['assignment_sha256'],str) and len(r['assignment_sha256'])==64,'assignment digest missing')
    require(0<=s['pooled_completed']<=s['completed'],'pooling balance')
    require(math.isclose(s['completion_rate'],s['completed']/len(c['requests']),abs_tol=1e-12),'completion ratio mismatch')
    if s['completed']:
        require(math.isclose(s['battery_wh_per_completed'],s['battery_net_depletion_wh']/s['completed'],abs_tol=1e-9),'energy ratio mismatch')
    else:require(s['battery_wh_per_completed'] is None,'zero-completion ratio must be undefined')
    # Zero completions / nonpositive energy do not permit silent deletion: retained for STEP23.
    pilot.object_hash(row)


def record(path,spec,row):
    require(not path.exists(),'refuse to overwrite checkpoint: '+path.name)
    pilot.atomic(path,dict(identity=pilot.object_hash(spec),job=spec,result=row,result_sha256=pilot.object_hash(row)))
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def load(path,spec,c,mp):
    x=read(path);require(x['job']==spec and x['identity']==pilot.object_hash(spec),'job identity mismatch: '+path.name)
    require(x['result_sha256']==pilot.object_hash(x['result']),'checkpoint hash mismatch: '+path.name)
    check_result(x['result'],spec,c,mp);return x['result']


def execute_job(path,failed,spec,c,mp,net):
    require(not failed.exists(),'previous failure requires documented technical review: '+failed.name)
    if path.exists():return load(path,spec,c,mp)
    try:
        row=rec.run(net,c,spec['network_sha256'],spec['arm'],mp,spec['model_sha256'],spec['regen'],spec['p'],spec['cal_id'])
    except Exception as e:
        record(failed,spec,dict(status='execution_exception',exception_type=type(e).__name__,message=str(e)))
        raise ValueError('execution failed; campaign paused: '+path.stem) from e
    try:check_result(row,spec,c,mp)
    except Exception as e:
        record(failed,spec,dict(status='audit_or_runtime_failure',attempt=row,reason=str(e)))
        raise ValueError('audit or runtime failure; campaign paused: '+path.stem) from e
    record(path,spec,row);return row


def main(root=ROOT,preflight=False):
    out=root/'results/step22/main'
    with lock(out):
        plan,largest,freeze_manifest=freeze(root)
        require(shutil.disk_usage(root).free>RESERVE,'less than 2 GiB free')
        sources,paths,hashes,mp,mh,scalehash=f.work.input_data(root)
        require(hashes==plan['networks'] and mh==plan['model_sha256'] and scalehash==plan['lineage']['scale_manifest'],'active input mismatch')
        flat=root/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml';require(digest(flat)==plan['flat_sha256'],'flat network mismatch')
        paths['flat']=flat
        runs=out/'runs';failures=out/'failures';runs.mkdir(exist_ok=True);failures.mkdir(exist_ok=True)
        require(not list(failures.iterdir()),'recorded failure exists; technical review required before any further run')
        design=dict(status='MAIN_EXECUTION',protocol_sha256=EXPECTED,freeze_manifest_sha256=freeze_manifest,runner_sha256=digest(Path(__file__)),job_keys=plan['job_keys'],result_format=1)
        if (out/'design.json').exists():require(read(out/'design.json')==design,'campaign design mismatch; no overwrite')
        else:pilot.atomic(out/'design.json',design)
        expected={k+'.json' for k in plan['job_keys']}; existing={p.name for p in runs.iterdir()}
        require(existing<=expected,'unexpected file in checkpoint directory; inspect interrupted write or foreign file')
        # Construct all cases once, using the original networks and frozen generator.
        cases={}
        for city in ('chicago','ann_arbor'):
            net=network(paths[city]);cases[city]={}
            for seed in plan['seeds']:
                c=f.case_for(net,sources[city],seed);validate_case(c,seed,plan);cases[city][seed]=c
            net.clear_cache();del net
            print('CASES VERIFIED',city,len(cases[city]),flush=True)
        jobs=[]
        for cell,arms in plan['cells'].items():
            city='ann_arbor' if cell.startswith('ann_arbor') else 'chicago'
            for seed in plan['seeds']:
                c=cases[city][seed]
                for arm in arms:
                    key=f'{cell}_{seed}_{arm}';jobs.append((key,job_spec(plan,cell,seed,arm,c),c))
        # JSON canonical serialization sorts cells. Explicitly restore frozen execution order.
        bykey={j[0]:j for j in jobs};require(len(jobs)==len(bykey)==len(plan['job_keys']) and set(bykey)==set(plan['job_keys']),'generated job grid mismatch')
        jobs=[bykey[k] for k in plan['job_keys']]
        for key,spec,c in jobs:
            p=runs/(key+'.json')
            if p.name in existing:load(p,spec,c,mp);largest=max(largest,p.stat().st_size)
        done=len(existing);total=len(jobs)
        print('MAIN PREFLIGHT',json.dumps(budget(root,largest,total-done)),flush=True)
        require(budget(root,largest,total-done)['launch_storage_ok'],'insufficient projected storage with 2 GiB reserve')
        if (out/'manifest.json').exists():
            m=read(out/'manifest.json');require(m['protocol_sha256']==EXPECTED and m['completed']==done==total,'completion manifest mismatch');verify_files(out,m['files']);print('STEP 22 MAIN CAMPAIGN COMPLETE — EXISTING VERIFIED',flush=True);return
        print('MAIN READY',done,'/',total,flush=True)
        if preflight:return
        active=None;net=None;start=time.monotonic();new=0
        try:
            for key,spec,c in jobs:
                p=runs/(key+'.json')
                if p.name in existing:continue
                require(budget(root,largest,total-done)['launch_storage_ok'],'storage budget exceeded; campaign paused')
                cell=spec['cell'];name='flat' if cell=='chicago_flat_off' else ('ann_arbor' if cell.startswith('ann_arbor') else 'chicago')
                if name!=active:
                    if net is not None:net.clear_cache();del net
                    net=network(paths[name]);active=name
                row=execute_job(p,failures/(key+'.json'),spec,c,mp,net)
                largest=max(largest,p.stat().st_size);done+=1;new+=1
                print('MAIN',done,'/',total,key,'seconds',round(row['wall_s'],2),'elapsed_min',round((time.monotonic()-start)/60,2),flush=True)
            require(done==total,'campaign incomplete')
            verify_files(root,plan['source_sha256']);require(digest(Path(__file__))==design['runner_sha256'],'runner changed during campaign')
            require(digest(root/'results/step21/freeze/manifest.json')==freeze_manifest,'freeze manifest changed')
            verify_files(root/'results/step21/freeze',read(root/'results/step21/freeze/manifest.json')['files'])
            _,_,end_hashes,_,end_mh,end_scale=f.work.input_data(root)
            require(end_hashes==hashes and end_mh==mh and end_scale==scalehash and digest(flat)==plan['flat_sha256'],'input lineage changed during campaign')
            require(read(out/'design.json')==design,'campaign design changed')
            files={'design.json':digest(out/'design.json')}
            for key,spec,c in jobs:
                p=runs/(key+'.json');load(p,spec,c,mp);files['runs/'+p.name]=digest(p)
            pilot.atomic(out/'manifest.json',dict(status='MAIN_COMPLETE',protocol_sha256=EXPECTED,completed=total,files=files))
            print(f'STEP 22 MAIN CAMPAIGN COMPLETE — {total}/{total} VERIFIED',flush=True)
            print('Outputs:',out,flush=True)
        except KeyboardInterrupt:
            print('STEP 22 PAUSED BY USER; completed checkpoints retained. Resume with same command.',flush=True);raise SystemExit(130)
        finally:
            if net is not None:net.clear_cache()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--preflight-only',action='store_true');args=ap.parse_args();main(preflight=args.preflight_only)
