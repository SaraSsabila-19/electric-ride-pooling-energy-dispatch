#!/usr/bin/env python3
"""Study 2 stage 25A: replay and T0 development only. No confirmatory runner."""
import argparse, math, shutil, time, platform
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import scipy
import networkx as nx
import step22_main as m
import study2_shadow as shadow
from step21_readiness import read,digest,require,verify_files

f=m.f;p=m.pilot;ROOT=m.ROOT
CITIES=('chicago','ann_arbor');DEV=tuple(range(320001,320031));CAP=900
OUT='results/study2/stage25a_v1'
OLD=('results/step22/main','results/step24/amendment_A1_v1','results/step24/amendments_A2_A5_v1')
OLD_HASHES=dict(zip(OLD,('39db14fcea1e55685becc7ece581fdcce87f2130745d28d6e8496967d10850e9','d4fa4673935af7ebaef81fca85e1bea2f458427b9f5c8ddfb08ffb43316b91ec','498eb30405ce2270e8506f3e919cf8b904f53423e1c4eaf06004adf65436c9f0')))
REPLAY=tuple((city,seed,'time_ride' if seed%2 else 'energy_oracle') for city in CITIES for seed in range(310001,310011))

def cfg_for(c,nid,d):
    return f.RunConfig(c['seed'],p.BASE,p.SERVICE,d,f.EnergyParams('physics','physics','none',0),nid,{'phase':'step21_sizing_only','input_sha256':p.object_hash(c),'network_sha256':nid})

def job(net,c,nid,arm,mp,mh):
    d,info,placebo=f.arm(arm,mp,mh);require(placebo is None,'unexpected placebo')
    cfg=cfg_for(c,nid,d);net.clear_cache()
    with f.memo.optimized(),m.rec.screening(),shadow.observe(cfg,net,mp,mh,info.mode) as obs:
        row=f.scale.bounded(lambda:f.execute(net,c,nid,arm,mp,mh,p.BASE.eta_regen),CAP)
        if row['status']=='completed':row['shadow']=obs.result()
    require(row['status']=='completed','shadow runtime incomplete')
    s=row['result']['summary'];require(s['config_fingerprint']==cfg.fingerprint(),'configuration mismatch')
    require(s['reserve_breach_steps']==0 and s['vehicles_ever_below_reserve']==0,'reserve breach')
    require(len(row['shadow']['rounds'])==s['dispatch_rounds'],'shadow round count mismatch')
    require(sum(r['maximum'] for r in row['shadow']['rounds'])==s['dispatch_maximum_matches'],'shadow cardinality totals')
    require(sum(r['feasible_pairs'] for r in row['shadow']['rounds'])==s['dispatch_feasible_pairs'],'shadow feasible pair totals')
    return row

def old_identity(root):
    identity={}
    for rel in OLD:
        folder=root/rel;identity[rel]=digest(folder/'manifest.json');require(identity[rel]==OLD_HASHES[rel],'Study 1 manifest differs: '+rel);manifest=read(folder/'manifest.json');verify_files(folder,manifest['files'])
    return identity

def main(root=ROOT,execute=False):
    root=Path(root);out=root/OUT
    with m.lock(out):
        plan,_,freeze_hash=m.freeze(root);identity=old_identity(root)
        sources,paths,hashes,mp,mh,scalehash=f.work.input_data(root)
        require(hashes==plan['networks'] and mh==plan['model_sha256'] and scalehash==plan['lineage']['scale_manifest'],'lineage mismatch')
        verify_files(root,read(root/'results/step21/freeze/protocol.json')['source_sha256'])
        source={n:digest(root/n) for n in ('scripts/study2_dev.py','scripts/study2_shadow.py','scripts/study2_dispatch.py','scripts/test_study2_shadow.py','docs/STUDY2_PROTOCOL_DRAFT.md')}
        design=dict(status='DEVELOPMENT_ONLY',confirmatory_authorized=False,study1=identity,freeze_manifest=freeze_hash,network_hashes=hashes,model_sha256=mh,source=source,dev=list(DEV),replay=[list(r) for r in REPLAY],cap_s=CAP,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
        designpath=out/'design.json';did=p.object_hash(design)
        if designpath.exists():require(read(designpath)==design,'development design changed')
        else:p.atomic(designpath,design)
        print('STUDY2 DEVELOPMENT DESIGN',did,'20 replays + 60 development T0 runs',flush=True)
        require(shutil.disk_usage(root).free>3*1024**3,'need >3 GiB free before launch')
        if not execute:return
        runs=out/'runs';fails=out/'failures';runs.mkdir(exist_ok=True);fails.mkdir(exist_ok=True)
        require(not list(fails.iterdir()),'saved failure requires technical review')
        expected={f'replay_{city}_{seed}_{arm}.json' for city,seed,arm in REPLAY}|{f'dev_{city}_{seed}_time_only.json' for city in CITIES for seed in DEV}
        require({x.name for x in runs.iterdir()}<=expected,'unexpected checkpoint')
        def one(net,city,seed,arm,phase):
            c=f.case_for(net,sources[city],seed);m.validate_case(c,seed,plan)
            nid=hashes[city];key=f'{phase}_{city}_{seed}_{arm}';path=runs/(key+'.json');failed=fails/(key+'.json')
            spec=dict(design_sha256=did,phase=phase,city=city,seed=seed,arm=arm,case_sha256=p.object_hash(c),network_sha256=nid,model_sha256=mh)
            if path.exists():
                x=read(path);require(x['job']==spec and x['identity']==p.object_hash(spec) and x['result_sha256']==p.object_hash(x['result']),'checkpoint mismatch: '+key);row=x['result']
            else:
                require(shutil.disk_usage(root).free>2*1024**3,'storage gate')
                try:
                    row=job(net,c,nid,arm,mp,mh)
                    if phase=='replay':
                        oldspec=m.job_spec(plan,city+'_on',seed,arm,c)
                        orig=m.load(root/OLD[0]/'runs'/f'{city}_on_{seed}_{arm}.json',oldspec,c,mp)
                        require(p.object_hash(row['result'])==p.object_hash(orig['result']),'frozen replay mismatch: '+key)
                    m.record(path,spec,row)
                except Exception as e:
                    m.record(failed,spec,dict(status='failure',exception_type=type(e).__name__,reason=str(e)));raise
            if phase=='replay':
                oldspec=m.job_spec(plan,city+'_on',seed,arm,c)
                orig=m.load(root/OLD[0]/'runs'/f'{city}_on_{seed}_{arm}.json',oldspec,c,mp)
                require(p.object_hash(row['result'])==p.object_hash(orig['result']),'frozen replay mismatch: '+key)
            print('STUDY2',key,'verified',round(row['wall_s'],2),'s',flush=True);return row
        # All replays must pass before any development case is run.
        for city in CITIES:
            net=m.network(paths[city])
            for cc,seed,arm in REPLAY:
                if cc==city:one(net,city,seed,arm,'replay')
            net.clear_cache();del net
        print('REPLAY 20/20 EXACT',flush=True)
        calibration={};coverage={}
        for city in CITIES:
            net=m.network(paths[city]);rr=[]
            for seed in DEV:rr.extend(one(net,city,seed,'time_only','dev')['shadow']['rounds'])
            coverage[city]=dict(rounds=len(rr),nonempty_rounds=sum(bool(r['n']) for r in rr),candidates=sum(r['n'] for r in rr))
            calibration[city]={name:shadow.slope([r['predictors'][name] for r in rr if r['n']]) for name in shadow.NAMES}
            require(abs(calibration[city]['oracle']['lambda_clipped']-1)<1e-12,'oracle calibration sanity failure')
            net.clear_cache();del net
        require({x.name for x in runs.iterdir()}==expected,'incomplete development inventory')
        require(old_identity(root)==identity,'Study 1 manifest changed')
        result=dict(status='DEVELOPMENT_CALIBRATION_COMPLETE_NOT_FROZEN',confirmatory_authorized=False,design_sha256=did,calibration=calibration,coverage=coverage,replays=20,development_runs=60)
        p.atomic(out/'calibration.json',result)
        files={str(q.relative_to(out)):digest(q) for q in [designpath,out/'calibration.json',*sorted(runs.iterdir())]}
        p.atomic(out/'manifest.json',dict(design_sha256=did,files=files,status=result['status']))
        # Compact output; no new copies of Study 1 results or network data.
        import zipfile
        target=out/'Fleets_STUDY2_25A_development_evidence.zip'
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for rel in [*files,'manifest.json']:z.write(out/rel,rel)
        with zipfile.ZipFile(target) as z:require(z.testzip() is None and set(z.namelist())==set(files)|{'manifest.json'},'archive validation')
        print('CALIBRATION',calibration,flush=True);print('STUDY2 25A COMPLETE — 20 EXACT REPLAYS; 60 DEVELOPMENT RUNS; CONFIRMATORY NOT AUTHORIZED',flush=True);print('EVIDENCE',target,'SHA256',digest(target),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--execute-development',action='store_true');main(execute=ap.parse_args().execute_development)
