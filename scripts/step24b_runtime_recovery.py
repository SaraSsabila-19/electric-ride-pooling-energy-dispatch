#!/usr/bin/env python3
"""Runtime-only amendment: preserve first 4080 and original design, retry A3 with 900 s."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import math
import step24b_extensions as b
from step21_readiness import read, digest, require, verify_files

KEY='A3_ann_arbor_low_soc_310001_time_ride'
DESIGN='3d30e8686c475188cadec57600db4a6ae90df1d69b7b791d1b3b6f0697549b77'
NEW_CAP=900
REC='runtime_recovery_v1'

def check_failure(z,j,did):
    require(z['identity']==b.p.object_hash(z['job']) and z['result_sha256']==b.p.object_hash(z['result']),'failure identity mismatch')
    spec=z['job'];r=z['result'];attempt=r.get('attempt') or {}
    require(spec['extension_design_sha256']==did and spec['job']==j,'wrong failure job')
    require(r['status']=='failure' and r['exception_type']=='ValueError' and r['reason']=='runtime incomplete','not an approved timeout failure')
    require(attempt.get('status')=='runtime_cap' and 'result' not in attempt and math.isfinite(attempt['wall_s']) and attempt['wall_s']>=179.9,'not a confirmed 180s runtime cap')


def prepare(out):
    d=read(out/'design.json');did=b.p.object_hash(d)
    require(did==DESIGN and d['jobs']==b.grid() and d['cap']==b.CAP,'original design mismatch')
    require(d['script_sha256']==digest(Path(b.__file__)),'original script changed')
    jobs=d['jobs'];j=jobs[4080];require(j['key']==KEY,'failure index mismatch')
    rec=out/REC;rec.mkdir(exist_ok=True);planpath=rec/'recovery.json';live=out/'failures'/(KEY+'.json');saved=rec/live.name
    before={q['key']+'.json' for q in jobs[:4080]}
    current={q.name for q in (out/'runs').iterdir()}
    if planpath.exists():
        plan=read(planpath);require(plan['design_sha256']==did and plan['wrapper_sha256']==digest(Path(__file__)) and plan['new_cap_s']==NEW_CAP,'recovery design changed')
        require(set(plan['completed_before_sha256'])=={'runs/'+n for n in before},'protected inventory differs')
        verify_files(out,plan['completed_before_sha256']);require(saved.exists() and digest(saved)==plan['failure_sha256'],'archived failure changed')
        check_failure(read(saved),j,did)
        # A crash between plan creation and unlink is recoverable; never remove a new failure.
        if live.exists():
            require(current==before and digest(live)==plan['failure_sha256'],'new failure requires review')
            live.unlink()
    else:
        require(current==before,'unexpected completed inventory at first recovery')
        require({q.name for q in (out/'failures').iterdir()}=={live.name},'unexpected failure inventory')
        check_failure(read(live),j,did)
        # Copy exact bytes before removing the active blocker; retain failure permanently.
        if saved.exists():require(digest(saved)==digest(live),'saved failure differs')
        else:
            with saved.open('xb') as f:f.write(live.read_bytes());f.flush();__import__('os').fsync(f.fileno())
        plan=dict(status='POST_HOC_RUNTIME_ONLY_AMENDMENT',design_sha256=did,wrapper_sha256=digest(Path(__file__)),failure_sha256=digest(saved),failed_key=KEY,old_cap_s=180,new_cap_s=NEW_CAP,scope='all unfinished A3 jobs; A2/A4/A5 unchanged',completed_before_sha256={'runs/'+n:digest(out/'runs'/n) for n in sorted(before)},reason='first Ann Arbor A3 job exceeded wall-clock cap; identical inputs, algorithm and audits; no outcomes used for retry')
        b.p.atomic(planpath,plan);live.unlink()
    require(not list((out/'failures').iterdir()),'another recorded failure requires review')
    print('RECOVERY VERIFIED: 4080 protected; A3 runtime cap 180 -> 900 seconds; original design unchanged',flush=True)
    return plan


def run(root=b.ROOT):
    out=root/b.OUT;orig_lock=b.m.lock;orig_job=b.custom_job;orig_bound=b.f.scale.bounded;orig_evidence=b.ev.evidence
    with orig_lock(out):
        plan=prepare(out)
        def lock(directory):return nullcontext() if directory==out else orig_lock(directory)
        def job(path,failed,spec,j,c,mp,net):
            if j['stage']!='A3' or path.exists():return orig_job(path,failed,spec,j,c,mp,net)
            def bounded(fn,limit_s):
                require(limit_s==180,'unexpected A3 runtime cap');return orig_bound(fn,NEW_CAP)
            with patch.object(b.f.scale,'bounded',bounded):return orig_job(path,failed,spec,j,c,mp,net)
        def evidence(r):
            verify_files(out,plan['completed_before_sha256'])
            names,report=orig_evidence(r)
            names += [b.OUT+'/'+REC+'/recovery.json',b.OUT+'/'+REC+'/'+KEY+'.json','scripts/step24b_runtime_recovery.py','scripts/test_step24b_runtime_recovery.py']
            return names,report
        with patch.object(b.m,'lock',lock),patch.object(b,'custom_job',job),patch.object(b.ev,'evidence',evidence):b.main(root,execute_runs=True)
        verify_files(out,plan['completed_before_sha256'])
        print('RECOVERY COMPLETE: original 4080 checkpoint hashes unchanged',flush=True)

if __name__=='__main__':run()
