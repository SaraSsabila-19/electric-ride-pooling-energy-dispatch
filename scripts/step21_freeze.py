#!/usr/bin/env python3
"""Freeze approved main design, not execute it. Validate original + recovered evidence."""
from pathlib import Path
from datetime import datetime, timezone
import json, math, os, shutil, platform
import numpy as np
import scipy
import networkx as nx
import step21_final_pilot as f
import step21_recover as rec
from step21_readiness import read, digest, verify_files, require

ROOT=f.ROOT
SEEDS=tuple(range(310001,310361))
EFFECT=1.0
CELLS={'chicago_on':f.ON,'chicago_off':f.OFF,'ann_arbor_on':f.ON,'ann_arbor_off':f.OFF,'chicago_flat_off':f.FLAT}
PRIMARY=('flat_oracle_vs_standard','flat_oracle_vs_equivalent','flat_oracle_vs_placebo','network_contrast_on','regen_interaction_mean_networks','learned_vs_standard_mean_networks')
GIB=1024**3

def grid(seeds):
    return [f'{cell}_{s}_{a}' for cell,arms in CELLS.items() for s in seeds for a in arms]

def load_checkpoint(path):
    x=read(path);require(f.pilot.object_hash(x['result'])==x['result_sha256'],'checkpoint payload mismatch: '+str(path));return x['result']

def select(old,new):
    if old is not None and old['status']=='completed':return old
    require(new is not None and new['status']=='completed','unrecovered pilot outcome')
    return new

def size_power(primary):
    require(set(primary)==set(PRIMARY),'primary family differs')
    out={}
    for k in PRIMARY:
        s=primary[k];require(s['n']==30 and math.isfinite(s['sd']) and s['sd']>0,'invalid paired pilot variance: '+k)
        n=f.pilot.paired_power(s['sd'],effect=EFFECT,alpha=.05/6,target=.8)
        require(n is not None and n<=len(SEEDS),'approved size insufficient: '+k)
        out[k]={'pilot_mean_pp':s['mean'],'pilot_sd_pp':s['sd'],'pilot_ci95_unadjusted':s['ci95'],'required_seeds_1pp':n}
    return out

def storage_budget(max_bytes,block,free,n=8640):
    # Twice largest actual completed checkpoint rounded to block allocation,
    # one extra block per result, plus a fixed 256 MiB for logs/reports/temp.
    per=(math.ceil(2*max_bytes/block)+1)*block
    projected=n*per+256*1024**2
    return dict(largest_pilot_checkpoint_bytes=max_bytes,filesystem_block_bytes=block,allocated_bytes_per_run=per,projected_new_bytes=projected,free_bytes=free,reserve_bytes=2*GIB,launch_storage_ok=free>=projected+2*GIB)

def validate_evidence(root):
    old=root/'results/step21/final_pilot'; new=root/'results/step21/recovery'
    om=read(old/'manifest.json');rm=read(new/'manifest.json');verify_files(old,om['files']);verify_files(new,rm['files'])
    d=read(old/'design.json');rd=read(new/'design.json');r=read(new/'recovery_report.json');op=read(old/'pilot_report.json')
    require(f.pilot.object_hash(d)==om['design_sha256']==op['design_sha256'],'pilot design mismatch')
    require(f.pilot.object_hash(rd)==rm['design_sha256'],'recovery design mismatch')
    require(digest(old/'manifest.json')==rd['prior_manifest']==rm['prior_manifest']==r['prior_manifest'],'recovery lineage mismatch')
    require(rd['script_sha256']==digest(root/'scripts/step21_recover.py'),'recovery source mismatch')
    require(d['authorization_for_main_campaign'] is False and r['authorization_for_main_campaign'] is False,'unexpected prior authorization')
    require(r['status']=='RECOVERY_COMPLETE_NOT_FROZEN' and r['merged_counts']=={'completed':738,'runtime_cap':0,'not_started_runtime_gate':0},'pilot incomplete')
    require(r['exact_replays']==6 and r['runtime_probes']==6 and r['new_results']==217,'recovery gate mismatch')
    require(d['seeds']==list(f.SEEDS) and d['calibration_seeds']==list(f.CAL) and d['historical_seeds']==list(f.HIST),'pilot seeds mismatch')
    require(d['arms_on']==list(f.ON) and d['arms_off']==list(f.OFF) and d['arms_flat']==list(f.FLAT),'pilot arms mismatch')
    require(d['n']==80 and d['fleet']==20 and d['regeneration']==[0.,.7],'pilot scope mismatch')
    require(d['versions']==dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__),'environment changed')
    verify_files(root,d['source_sha256'])
    sources,paths,hashes,mp,mh,scalehash=f.work.input_data(root)
    require(hashes==d['networks'] and mh==d['model_sha256'],'network/model mismatch')
    flat=root/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml'
    require(digest(flat)==d['flat_sha256'],'flat network mismatch')
    require(digest(root/'results/step21/pooling/manifest.json')==d['prior_pool_manifest'],'pooling lineage mismatch')
    keys=grid(f.SEEDS)+[f'flat_cal_{s}_calibrate_oracle' for s in f.CAL]+[f'historical_{i}_{s}_{a}' for i in range(2) for s in f.HIST for a in f.OFF]
    require(len(keys)==len(set(keys))==738,'pilot grid mismatch')
    prior={}; recovered={}; sizes=[]
    for directory,manifest,rows in [(old,om,prior),(new,rm,recovered)]:
        for k in keys:
            name='runs/'+k+'.json';p=directory/name
            if name in manifest['files']:
                rows[k]=load_checkpoint(p)
                if rows[k]['status']=='completed':sizes.append(p.stat().st_size)
    require(sum(x['status']=='completed' for x in prior.values())==521,'prior completed count mismatch')
    require(len(recovered)==223 and all(x['status']=='completed' for x in recovered.values()),'recovery count mismatch')
    for k in rec.REPLAY:require(rec.result_matches(prior[k],recovered[k]),'replay mismatch '+k)
    merged={k:select(prior.get(k),recovered.get(k)) for k in keys}
    cells={cell:{a:[merged[f'{cell}_{s}_{a}'] for s in f.SEEDS] for a in arms} for cell,arms in CELLS.items()}
    for cell,arms in cells.items():
        for a,rows in arms.items():
            for s,row in zip(f.SEEDS,rows,strict=True):require(row['result']['summary']['seed']==s,'wrong seed')
    prim=f.primary(cells);require(f.pilot.object_hash(prim)==f.pilot.object_hash(r['primary']),'recomputed primary statistics differ')
    cal=r['calibration'];require(cal['seeds']==list(f.CAL) and cal['eligible']==45 and cal['changed']==41 and cal['probability']==41/45,'calibration mismatch')
    cal_spec={k:cal[k] for k in ('probability','eligible','changed','seeds')}
    return d,r,size_power(prim),cal_spec,max(sizes),{'pilot_manifest':digest(old/'manifest.json'),'recovery_manifest':digest(new/'manifest.json'),'scale_manifest':scalehash}

def main():
    d,r,power,cal,max_bytes,lineage=validate_evidence(ROOT)
    require(len(SEEDS)==len(set(SEEDS))==360 and not set(SEEDS)&set((*f.SEEDS,*f.CAL,*f.HIST,*f.pilot.PILOT_SEEDS,*f.pilot.CAL_SEEDS)),'seed overlap')
    jobs=grid(SEEDS);require(len(jobs)==len(set(jobs))==8640,'main grid mismatch')
    source=dict(d['source_sha256'])
    for name in ('scripts/step21_recover.py','scripts/step21_freeze.py','scripts/test_step21_freeze.py','docs/STEP21_FROZEN_PROTOCOL.md','STEP21_FREEZE_APPROVAL.txt'):
        source[name]=digest(ROOT/name)
    plan=dict(protocol_version='1.0',status='FROZEN_DESIGN',authorization_for_main_campaign=False,authorization_note='Approved design only; STEP22 runner must verify freeze and storage before execution. No main simulation launched by STEP21.',approval=read_approval(ROOT),seeds=list(SEEDS),core_runs=len(jobs),cells={k:list(v) for k,v in CELLS.items()},job_keys=jobs,request_count=80,fleet_size=20,horizon_s=5400,regeneration=d['regeneration'],vehicle=d['vehicle'],service=d['service'],standard=d['standard'],energy=d['energy'],charging=d['charging'],beta_equivalent=d['beta_equivalent'],placebo_calibration=cal,placebo_calibration_id=f.pilot.object_hash(cal),networks=d['networks'],flat_sha256=d['flat_sha256'],model_sha256=d['model_sha256'],versions=d['versions'],source_sha256=source,lineage=lineage,primary_power=power,statistics=dict(effect_target_pp=EFFECT,power_target=.8,planning_alpha=.05/6,primary_family=list(PRIMARY),holm_alpha=.05,completion_equivalence_margin_pp=1,wait_noninferiority_margin_s=60,ride_noninferiority_margin_s=60,secondary_error_scales_wh_per_km=[0,100,300,1000],undefined_primary='contrast not confirmable if any required seed ratio undefined; no seed deletion or replacement'),execution=dict(engine='step21_recover.run',runtime_cap_s=90,timeout_policy='retain failure, pause; no replacement seeds; retry identical job only after documented technical review',checkpoint='one compact summary per job; no full event traces',no_optional_stopping=True),historical='existing eight pilot runs descriptive only; not included in main inference')
    out=ROOT/'results/step21/freeze';out.mkdir(parents=True,exist_ok=True)
    files={'protocol.json':plan,'seed_list.json':list(SEEDS)}
    manifest=out/'manifest.json'
    if manifest.exists():
        m=read(manifest);verify_files(out,m['files']);require(read(out/'protocol.json')==plan,'frozen design differs; no overwrite');require(read(out/'seed_list.json')==list(SEEDS),'seed list differs')
    else:
        for name,obj in files.items():
            p=out/name
            if p.exists():require(read(p)==obj,'partial freeze differs: '+name)
            else:f.pilot.atomic(p,obj)
        f.pilot.atomic(manifest,dict(protocol_sha256=f.pilot.object_hash(plan),created_utc=datetime.now(timezone.utc).isoformat(),files={name:digest(out/name) for name in files}))
    budget=storage_budget(max_bytes,os.statvfs(ROOT).f_frsize,shutil.disk_usage(ROOT).free)
    f.pilot.atomic(out/'storage_preflight.json',budget)
    print('PILOT VERIFIED 738/738; REPLAYS 6/6; PROBES 6/6')
    print('PRIMARY POWER',json.dumps(power,sort_keys=True))
    print('MAIN GRID',len(SEEDS),'seeds',len(jobs),'jobs',SEEDS[0],SEEDS[-1])
    print('STORAGE PREFLIGHT',json.dumps(budget))
    print('FROZEN PROTOCOL SHA256',read(manifest)['protocol_sha256'])
    print('STEP 21 FROZEN — STEP22 IMPLEMENTATION READY' if budget['launch_storage_ok'] else 'STEP 21 FROZEN — STEP22 STORAGE BLOCKED')
    print('No main runs launched. Outputs:',out)

def read_approval(root):
    return (root/'STEP21_FREEZE_APPROVAL.txt').read_text().strip()

if __name__=='__main__':main()
