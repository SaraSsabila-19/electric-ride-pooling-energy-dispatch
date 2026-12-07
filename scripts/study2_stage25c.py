#!/usr/bin/env python3
"""25C approval/freeze and separately invoked 25D immutable execution."""
import argparse, datetime, math, platform, shutil, time
from pathlib import Path
import study2_stage25b as b
from step21_readiness import read,digest,require,verify_files
m,p,a=b.m,b.p,b.a
ROOT=b.ROOT
PROPOSAL='docs/STUDY2_FINAL_PROTOCOL.json'
FREEZE='results/study2/freeze_v1'
OUT='results/study2/confirmatory_v1'
B_MANIFEST='2343d27db070bb020911d3bf376edf4211645a00a773a91807a00a9a1c0c0ba4'
B_DESIGN='7f8b04c2c8988ee4e3d32afae8ac46f705cc1fe01bd228a3a12af5b8e02a5052'
SEEDS=tuple(range(330001,330361));GIB=1024**3

def keys():return {f'{city}_{seed}_{arm}.json' for city in a.CITIES for seed in SEEDS for arm in b.ARMS}

def inspect(root,protocol):
    require(protocol['status']=='PROPOSED_FINAL_PROTOCOL' and protocol['seeds']==list(SEEDS) and protocol['arms']==list(b.ARMS) and protocol['cities']==list(a.CITIES) and protocol['jobs']==len(keys())==7200,'protocol grid')
    require(protocol['contrast_definitions']==[list(x) for x in b.CONTRASTS] and protocol['cap_s']==b.CAP==900,'protocol contrast/cap')
    require(protocol['stage25b_manifest']==B_MANIFEST and protocol['stage25b_design']==B_DESIGN,'25B provenance')
    verify_files(root,protocol['source_sha256'])
    folder=root/b.OUT;require(digest(folder/'manifest.json')==B_MANIFEST,'25B manifest changed');man=read(folder/'manifest.json');verify_files(folder,man['files']);d=read(folder/'design.json');r=read(folder/'development_report.json')
    require(p.object_hash(d)==man['design_sha256']==r['design_sha256']==B_DESIGN and d['confirmatory_authorized'] is False and r['confirmatory_authorized'] is False,'25B design')
    expected={'design.json','development_report.json'}|{f'runs/{city}_{seed}_{arm}.json' for city in a.CITIES for seed in a.DEV for arm in b.ARMS if arm!='T0'}
    require(set(man['files'])==expected and r['new_runs']==540 and r['reused_T0']==60 and r['native_replay_checks']==18,'25B inventory')
    da,w,_=b.load_a(root);require(w==protocol['weights']==d['weights']==r['weights'],'weight mismatch')
    require(r['power']['provisional_recommendation']==360 and all(x['power']['360']>=.8 and x['power_sd_upper95']['360']>=.8 for x in r['power']['contrasts'].values()),'power criterion')
    require(r['power']==protocol['development_power'],'power record differs')
    plan,_,fh=m.freeze(root);old=a.old_identity(root);sources,paths,hashes,mp,mh,scalehash=b.f.work.input_data(root)
    require(fh==d['freeze_manifest']==protocol['study1_freeze_manifest'] and old==d['study1']==protocol['study1_manifests'] and hashes==plan['networks']==d['networks']==protocol['networks'] and mh==plan['model_sha256']==d['model_sha256']==protocol['model_sha256'] and scalehash==plan['lineage']['scale_manifest'],'input lineage mismatch')
    versions=dict(python=platform.python_version(),numpy=b.np.__version__,scipy=b.scipy.__version__,networkx=b.nx.__version__);require(versions==d['versions']==da['versions']==protocol['versions'],'environment changed')
    return plan,sources,paths,hashes,mp,mh

def freeze(root,approved):
    proposal=root/PROPOSAL;require(digest(proposal)==approved,'approval must match exact proposed protocol SHA256');protocol=read(proposal);out=root/FREEZE
    with m.lock(out):
        require(not (root/OUT).exists(),'confirmatory directory already exists; refuse freeze')
        inspect(root,protocol)
        require(shutil.disk_usage(root).free>2*GIB+protocol['largest_development_checkpoint_bytes']*protocol['jobs'],'conservative storage projection fails')
        paths=[out/'protocol.json',out/'approval.json',out/'manifest.json'];require(not any(q.exists() for q in paths),'freeze already exists or incomplete; no overwrite')
        # Copy exact approved bytes, not a regenerated JSON representation.
        with paths[0].open('xb') as f:f.write(proposal.read_bytes())
        p.atomic(paths[1],dict(approved_protocol_sha256=approved,approval_method='author runs explicit --approve-protocol command',approved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),confirmatory_execution_started=False))
        p.atomic(paths[2],dict(status='FROZEN_APPROVED',protocol_sha256=approved,files={q.name:digest(q) for q in paths[:2]}))
        print('STUDY2 25C FROZEN — 360 SEEDS; 7200 JOBS; ZERO CONFIRMATORY RUNS',flush=True);print('PROTOCOL SHA256',approved,'FREEZE MANIFEST SHA256',digest(paths[2]),flush=True)

def frozen(root,approved):
    folder=root/FREEZE;man=read(folder/'manifest.json');require(man['status']=='FROZEN_APPROVED' and man['protocol_sha256']==approved and set(man['files'])=={'protocol.json','approval.json'},'freeze approval mismatch');verify_files(folder,man['files']);require(digest(folder/'protocol.json')==approved and read(folder/'approval.json')['approved_protocol_sha256']==approved,'wrong protocol approval');return read(folder/'protocol.json'),digest(folder/'manifest.json')

def execute(root,approved):
    protocol,fh=frozen(root,approved);plan,sources,paths,hashes,mp,mh=inspect(root,protocol);out=root/OUT
    with m.lock(out):
        design=dict(protocol_sha256=approved,freeze_manifest_sha256=fh,job_count=7200,job_keys=sorted(keys()));dp=out/'design.json'
        if dp.exists():require(read(dp)==design,'confirmation design changed')
        else:p.atomic(dp,design)
        runs=out/'runs';fails=out/'failures';runs.mkdir(exist_ok=True);fails.mkdir(exist_ok=True);require(not list(fails.iterdir()),'saved failure requires technical review; no automatic retry')
        present={q.name for q in runs.iterdir()};require(present<=keys(),'unexpected checkpoint');largest=max([protocol['largest_development_checkpoint_bytes']]+[q.stat().st_size for q in runs.iterdir()]);remaining=7200-len(present);require(shutil.disk_usage(root).free>2*GIB+largest*remaining,'storage projection fails');start=time.monotonic();done=0
        for city in a.CITIES:
            net=m.network(paths[city]);w=protocol['weights'][city];nid=hashes[city]
            for seed in SEEDS:
                c=b.f.case_for(net,sources[city],seed);m.validate_case(c,seed,plan);casehash=p.object_hash(c);rows={}
                for arm in b.ARMS:
                    key=f'{city}_{seed}_{arm}';path=runs/(key+'.json');failed=fails/(key+'.json');spec=dict(protocol_sha256=approved,freeze_manifest_sha256=fh,city=city,seed=seed,arm=arm,case_sha256=casehash,network_sha256=nid,model_sha256=mh)
                    if path.exists():row=b.unpack_checkpoint(path,spec)['result'];b.validate(row,c,nid,arm,w,mp,mh)
                    else:
                        require(shutil.disk_usage(root).free>2*GIB+largest*remaining,'storage projection fails')
                        try:
                            row=b.execute(net,c,nid,arm,w,mp,mh)
                            if arm.startswith('R-') and w[arm[2:]]==1:require(row['result']==rows['E-'+arm[2:]]['result'],'unit weight mismatch')
                            if arm.startswith('R-') and w[arm[2:]]==0:require(row['result']['assignment_sha256']==rows['T0']['result']['assignment_sha256'],'zero weight mismatch')
                            m.record(path,spec,row);remaining-=1;largest=max(largest,path.stat().st_size)
                        except Exception as e:
                            m.record(failed,spec,dict(status='failure',exception_type=type(e).__name__,reason=str(e)));raise
                    if arm.startswith('R-') and w[arm[2:]]==1:require(row['result']==rows['E-'+arm[2:]]['result'],'unit weight mismatch on checkpoint')
                    if arm.startswith('R-') and w[arm[2:]]==0:require(row['result']['assignment_sha256']==rows['T0']['result']['assignment_sha256'],'zero weight mismatch on checkpoint')
                    rows[arm]=row;done+=1
                    if done%20==0 or done==7200:print('STUDY2 25D',done,'/ 7200',key,'elapsed_min',round((time.monotonic()-start)/60,2),flush=True)
            net.clear_cache();del net
        require(done==7200 and {q.name for q in runs.iterdir()}==keys() and not list(fails.iterdir()),'incomplete grid')
        require(frozen(root,approved)[1]==fh,'freeze changed');inspect(root,protocol)
        files={str(q.relative_to(out)):digest(q) for q in [dp,*sorted(runs.iterdir())]};manifest=dict(status='CONFIRMATORY_COMPLETE',protocol_sha256=approved,freeze_manifest_sha256=fh,files=files,jobs=7200)
        mpth=out/'manifest.json'
        if mpth.exists():require(read(mpth)==manifest,'existing manifest mismatch')
        else:p.atomic(mpth,manifest)
        print('STUDY2 25D COMPLETE — 7200/7200 VERIFIED; STUDY 1 UNCHANGED',flush=True);print('MANIFEST SHA256',digest(mpth),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();g=ap.add_mutually_exclusive_group(required=True);g.add_argument('--freeze',action='store_true');g.add_argument('--execute-confirmatory',action='store_true');ap.add_argument('--approve-protocol',required=True);args=ap.parse_args()
    (freeze if args.freeze else execute)(ROOT,args.approve_protocol)
