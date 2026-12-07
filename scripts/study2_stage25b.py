#!/usr/bin/env python3
"""Study 2, development-only ten-arm grid; 60 T0 checkpoints reused, 540 new."""
import argparse, math, shutil, time, platform, zipfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import scipy
from scipy.stats import t, norm, chi2
from scipy.integrate import quad
import networkx as nx
import study2_dev as a
import study2_shadow as shadow
import step23_analysis as analysis
from step21_readiness import read,digest,require,verify_files
m,f,p=a.m,a.f,a.p
ROOT=a.ROOT
OUT='results/study2/stage25b_v1'
A_MANIFEST='6c829723ab993f5afbf07a507c41c317af2ed96578e23a2e19dcb41c23b92cb6'
A_DESIGN='604e227c86e1c3f40b7687b175bc2b1b9f9bb0efb32b97d8973b8a61cf543c7c'
CAP=900
PREDICTORS=('physics','learned','sigma100','sigma300')
ARMS=('T0','E-oracle',*(f'{kind}-{name}' for name in PREDICTORS for kind in ('E','R')))
CONTRASTS=(('P1','T0','E-oracle',False),('P2','T0','E-learned',False),('P3','T0','R-sigma300',True),('P4','E-sigma300','R-sigma300',False))
ALPHA=.05/8
SOURCE=('scripts/study2_stage25b.py','scripts/test_study2_stage25b.py','docs/STUDY2_STAGE25B.md')
ORIGINAL_ARM=f.arm

def arm_params(arm,weights,mp,mh):
    require(arm in ARMS,'unapproved arm')
    if arm=='T0':name='physics';w=0
    else:
        kind,name=arm.split('-');w=1. if kind=='E' else weights[name]
    require(math.isfinite(w) and 0<=w<=1,'invalid reliability weight')
    base={'oracle':'energy_oracle','physics':'energy_physics','learned':'energy_learned','sigma100':'error_100','sigma300':'error_300'}[name]
    _,info,_=ORIGINAL_ARM(base,mp,mh)
    d=replace(p.ENERGY,beta_ride=0,alpha=w,objective='time_only' if w==0 else 'energy_weighted')
    require(d.beta==1 and d.gamma==0 and d.time_ref_s==600 and d.energy_ref_wh==100,'score mismatch')
    return d,info,name

def unpack_checkpoint(path,spec=None):
    x=read(path)
    require((spec is None or x['job']==spec) and x['identity']==p.object_hash(x['job']) and x['result_sha256']==p.object_hash(x['result']),'checkpoint identity/hash mismatch '+str(path))
    return x

def validate(row,c,nid,arm,weights,mp,mh,with_R=True):
    d,info,name=arm_params(arm,weights,mp,mh);cfg=a.cfg_for(c,nid,d)
    require(row['status']=='completed' and math.isfinite(row['wall_s']) and row['wall_s']>=0,'runtime incomplete')
    s=row['result']['summary'];r=row['result']
    require(s['config_fingerprint']==cfg.fingerprint() and s['seed']==c['seed'],'config or seed mismatch')
    require(s['horizon_s']==c['horizon_s'] and s['vehicle_count']==len(c['initial_nodes']) and s['requests_outside_horizon']==0 and s['runner_model']=='node_event_constant_speed_v1','scope mismatch')
    p.audit_run(s,info,None,len(c['requests']))
    require(s['reserve_breach_steps']==0 and s['vehicles_ever_below_reserve']==0,'reserve breach')
    ids=r['completed_ids'];require(ids==sorted(set(ids)) and len(ids)==s['completed'] and set(ids)<={x['trip_id'] for x in c['requests']},'completed IDs')
    require(len(r['assignment_sha256'])==64 and 0<=s['pooled_completed']<=s['completed'],'assignment/pooling')
    require(math.isclose(s['completion_rate'],s['completed']/len(c['requests']),abs_tol=1e-12),'completion ratio')
    require((s['battery_wh_per_completed'] is None) if not s['completed'] else math.isclose(s['battery_wh_per_completed'],s['battery_net_depletion_wh']/s['completed'],abs_tol=1e-9),'energy ratio')
    rr=row['shadow']['rounds'];require(len(rr)==s['dispatch_rounds'] and sum(q['maximum'] for q in rr)==s['dispatch_maximum_matches'] and sum(q['feasible_pairs'] for q in rr)==s['dispatch_feasible_pairs'],'shadow counters')
    require(row['shadow']['energy_columns']==list(shadow.NAMES),'energy columns')
    for q in rr:
        if not q['n']:continue
        require(set(q['predictors'])==set(shadow.NAMES),'shadow predictor inventory')
        require(q['predictors']['oracle']['E']['regret']==0 and q['predictors']['oracle']['E']['exact_oracle']==1 and q['predictors']['oracle']['abs_error_sum']==0,'oracle shadow inconsistency')
        for k in PREDICTORS:
            require(('R' in q['predictors'][k])==with_R,'R shadow coverage mismatch')
            if with_R and weights[k]==1:require(q['predictors'][k]['E']==q['predictors'][k]['R'],'unit weight changed shadow')
            if with_R and weights[k]==0:require(q['predictors'][k]['R']==q['t0'],'zero weight changed shadow')
    p.object_hash(row)

def execute(net,c,nid,arm,weights,mp,mh,logging=True):
    d,info,name=arm_params(arm,weights,mp,mh);cfg=a.cfg_for(c,nid,d);net.clear_cache()
    # Reuse the exact frozen execution and trace audit, changing only the
    # explicitly declared dispatch parameters and ranking adapter. Scope the
    # override to this call; never edit frozen code or run concurrent jobs here.
    with f.memo.optimized(),m.rec.screening(),patch.object(f,'arm',return_value=(d,info,None)):
        if not logging:return f.scale.bounded(lambda:f.execute(net,c,nid,arm,mp,mh,p.BASE.eta_regen),CAP)
        with shadow.observe(cfg,net,mp,mh,name,weights=weights) as obs:
            row=f.scale.bounded(lambda:f.execute(net,c,nid,arm,mp,mh,p.BASE.eta_regen),CAP)
            if row['status']=='completed':row['shadow']=obs.result()
    validate(row,c,nid,arm,weights,mp,mh)
    return row

def load_a(root):
    folder=root/a.OUT;require(digest(folder/'manifest.json')==A_MANIFEST,'25A manifest differs from independently audited upload')
    manifest=read(folder/'manifest.json');verify_files(folder,manifest['files']);d=read(folder/'design.json');cal=read(folder/'calibration.json')
    require(p.object_hash(d)==manifest['design_sha256']==cal['design_sha256']==A_DESIGN,'25A design mismatch')
    require(d['confirmatory_authorized'] is False and cal['confirmatory_authorized'] is False and d['dev']==list(a.DEV) and cal['development_runs']==60 and cal['replays']==20,'25A scope mismatch')
    require(set(manifest['files'])=={'design.json','calibration.json'}|{f'runs/replay_{city}_{seed}_{arm}.json' for city,seed,arm in a.REPLAY}|{f'runs/dev_{city}_{seed}_time_only.json' for city in a.CITIES for seed in a.DEV},'25A inventory')
    verify_files(root,d['source']);weights={};t0={}
    for city in a.CITIES:
        rr=[]
        for seed in a.DEV:
            path=folder/'runs'/f'dev_{city}_{seed}_time_only.json';x=unpack_checkpoint(path);j=x['job'];require(j['design_sha256']==A_DESIGN and j['phase']=='dev' and j['seed']==seed and j['city']==city and j['arm']=='time_only','25A identity');t0[city,seed]=x;rr.extend(x['result']['shadow']['rounds'])
        calculated={name:shadow.slope([r['predictors'][name] for r in rr if r['n']]) for name in shadow.NAMES}
        require(calculated==cal['calibration'][city],'25A calibration mismatch');weights[city]={k:calculated[k]['lambda_clipped'] for k in PREDICTORS}
    return d,weights,t0

def power(n,sd,ni,delta=1.):
    if sd is None or sd<=0:return None
    df=n-1;nc=math.sqrt(n)*delta/sd
    crit=t.ppf(1-ALPHA if ni else 1-ALPHA/2,df)
    # Integrate the defining normal/chi-square mixture of the noncentral t.
    # Direct scipy nct.cdf can return NaN in very small lower tails.
    def integrand(u):
        z=crit*math.sqrt(chi2.ppf(u,df)/df)
        return float(norm.sf(z-nc)+(0 if ni else norm.cdf(-z-nc)))
    value,error=quad(integrand,0,1,epsabs=1e-10,epsrel=1e-9,limit=200)
    require(math.isfinite(value) and error<1e-6 and -1e-9<=value<=1+1e-9,'power integration failure')
    return min(1.,max(0.,value))

def power_report(cells):
    report={}
    for city in a.CITIES:
        for ident,b,target,ni in CONTRASTS:
            values=analysis.effects(cells,city,b,target);s=analysis.summary(values);sd=s['sd'] if not s['missing'] else None;n=s['n'];upper=None if sd is None or sd==0 else sd*math.sqrt((n-1)/chi2.ppf(.025,n-1));lower=None if upper is None else sd*math.sqrt((n-1)/chi2.ppf(.975,n-1))
            report[city+':'+ident]=dict(reference=b,target=target,noninferiority=ni,development_effect=s,sd_ci95=[lower,upper],power={str(k):power(k,sd,ni) for k in (360,600)},power_sd_x1p25={str(k):power(k,sd*1.25 if sd is not None else None,ni) for k in (360,600)},power_sd_upper95={str(k):power(k,upper,ni) for k in (360,600)})
    eligible=[n for n in (360,600) if all(x['power'][str(n)] is not None and x['power'][str(n)]>=.8 for x in report.values())]
    return dict(contrasts=report,provisional_recommendation=min(eligible) if eligible else None,alpha_per_test=ALPHA,superiority_target_pp=1.,ni_true_effect_pp=0.,ni_margin_pp=-1.,confirmatory_authorized=False)

def diagnostics(rows):
    # Per-seed diagnostics retained in each run; this is a compact descriptive
    # summary only. No candidate-as-independent-sample hypothesis tests.
    rr=[q for x in rows for q in x['shadow']['rounds'] if q['n']];n=sum(q['n'] for q in rr);k=sum(q['maximum'] for q in rr)
    def quality(xs):return dict(rounds=len(xs),mean_regret=math.fsum(x['regret'] for x in xs)/len(xs) if xs else None,exact_oracle_fraction=sum(x['exact_oracle'] for x in xs)/len(xs) if xs else None,oracle_overlap_fraction=sum(x['oracle_overlap'] for x in xs)/k if k and len(xs)==len(rr) else None,changed_from_t0_fraction=sum(x['changed_from_t0'] for x in xs)/len(xs) if xs else None)
    out=dict(candidates=n,nonempty_rounds=len(rr),t0=quality([q['t0'] for q in rr]),predictors={})
    for name in shadow.NAMES:
        xs=[q['predictors'][name] for q in rr];strict=sum(x['strict'] for x in xs)
        v=dict(mae_wh=math.fsum(x['abs_error_sum'] for x in xs)/n if n else None,bias_wh=math.fsum(x['signed_error_sum'] for x in xs)/n if n else None,rmse_wh=math.sqrt(math.fsum(x['sq_error_sum'] for x in xs)/n) if n else None,pair_agreement=(sum(x['agree']+.5*x['predicted_ties'] for x in xs)/strict if strict else None),E=quality([x['E'] for x in xs]))
        if xs and all('R' in x for x in xs):v['R']=quality([x['R'] for x in xs])
        out['predictors'][name]=v
    return out

def main(root=ROOT,execute_runs=False):
    root=Path(root);out=root/OUT
    with m.lock(out):
        plan,_,freeze=m.freeze(root);old=a.old_identity(root);da,weights,t0=load_a(root)
        sources,paths,hashes,mp,mh,scalehash=f.work.input_data(root)
        require(hashes==plan['networks']==da['network_hashes'] and mh==plan['model_sha256']==da['model_sha256'] and scalehash==plan['lineage']['scale_manifest'] and freeze==da['freeze_manifest'] and old==da['study1'],'input lineage mismatch')
        source={n:digest(root/n) for n in SOURCE};design=dict(status='DEVELOPMENT_ONLY',confirmatory_authorized=False,stage25a_manifest=A_MANIFEST,stage25a_design=A_DESIGN,study1=old,freeze_manifest=freeze,networks=hashes,model_sha256=mh,source=source,stage25a_source=da['source'],seeds=list(a.DEV),arms=list(ARMS),weights=weights,cap_s=CAP,versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,networkx=nx.__version__))
        require(design['versions']==da['versions'],'environment changed since calibration')
        did=p.object_hash(design);dp=out/'design.json'
        if dp.exists():require(read(dp)==design,'25B design changed')
        else:p.atomic(dp,design)
        require(shutil.disk_usage(root).free>3*1024**3,'need >3 GiB free')
        print('STUDY2 25B DESIGN',did,'60 reused T0 + 540 new runs',flush=True)
        if not execute_runs:return
        runs=out/'runs';fails=out/'failures';runs.mkdir(exist_ok=True);fails.mkdir(exist_ok=True);require(not list(fails.iterdir()),'saved failure requires technical review')
        expected={f'{city}_{seed}_{arm}.json' for city in a.CITIES for seed in a.DEV for arm in ARMS if arm!='T0'}
        require({q.name for q in runs.iterdir()}<=expected,'unexpected checkpoint')
        cells={};diag={};runtime={};done=0;start=time.monotonic();largest=max(q.stat().st_size for q in (root/a.OUT/'runs').glob('*.json'))
        for city in a.CITIES:
            net=m.network(paths[city]);w=weights[city];rows={arm:[] for arm in ARMS}
            for seed in a.DEV:
                c=f.case_for(net,sources[city],seed);m.validate_case(c,seed,plan);nid=hashes[city];casehash=p.object_hash(c)
                x=t0[city,seed];require(x['job']['case_sha256']==casehash and x['job']['network_sha256']==nid and x['job']['model_sha256']==mh,'T0 case changed');base=x['result'];validate(base,c,nid,'T0',w,mp,mh,with_R=False);rows['T0'].append(base)
                for arm in ARMS:
                    if arm=='T0':continue
                    key=f'{city}_{seed}_{arm}';path=runs/(key+'.json');failed=fails/(key+'.json');spec=dict(design_sha256=did,city=city,seed=seed,arm=arm,case_sha256=casehash,network_sha256=nid,model_sha256=mh)
                    if path.exists():row=unpack_checkpoint(path,spec)['result'];validate(row,c,nid,arm,w,mp,mh)
                    else:
                        require(shutil.disk_usage(root).free>2*1024**3+largest*(540-done),'storage projection gate')
                        try:
                            row=execute(net,c,nid,arm,w,mp,mh)
                            # One uninstrumented same-input replay per new arm and city,
                            # on first development seed; verifies no logging feedback.
                            if seed==a.DEV[0]:
                                native=execute(net,c,nid,arm,w,mp,mh,logging=False);require(native['status']=='completed' and p.object_hash(native['result'])==p.object_hash(row['result']),'shadow/native replay mismatch')
                                row['native_replay_exact']=True;row['native_replay_wall_s']=native['wall_s']
                            m.record(path,spec,row)
                        except Exception as e:
                            m.record(failed,spec,dict(status='failure',exception_type=type(e).__name__,reason=str(e)));raise
                    if seed==a.DEV[0]:require(row.get('native_replay_exact') is True,'missing native replay verification')
                    if arm.startswith('R-') and w[arm[2:]]==1:require(p.object_hash(row['result'])==p.object_hash(rows['E-'+arm[2:]][-1]['result']),'unit weight closed-loop mismatch')
                    if arm.startswith('R-') and w[arm[2:]]==0:require(row['result']['assignment_sha256']==base['result']['assignment_sha256'],'zero weight assignment mismatch')
                    largest=max(largest,path.stat().st_size);rows[arm].append(row);done+=1
                    print('STUDY2 25B',done,'/ 540',key,'seconds',round(row['wall_s'],2),'elapsed_min',round((time.monotonic()-start)/60,2),flush=True)
            cells[city]={k:[r['result'] for r in v] for k,v in rows.items()};diag[city]={k:diagnostics(v) for k,v in rows.items()};runtime[city]={k:dict(median_s=float(np.median([r['wall_s'] for r in v])),max_s=max(r['wall_s'] for r in v),total_s=math.fsum(r['wall_s'] for r in v)) for k,v in rows.items()};net.clear_cache();del net,rows
        require(done==540 and {q.name for q in runs.iterdir()}==expected,'incomplete grid')
        report=power_report(cells);comparisons={city:{arm:analysis.direct(cells,city,'T0',arm) for arm in ARMS if arm!='T0'} for city in a.CITIES}
        for city,items in comparisons.items():
            for arm,comparison in items.items():
                svc=comparison['service'];c=svc['completion'];lower=c['ci'][0] if c['ci'] is not None and not c['missing'] else None
                svc['completion_NI_sensitivity']=dict(lower_one_sided_95=lower,margin_pp=-1.,passed=None if lower is None else bool(lower>-1))
                flags=[svc['completion_NI_sensitivity']['passed'],svc['wait']['pass'],svc['ride']['pass']]
                svc['NI_combined_sensitivity_pass']=False if False in flags else None if None in flags else True
        require(a.old_identity(root)==old,'Study 1 changed');require(digest(root/a.OUT/'manifest.json')==A_MANIFEST,'25A manifest changed');verify_files(root/a.OUT,read(root/a.OUT/'manifest.json')['files']);verify_files(root,source);verify_files(root,da['source']);verify_files(root,plan['source_sha256']);_,_,hh,_,mm,ss=f.work.input_data(root);require((hh,mm,ss)==(hashes,mh,scalehash),'input lineage changed')
        result=dict(status='DEVELOPMENT_COMPLETE_NOT_FROZEN',confirmatory_authorized=False,design_sha256=did,weights=weights,development_runs=600,reused_T0=60,new_runs=540,native_replay_checks=18,power=report,comparisons=comparisons,diagnostics=diag,runtime=runtime,largest_checkpoint_bytes=largest,notes='T0 reused from 25A has no R shadow metrics; R metrics on common T0 states will be collected during confirmation. All development estimates descriptive; no calibration refit.')
        rp=out/'development_report.json';p.atomic(rp,result)
        files={str(q.relative_to(out)):digest(q) for q in [dp,rp,*sorted(runs.iterdir())]};p.atomic(out/'manifest.json',dict(status=result['status'],design_sha256=did,files=files))
        target=out/'Fleets_STUDY2_25B_development_evidence.zip'
        with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for rel in [*files,'manifest.json']:z.write(out/rel,rel)
        with zipfile.ZipFile(target) as z:require(z.testzip() is None and set(z.namelist())==set(files)|{'manifest.json'},'archive integrity');require(all(__import__('hashlib').sha256(z.read(k)).hexdigest()==v for k,v in files.items()),'archive checksum')
        print('POWER REVIEW',report,flush=True);print('STUDY2 25B COMPLETE — 540 NEW + 60 REUSED T0; 18 NATIVE REPLAYS; CONFIRMATORY NOT AUTHORIZED',flush=True);print('EVIDENCE',target,'SHA256',digest(target),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--execute-development',action='store_true');main(execute_runs=ap.parse_args().execute_development)
