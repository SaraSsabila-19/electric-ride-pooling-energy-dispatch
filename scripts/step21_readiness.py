#!/usr/bin/env python3
"""Read-only STEP20 audit and non-authorizing protocol readiness report."""
import hashlib, json, math, statistics, shutil, tempfile
from pathlib import Path
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]
ARMS=('time_only','time_ride_equivalent','time_ride','energy_learned','energy_only','placebo','energy_oracle','error_100','error_300','error_1000')
SEEDS=range(21001,21031)

def require(ok,msg):
    if not ok: raise ValueError(msg)

def read(p): return json.loads(p.read_text())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def objhash(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def verify_files(root,files):
    require(isinstance(files,dict) and bool(files),'empty manifest')
    for name,sha in files.items():
        p=(root/name).resolve()
        require(p.is_relative_to(root.resolve()) and p.is_file(),'missing/unsafe manifest path: '+name)
        require(digest(p)==sha,'checksum mismatch: '+name)
def checkpoint(p):
    x=read(p); require(objhash(x['result'])==x['result_sha256'],'bad result hash: '+p.name)
    return x['result']
def expected_runs():
    return ({f'correction_{a}' for a in ('time_ride','energy_learned','energy_oracle')}
            | {f'cal_{s}' for s in range(20001,20011)}
            | {f'pilot_{s}_{a}' for s in SEEDS for a in ARMS}
            | {f'{label}_{s}_{a}' for label in ('flat','no_regen','flat_no_regen') for s in range(21001,21004) for a in ('time_ride','energy_oracle')})
def stats(values,level=.95):
    require(len(values)>=2 and all(math.isfinite(v) for v in values),'invalid paired values')
    n=len(values); m=statistics.mean(values); sd=statistics.stdev(values); half=float(t.ppf((1+level)/2,n-1))*sd/math.sqrt(n)
    return {'n':n,'mean':m,'sd':sd,'ci':[m-half,m+half]}
def paired(base,other):
    total=[]; ratio=[]; completion=[]; common=[]; same=0; undefined=0
    for b,a in zip(base,other,strict=True):
        x,y=b['summary'],a['summary']; require(x['seed']==y['seed'],'unpaired seed')
        require(x['requests']==y['requests']==24,'request count mismatch')
        require(x['battery_net_depletion_wh']>0,'invalid baseline energy')
        total.append(100*(1-y['battery_net_depletion_wh']/x['battery_net_depletion_wh']))
        if x['battery_wh_per_completed'] is not None and x['battery_wh_per_completed']>0 and y['battery_wh_per_completed'] is not None:
            ratio.append(100*(1-y['battery_wh_per_completed']/x['battery_wh_per_completed']))
        else: undefined+=1
        completion.append(100*(y['completion_rate']-x['completion_rate']))
        common.append(len(set(b['completed_ids'])&set(a['completed_ids'])))
        same+= b['assignments']==a['assignments']
    svc=stats(completion,.90)
    return {'energy_per_completed_saving_pct':stats(ratio) if len(ratio)>=2 else None,'total_fleet_saving_pct':stats(total),
            'completion_difference_pp_90ci':svc,'illustrative_tost_1pp_pass':svc['ci'][0]>-1 and svc['ci'][1]<1,
            'common_completed_mean':statistics.mean(common),'identical_assignment_seeds':same,'undefined_ratio_pairs':undefined,
            'completed_total':sum(a['summary']['completed'] for a in other)}
def audit(root):
    p=root/'results/step20'; manifest=read(p/'manifest.json'); verify_files(p,manifest['files'])
    design=read(p/'pilot_design.json'); report=read(p/'pilot_report.json'); did=objhash(design)
    require(did==manifest['design_sha256']==report['design_sha256'],'design hash mismatch')
    require(tuple(design['pilot_seeds'])==tuple(SEEDS) and tuple(design['arms'])==ARMS,'unexpected pilot design')
    verify_files(root,design['sources'])
    for key,path in [('step19_manifest_sha256','data/processed/chicago/step19/manifest.json'),('step18_manifest_sha256','data/eved/processed/step18/manifest.json')]:
        require(digest(root/path)==design[key],'upstream manifest changed: '+path)
        m=read(root/path)
        files=m['outputs'] if 'outputs' in m else {name:meta['sha256'] for name,meta in m.items()}
        verify_files((root/path).parent,files)
    names=expected_runs(); require(len(names)==331,'internal expected count')
    require({x.stem for x in (p/'runs').glob('*.json')}==names|{'edge_21001','edge_21002'},'missing or extra checkpoint')
    for name in names|{'edge_21001','edge_21002'}:
        require('runs/'+name+'.json' in manifest['files'],'checkpoint not in manifest')
        checkpoint(p/'runs'/(name+'.json'))
    runs={a:[checkpoint(p/'runs'/f'pilot_{s}_{a}.json') for s in SEEDS] for a in ARMS}
    for a,rs in runs.items():
        require([r['summary']['seed'] for r in rs]==list(SEEDS),'seed order')
    comparisons={a:paired(runs['time_ride'],rs) for a,rs in runs.items() if a!='time_ride'}
    for a,x in comparisons.items():
        old=report['comparisons_vs_time_ride'][a]['per_completed_saving_pp']; new=x['energy_per_completed_saving_pct']
        require(new is not None and old['n']==new['n'] and math.isclose(old['mean'],new['mean'],abs_tol=1e-10),'reported result mismatch: '+a)
        x['conditional_pilot_n_80pct']=old['n_for_80pct_power_0p5pp_bonferroni6']
    return {'status':'BLOCKED_NOT_FROZEN','authorization_for_main_campaign':False,'verified_simulation_checkpoints':331,'verified_edge_panels':2,
            'design_sha256':did,'step20_manifest_sha256':digest(p/'manifest.json'),'comparisons':comparisons,
            'learned_vs_placebo_exploratory':paired(runs['placebo'],runs['energy_learned']),
            'placebo':report['placebo'],'fixed_edge_panel':report['fixed_edge_panel'],
            'blockers':['Second independent network not integrated','Only one rounded demand bin and small 24-request/12-vehicle scenario; final-scale paired pilot absent','Motion, terrain and speed assumptions not validated; no kinetic braking in pilot','Empirical residual transfer not established; insertion-level prediction accuracy not established','Primary contrasts, service margins, threshold rule and final seed budget not approved'],
            'notes':['90% completion intervals and +/-1 pp TOST indicators are descriptive development diagnostics, not confirmatory claims.','No simulator or protocol lock modified.','This audit verifies recorded source/data hashes and saved checkpoint payloads, not independent simulation replay.']}
def main():
    report=audit(ROOT); out=ROOT/'results/step21'; out.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out,mode='w',delete=False) as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n'); tmp=Path(f.name)
    tmp.replace(out/'readiness_report.json')
    print('=== STEP21 READINESS ===')
    for a,x in report['comparisons'].items(): print(a,json.dumps(x,sort_keys=True))
    print('LEARNED VS PLACEBO (exploratory)',json.dumps(report['learned_vs_placebo_exploratory']))
    print('BLOCKERS',json.dumps(report['blockers']))
    print('STEP 21 AUDIT PASS: 331 simulation checkpoints verified; PROTOCOL NOT FROZEN; main campaign blocked')
    print('Output:',out/'readiness_report.json')
if __name__=='__main__': main()
