#!/usr/bin/env python3
"""Read-only audit and frozen STEP21 confirmatory statistics; no simulations."""
from pathlib import Path
import csv, json, math, html, os, tempfile
import numpy as np
from scipy import stats
import step22_main as m
from step21_readiness import read, digest, verify_files, require

ROOT=m.ROOT
FAMILY=m.z.PRIMARY
ON=('chicago_on','ann_arbor_on')
SCALES=(0,100,300,1000)
ERROR_ARMS=('energy_oracle','error_100','error_300','error_1000')
DIRECT=(('flat_oracle_vs_standard','chicago_flat_off','time_ride','energy_oracle'),('flat_oracle_vs_equivalent','chicago_flat_off','time_ride_equivalent','energy_oracle'),('flat_oracle_vs_placebo','chicago_flat_off','placebo','energy_oracle'))
METRICS=('requests','picked_up','completed','rejected','onboard_at_end','unpicked_at_end','completion_rate','pooled_completed','pooling_rate_completed','vehicle_km','empty_vehicle_km','passenger_km','pooled_vehicle_km','battery_wh_per_completed','battery_net_depletion_wh','battery_wh_per_passenger_km','plant_net_demand_wh','traction_wh','auxiliary_wh','regen_before_soc_clipping_wh','grid_charging_wh','battery_added_wh','charging_loss_wh','charge_sessions','initial_battery_wh','final_battery_wh','vehicles_ever_below_reserve','reserve_breach_steps','battery_deficit_wh','battery_overflow_wh','missing_grade_km','stranded_vehicles','prediction_n','prediction_mae_wh','prediction_rmse_wh','prediction_bias_wh','dispatch_rounds','dispatch_assignments','dispatch_feasible_pairs')

def finite(v):return isinstance(v,(int,float,np.number)) and math.isfinite(v)
def val(v):return float(v) if finite(v) else None

def summary(x,alpha=.05):
    a=np.array([float(v) for v in x if finite(v)],dtype=float); n=len(a)
    r=dict(n_expected=len(x),n=n,missing=len(x)-n,mean=None,sd=None,ci=None,p=None,status='unavailable')
    if n: r.update(mean=float(a.mean()),minimum=float(a.min()),maximum=float(a.max()),median=float(np.median(a)))
    if n<2:return r
    # Detect exactly constant values without numerical noise from mean subtraction.
    sd=0. if np.all(a==a[0]) else float(a.std(ddof=1));mu=float(a.mean());se=sd/math.sqrt(n)
    half=float(stats.t.ppf(1-alpha/2,n-1))*se
    r.update(sd=sd,ci=[mu-half,mu+half],status='complete' if n==len(x) else 'defined_only_exploratory')
    if sd==0:r['status']='constant_no_parametric_test' if n==len(x) else 'defined_only_exploratory'
    elif n==len(x):r['p']=float(2*stats.t.sf(abs(mu/se),n-1))
    return r

def holm(ps):
    vals=[1. if p is None else p for p in ps]; order=sorted(range(len(vals)),key=lambda i:vals[i]);out=[0.]*len(vals); running=0.
    for j,i in enumerate(order):
        running=max(running,min(1.,(len(vals)-j)*vals[i]));out[i]=running
    return out

def ratio(b,a,key):
    x,y=b.get(key),a.get(key)
    return 100*(1-y/x) if finite(x) and x>0 and finite(y) else None

def diff(b,a):return a-b if finite(a) and finite(b) else None

def combine(*xs,weights):
    return [sum(w*v for w,v in zip(weights,vs)) if all(finite(v) for v in vs) else None for vs in zip(*xs,strict=True)]

def records(cells,cell,arm):return [r['summary'] for r in cells[cell][arm]]
def effects(cells,cell,b,a,key='battery_wh_per_completed'):
    return [ratio(x,y,key) for x,y in zip(records(cells,cell,b),records(cells,cell,a),strict=True)]

def service(cells,cell,b,a):
    B,A=records(cells,cell,b),records(cells,cell,a)
    completion=[100*(y['completion_rate']-x['completion_rate']) for x,y in zip(B,A,strict=True)]
    c=summary(completion,.10); c.pop('p'); c['tost_p']=None
    if not c['missing'] and c['sd'] is not None and c['sd']>0:
        se=c['sd']/math.sqrt(c['n']);c['tost_p']=float(max(stats.t.sf((c['mean']+1)/se,c['n']-1),stats.t.cdf((c['mean']-1)/se,c['n']-1)))
    c['margin_pp']=1.; c['pass']=None if c['missing'] or c['ci'] is None else bool(c['ci'][0]>-1 and c['ci'][1]<1)
    # constant complete differences have a degenerate descriptive bound; report no parametric p.
    out={'completion':c}
    for name,key in [('wait','wait_s_picked'),('ride','ride_s_completed')]:
        d=[diff(x[key]['mean'],y[key]['mean']) for x,y in zip(B,A,strict=True)];s=summary(d,.10);s.pop('p');s['noninferiority_p']=None
        if not s['missing'] and s['sd'] is not None and s['sd']>0:s['noninferiority_p']=float(stats.t.cdf((s['mean']-60)/(s['sd']/math.sqrt(s['n'])),s['n']-1))
        s['upper_one_sided_95']=s['ci'][1] if s['ci'] is not None else None;s['margin_s']=60.;s['pass']=None if s['missing'] or s['ci'] is None else bool(s['ci'][1]<60);out[name]=s
    flags=[v['pass'] for v in out.values()];out['all_pass']=False if False in flags else None if None in flags else True
    return out

def direct(cells,cell,b,a):
    B,A=records(cells,cell,b),records(cells,cell,a)
    bs,ars=cells[cell][b],cells[cell][a]
    return dict(cell=cell,baseline=b,arm=a,energy=summary(effects(cells,cell,b,a)),total_fleet_saving=summary(effects(cells,cell,b,a,'battery_net_depletion_wh')),service=service(cells,cell,b,a),common_completed=summary([len(set(x['completed_ids'])&set(y['completed_ids'])) for x,y in zip(bs,ars,strict=True)]),same_assignment_count=sum(x['assignment_sha256']==y['assignment_sha256'] for x,y in zip(bs,ars,strict=True)),wait_p95_difference=summary([diff(x['wait_s_picked']['p95'],y['wait_s_picked']['p95']) for x,y in zip(B,A,strict=True)]),ride_p95_difference=summary([diff(x['ride_s_completed']['p95'],y['ride_s_completed']['p95']) for x,y in zip(B,A,strict=True)]))

def primary_values(cells):
    v={k:effects(cells,c,b,a) for k,c,b,a in DIRECT}
    ce,ae,cf,af=[effects(cells,c,'time_ride','energy_oracle') for c in ('chicago_on','ann_arbor_on','chicago_off','ann_arbor_off')]
    v['network_contrast_on']=combine(ae,ce,weights=(1,-1))
    v['regen_interaction_mean_networks']=combine(ce,cf,ae,af,weights=(.5,-.5,.5,-.5))
    v['learned_vs_standard_mean_networks']=combine(*(effects(cells,c,'time_ride','energy_learned') for c in ON),weights=(.5,.5))
    return v

def analyze(cells,seeds):
    values=primary_values(cells);primary={}
    for k in FAMILY:
        s=summary(values[k]);s['ci_bonferroni_99_1667']=summary(values[k],.05/6)['ci'];primary[k]=s
    for k,p in zip(FAMILY,holm([primary[k]['p'] for k in FAMILY]),strict=True):
        s=primary[k];s['holm_p']=p;s['reject_zero']=s['p'] is not None and p<=.05
        ci=s['ci_bonferroni_99_1667'];s['positive_effect_supported']=bool(s['reject_zero'] and s['mean']>0);s['positive_saving_supported']=s['positive_effect_supported'] if k not in ('network_contrast_on','regen_interaction_mean_networks') else None;s['simultaneous_ci_above_1pp']=bool(not s['missing'] and ci and ci[0]>1 and s['p'] is not None)
    comparisons={}
    for cell,arms in cells.items():
        for a in arms:
            if a!='time_ride':comparisons[f'{cell}:{a}']=direct(cells,cell,'time_ride',a)
    for k,c,b,a in DIRECT:
        r=direct(cells,c,b,a);primary[k]['service']=r['service'];primary[k]['direct_comparison']=r;primary[k]['energy_with_service_gate']=bool(primary[k]['positive_saving_supported'] and r['service']['all_pass'] is True)
    s=primary['learned_vs_standard_mean_networks'];s['service_by_network']={c:comparisons[f'{c}:energy_learned']['service'] for c in ON};s['energy_with_service_gate']=bool(s['positive_saving_supported'] and all(x['all_pass'] is True for x in s['service_by_network'].values()))
    error={};brackets={}
    for cell in ON:
        er=[]
        for sig,a in zip(SCALES,ERROR_ARMS,strict=True):
            r=summary(effects(cells,cell,'time_ride',a),.05/8);r['sigma_wh_per_km']=sig;r['arm']=a;r['service_gate']=comparisons[f'{cell}:{a}']['service']['all_pass'];er.append(r)
        error[cell]=er;brackets[cell]=[]
        for lo,hi in zip(er,er[1:]):
            if lo['status']=='complete' and hi['status']=='complete' and lo['ci'] and hi['ci'] and lo['ci'][0]>0 and hi['ci'][1]<0 and lo['service_gate'] is True:
                brackets[cell].append([lo['sigma_wh_per_km'],hi['sigma_wh_per_km']])
    placebo=[r['summary']['placebo_diagnostics'] for r in cells['chicago_flat_off']['placebo']];eligible=sum(x['eligible_rounds'] for x in placebo);changed=sum(x['placebo_changed_rounds'] for x in placebo)
    return dict(primary=primary,comparisons=comparisons,error_sensitivity=error,transition_brackets=brackets,placebo=dict(calibrated_probability=41/45,eligible_rounds=eligible,changed_rounds=changed,application_rate=changed/eligible if eligible else None),seeds=len(seeds)),values

def audit(root):
    out=root/'results/step22/main';plan,_,freeze_manifest=m.freeze(root);manifest=read(out/'manifest.json');design=read(out/'design.json');expected=set(plan['job_keys']);files={'design.json'}|{'runs/'+k+'.json' for k in expected}
    require(manifest['status']=='MAIN_COMPLETE' and manifest['completed']==len(expected)==8640 and manifest['protocol_sha256']==m.EXPECTED,'main not complete')
    require(set(manifest['files'])==files,'main manifest inventory mismatch');verify_files(out,manifest['files'])
    require({p.name for p in (out/'runs').iterdir()}=={k+'.json' for k in expected} and not list((out/'failures').iterdir()),'unexpected checkpoint or failure record')
    require(design==dict(status='MAIN_EXECUTION',protocol_sha256=m.EXPECTED,freeze_manifest_sha256=freeze_manifest,runner_sha256=digest(root/'scripts/step22_main.py'),job_keys=plan['job_keys'],result_format=1),'main design mismatch')
    sources,paths,hashes,mp,mh,scalehash=m.f.work.input_data(root)
    require(hashes==plan['networks'] and mh==plan['model_sha256'] and scalehash==plan['lineage']['scale_manifest'],'input lineage mismatch')
    require(digest(root/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml')==plan['flat_sha256'],'flat graph mismatch')
    cases={}
    for city in ('chicago','ann_arbor'):
        net=m.network(paths[city]);cases[city]={}
        for seed in plan['seeds']:
            c=m.f.case_for(net,sources[city],seed);m.validate_case(c,seed,plan);cases[city][seed]=c
        net.clear_cache();del net;print('CASE IDENTITIES VERIFIED',city,len(cases[city]),flush=True)
    cells={};runtime=0.
    for cell,arms in plan['cells'].items():
        city='ann_arbor' if cell.startswith('ann_arbor') else 'chicago';cells[cell]={}
        for a in arms:
            rr=[]
            for seed in plan['seeds']:
                c=cases[city][seed];spec=m.job_spec(plan,cell,seed,a,c);row=m.load(out/'runs'/f'{cell}_{seed}_{a}.json',spec,c,mp);runtime+=row['wall_s'];rr.append(row['result'])
            cells[cell][a]=rr
        print('CELL VERIFIED',cell,len(arms)*len(plan['seeds']),flush=True)
    return plan,cells,dict(protocol_sha256=m.EXPECTED,main_manifest_sha256=digest(out/'manifest.json'),freeze_manifest_sha256=freeze_manifest,verified_jobs=len(expected),sum_run_wall_s=runtime)

def write_csv(path,rows):
    rows=list(rows);fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=fields);w.writeheader();w.writerows(rows)

def flatten_stats(s):return {k:v for k,v in s.items() if k not in ('ci',) and not isinstance(v,(dict,list))}|{'ci_low':s['ci'][0] if s.get('ci') else None,'ci_high':s['ci'][1] if s.get('ci') else None}

def metric_row(cell,arm,r):
    s=r['summary'];out=dict(cell=cell,arm=arm,seed=s['seed'],**{k:s.get(k) for k in METRICS});out.update({f'{name}_{k}':s[name][k] for name in ('wait_s_picked','ride_s_completed') for k in ('n','mean','p95')});out['distance_weighted_occupancy']=s['passenger_km']/s['vehicle_km'] if s['vehicle_km']>0 else None;out['pooled_vehicle_distance_fraction']=s['pooled_vehicle_km']/s['vehicle_km'] if s['vehicle_km']>0 else None;out['assignment_sha256']=r['assignment_sha256'];return out

def forest(path,rows,title,subtitle):
    # Dependency-free publication vector figure; separate panels in separate SVGs.
    vals=[v for _,s in rows for v in (s.get('ci') or [])]+[0,1];lo=min(vals);hi=max(vals);pad=max(1,(hi-lo)*.1);lo-=pad;hi+=pad
    W=1000;L=350;R=940;H=115+len(rows)*48;X=lambda v:L+(v-lo)/(hi-lo)*(R-L);esc=html.escape
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">','<rect width="100%" height="100%" fill="white"/>',f'<g font-family="Arial, sans-serif" fill="#222"><text x="20" y="28" font-size="21" font-weight="bold">{esc(title)}</text><text x="20" y="51" font-size="13">{esc(subtitle)}</text>']
    for v,dash in [(0,'6 4'),(1,'2 4')]:parts.append(f'<line x1="{X(v)}" x2="{X(v)}" y1="68" y2="{H-40}" stroke="#888" stroke-dasharray="{dash}"/>')
    for i,(label,s) in enumerate(rows):
        y=84+i*48;parts.append(f'<text x="20" y="{y+5}" font-size="15">{esc(label)}</text>')
        if s['ci'] is not None and s['mean'] is not None and not s['missing']:
            a,b=s['ci'];x=X(s['mean']);parts.append(f'<line x1="{X(a)}" x2="{X(b)}" y1="{y}" y2="{y}" stroke="#1f567d" stroke-width="2.5"/><circle cx="{x}" cy="{y}" r="5" fill="#1f567d"/><text x="{min(R-125,max(L,X(a)))}" y="{y+18}" font-size="11">{s["mean"]:.2f} [{a:.2f}, {b:.2f}]</text>')
        else:parts.append(f'<text x="{L}" y="{y}" font-size="12">Unavailable</text>')
    parts.append(f'<line x1="{L}" x2="{R}" y1="{H-40}" y2="{H-40}" stroke="#222"/>')
    for v in np.linspace(lo,hi,6):parts.append(f'<text x="{X(v)}" y="{H-24}" text-anchor="middle" font-size="11">{v:.1f}</text>')
    parts.append(f'<text x="{(L+R)/2}" y="{H-7}" text-anchor="middle" font-size="12">Effect (percentage points)</text></g></svg>');path.write_text('\n'.join(parts),encoding='utf-8')

def outputs(out,plan,cells,identity):
    report,values=analyze(cells,plan['seeds']);report.update(identity,status='ANALYSIS_COMPLETE',limitations=['Controlled synthetic opt-in pooling demand; two fixed networks, not city-level population inference.','Modeled deterministic steady-speed plant, no kinetic braking or empirical residual injection; oracle not measured truth.','Conditional waiting/ride means and p95 are per-run summaries, not pooled passenger quantiles.','Constant sample effects have descriptive degenerate intervals and no parametric p; missing effects are exploratory only.','No operational MAE threshold or interpolation. Error sigma is an imposed ranking perturbation; on-policy prediction errors are not common-panel errors.','Service margins are prespecified descriptive defaults; not separately approved. No causal terrain attribution.','Energy per completion does not estimate energy of the common served population.'])
    m.pilot.atomic(out/'analysis_report.json',report)
    write_csv(out/'primary_results.csv',[dict(contrast=k,**flatten_stats(s),simultaneous_low=s['ci_bonferroni_99_1667'][0] if s['ci_bonferroni_99_1667'] else None,simultaneous_high=s['ci_bonferroni_99_1667'][1] if s['ci_bonferroni_99_1667'] else None) for k,s in report['primary'].items()])
    write_csv(out/'primary_seed_effects.csv',[{'seed':seed,**{k:values[k][i] for k in FAMILY}} for i,seed in enumerate(plan['seeds'])])
    all_rows=[metric_row(c,a,r) for c,arms in cells.items() for a,rs in arms.items() for r in rs];write_csv(out/'run_metrics.csv',all_rows)
    metrics=[k for k in all_rows[0] if k not in ('cell','arm','seed','assignment_sha256')];write_csv(out/'arm_metrics.csv',[dict(cell=c,arm=a,metric=k,**{key:value for key,value in flatten_stats(summary([r[k] for r in rr])).items() if key!='p'}) for c,arms in cells.items() for a in arms for rr in [[r for r in all_rows if r['cell']==c and r['arm']==a]] for k in metrics])
    comps=list(report['comparisons'].values())+[report['primary'][k]['direct_comparison'] for k,_,_,_ in DIRECT if k!='flat_oracle_vs_standard'];write_csv(out/'paired_comparisons.csv',[dict(cell=r['cell'],baseline=r['baseline'],arm=r['arm'],endpoint=k,**flatten_stats(r[k])) for r in comps for k in ('energy','total_fleet_saving','common_completed','wait_p95_difference','ride_p95_difference')])
    write_csv(out/'service_gates.csv',[dict(cell=r['cell'],baseline=r['baseline'],arm=r['arm'],endpoint=k,all_pass=r['service']['all_pass'],**flatten_stats(r['service'][k])) for r in comps for k in ('completion','wait','ride')])
    write_csv(out/'error_sensitivity.csv',[dict(cell=c,**flatten_stats(s)) for c,ss in report['error_sensitivity'].items() for s in ss])
    labels=['Flat oracle vs standard','Flat oracle vs equivalent','Flat oracle vs placebo','Ann Arbor minus Chicago','Mean regeneration interaction','Mean learned vs standard'];forest(out/'figure_primary.svg',[(l,dict(report['primary'][k],ci=report['primary'][k]['ci_bonferroni_99_1667'])) for l,k in zip(labels,FAMILY,strict=True)],'Primary confirmatory contrasts','Bonferroni simultaneous 99.1667% intervals; zero and +1 pp reference lines')
    forest(out/'figure_error_sensitivity.svg',[(f'{c.replace("_on", "").replace("_", " ").title()} | sigma {s["sigma_wh_per_km"]}',s) for c,ss in report['error_sensitivity'].items() for s in ss],'Controlled prediction-error sensitivity','Exploratory simultaneous 99.375% intervals; sigma in Wh/km, not achieved MAE')
    return report

def main(root=ROOT):
    main_dir=root/'results/step22/main';require(main_dir.is_dir(),'main directory missing')
    with m.lock(main_dir):
        plan,cells,identity=audit(root);out=root/'results/step23/analysis';out.parent.mkdir(parents=True,exist_ok=True)
        if out.exists():
            manifest=read(out/'manifest.json');require(manifest['identity']==identity and manifest['analysis_script_sha256']==digest(Path(__file__)),'analysis identity changed; no overwrite');verify_files(out,manifest['files']);report=read(out/'analysis_report.json')
        else:
            with tempfile.TemporaryDirectory(prefix='step23-',dir=out.parent) as tmp:
                stage=Path(tmp)/'analysis';stage.mkdir();report=outputs(stage,plan,cells,identity);m.pilot.atomic(stage/'manifest.json',dict(identity=identity,analysis_script_sha256=digest(Path(__file__)),files={p.name:digest(p) for p in stage.iterdir()}));os.rename(stage,out)
        print('PRIMARY RESULTS',json.dumps({k:{x:s[x] for x in ('n','mean','ci','ci_bonferroni_99_1667','holm_p','reject_zero','positive_effect_supported','positive_saving_supported','simultaneous_ci_above_1pp')} for k,s in report['primary'].items()},allow_nan=False),flush=True)
        for k,r in report['comparisons'].items():print('COMPARISON',k,json.dumps(dict(saving=r['energy']['mean'],ci95=r['energy']['ci'],total_saving=r['total_fleet_saving']['mean'],completion_pp=r['service']['completion']['mean'],wait_s=r['service']['wait']['mean'],ride_s=r['service']['ride']['mean'],service_gate=r['service']['all_pass']),allow_nan=False))
        print('PRIMARY SERVICE',json.dumps({k:{x:v for x,v in s.items() if x in ('energy_with_service_gate','service','service_by_network')} for k,s in report['primary'].items()},allow_nan=False));print('ERROR SENSITIVITY',json.dumps(report['error_sensitivity'],allow_nan=False));print('TRANSITION BRACKETS',json.dumps(report['transition_brackets']));print('PLACEBO',json.dumps(report['placebo']));print('STEP 23 ANALYSIS COMPLETE — 8640/8640 VERIFIED');print('Outputs:',out)

if __name__=='__main__':main()
