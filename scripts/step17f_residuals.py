#!/usr/bin/env python3
"""Development-only selection and duration-aware residual diagnostics; no simulator mutation."""
import csv, json, math, os, tempfile, platform
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import numpy as np
from step17e_calibrate import (ROOT, BASE, NAMES, X0, LOW, HIGH, PARTS, partitions,
    read_manifest, digest, load, prepare, assess, parity, predict)


def select_reference(scores):
    # Post-17E decision: use validation retained-trip RMSE, baseline on ties.
    vals={k:float(scores['validation'][k]['retained_trip']['rmse_wh']) for k in ('baseline','calibrated')}
    if not all(math.isfinite(v) and v>=0 for v in vals.values()): raise ValueError('Invalid selection scores')
    return min(vals,key=lambda k:(vals[k], k!='baseline'))


def summarize(values):
    x=np.asarray(values,dtype=float)
    if not len(x) or not np.isfinite(x).all(): raise ValueError('Empty/nonfinite residual sample')
    return {'n':len(x),'mean':float(x.mean()),'std':float(x.std()),'mae':float(abs(x).mean()),
            'rmse':float(np.sqrt(np.mean(x*x))), 'quantiles':{str(q):float(np.quantile(x,q)) for q in (.01,.05,.25,.5,.75,.95,.99)}}


def blocks(groups, keys, x):
    """Exactly reproduce 17E nominal 30s contiguous blocks, retaining identifiers."""
    a,b,t=prepare(groups,keys); y=a[:,-1]; p=predict(a,x)
    starts=np.r_[0,np.flatnonzero(np.diff(b))+1]; ends=np.r_[starts[1:],len(a)]
    timestamps=[(row[0],row[1]) for k in keys for row in sorted(groups[k])]
    result=[]
    for i,j in zip(starts,ends):
        k=keys[t[i]]; d=float(a[i:j,0].sum()); m=float(y[i:j].sum()); pred=float(p[i:j].sum()); r=m-pred
        result.append(dict(vehicle_id=k[0],trip_id=k[1],start_ms=timestamps[i][0],end_ms=timestamps[j-1][1],duration_s=d,distance_m=float(a[i:j,1].sum()),interval_count=int(j-i),measured_wh=m,plant_wh=pred,residual_wh=r,residual_power_w=r*3600/d))
    return result


def diagnostic(rows):
    result={}
    for label,rr in [('all',rows),*((str(v),[r for r in rows if r['vehicle_id']==v]) for v in sorted({r['vehicle_id'] for r in rows}))]:
        duration=sum(r['duration_s'] for r in rr); residual=sum(r['residual_wh'] for r in rr)
        pairs=[(a['residual_power_w'],b['residual_power_w']) for a,b in zip(rr,rr[1:]) if (a['vehicle_id'],a['trip_id'],a['end_ms'])==(b['vehicle_id'],b['trip_id'],b['start_ms'])]
        lag=None
        if len(pairs)>1:
            z=np.asarray(pairs); lag=float(np.corrcoef(z.T)[0,1]) if np.all(z.std(axis=0)>0) else None
        result[label]={'duration_s':duration,'distance_km':sum(r['distance_m'] for r in rr)/1000,'residual_wh':summarize([r['residual_wh'] for r in rr]),'residual_power_w':summarize([r['residual_power_w'] for r in rr]),'duration_weighted_mean_residual_w':3600*residual/duration,'block_duration_s':summarize([r['duration_s'] for r in rr]),'contiguous_lag1_pairs':len(pairs),'contiguous_lag1_power_correlation':lag}
    return result


def coverage(train,valid):
    # Quantiles describe unweighted block-average power, not calibrated PI for arbitrary duration.
    lo,hi=np.quantile([r['residual_power_w'] for r in train],[.05,.95])
    return {'train_quantile_05_w':float(lo),'train_quantile_95_w':float(hi),'validation_fraction_inside':float(np.mean([lo<=r['residual_power_w']<=hi for r in valid]))}


def reproduce_scores(expected,actual):
    for level in ('interval','block','retained_trip'):
        for key,v in expected[level].items():
            if not math.isclose(v,actual[level][key],rel_tol=1e-8,abs_tol=1e-7): raise ValueError(f'17E reproduction mismatch: {level}.{key}')


def main():
    parent=ROOT/'data/eved/processed'; final=parent/'step17f'; e=parent/'step17e'
    if final.exists(): raise SystemExit(f'Output exists, refusing overwrite: {final}')
    parts=partitions(parent); read_manifest(e); report=json.loads((e/'calibration_report.json').read_text())
    if report['held_out_outcomes_used'] is not False: raise ValueError('Held-out access flagged')
    if report['fixed_nominal_parameters']!=asdict(BASE): raise ValueError('Nominal parameter mismatch')
    for name,sha in report['source_manifests'].items():
        if digest(parent/name/'manifest.json')!=sha: raise ValueError('17E source manifest mismatch')
    for name,sha in report['source_sha256'].items():
        if digest(ROOT/name)!=sha: raise ValueError('17E source code mismatch')
    xfit=np.array([report['fitted_parameters'][k] for k in NAMES]);
    if not np.isfinite(xfit).all() or np.any(xfit<LOW) or np.any(xfit>HIGH): raise ValueError('Invalid candidate')
    groups,q,_=load(parent,parts)
    selected={p:sorted(k for k in groups if parts[k]==p and q[k]['accepted_s']/q[k]['source_interval_s']>=.8 and q[k]['accepted_m']>0) for p in PARTS}
    if {p:len(k) for p,k in selected.items()}!=report['retained_trips']: raise ValueError('17E trip count mismatch')
    # Reproduce both models from frozen data rather than trusting reported aggregate scores.
    scores={}
    for p in PARTS:
        a=prepare(groups,selected[p]); scores[p]={}
        for name,x in [('baseline',X0),('calibrated',xfit)]:
            scores[p][name]=assess(*a,x); reproduce_scores(report['scores'][p][name],scores[p][name])
    choice=select_reference(scores); x=X0 if choice=='baseline' else xfit
    params=parity(prepare(groups,selected['train'])[0],x)
    train,valid=(blocks(groups,selected[p],x) for p in PARTS)
    out_report={'status':'development_reference_only','selection_rule':'post-17E choice: minimum validation retained-trip RMSE among two existing models; baseline on ties','selected_reference':choice,'scores':scores,'residual_convention':'measured terminal demand minus deterministic modeled demand, Wh; positive increases demand','diagnostics':{'train':diagnostic(train),'validation':diagnostic(valid)},'train_quantile_validation_check':coverage(train,valid),'held_out_outcomes_used':False,'runtime_residual_enabled':False,'limitations':['Selection rule chosen after viewing validation results; validation is not independent confirmation.','Block residuals have variable durations and may be correlated; do not sample raw Wh per simulator edge or per motion substep.','No empirical residual process has been validated for a new city or integrated into the runtime plant.','Reference is not a validated empirical calibration; held-out evaluation remains pending.'],'source_manifests':{k:digest(parent/k/'manifest.json') for k in ('step17c','step17d','step17e')},'source_sha256':{'scripts/step17f_residuals.py':digest(Path(__file__))},'versions':{'python':platform.python_version(),'numpy':np.__version__}}
    with tempfile.TemporaryDirectory(prefix='.step17f_',dir=parent) as temp:
        out=Path(temp)/'output'; out.mkdir()
        for name,obj in [('reference_vehicle_params.json',asdict(params)),('residual_report.json',out_report)]: (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        for label,rows in [('train',train),('validation',valid)]:
            with (out/f'{label}_block_residuals.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        (out/'manifest.json').write_text(json.dumps({p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir())},indent=2)+'\n')
        os.rename(out,final)
    print('=== REFERENCE SELECTION ==='); print(choice)
    for p in PARTS:
        for label,r in out_report['diagnostics'][p].items():
            print(p,label,'blocks',r['residual_wh']['n'],'mean residual W (duration weighted)',round(r['duration_weighted_mean_residual_w'],3),'power RMSE W',round(r['residual_power_w']['rmse'],3),'lag1',r['contiguous_lag1_power_correlation'])
    print('=== RESIDUAL DISTRIBUTION TRANSFER ==='); print(json.dumps(out_report['train_quantile_validation_check'],indent=2))
    print('Outputs:',final); print('STEP 17F PASS: development residual audit complete; runtime integration and held-out evaluation pending')

if __name__=='__main__': main()
