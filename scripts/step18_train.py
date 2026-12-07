#!/usr/bin/env python3
"""One-shot development fit and locked independent evaluation, no plant mutation."""
import csv, gzip, json, math, os, platform, tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import numpy as np
from step17e_calibrate import (ROOT, BASE, X0, NAMES, partitions, read_manifest, digest, interval, floatval, prepare, predict, metrics)
from fleets.energy.learned import LearnedModel, PHYS_FIELDS, features, design, load_model
from fleets.energy.predictor import DistanceGradePredictor
from fleets.vehicle import Vehicle

PARTS=('train','validation','test','external_vehicle')
ALPHAS=(.001,.01,.1,1.,10.)

def load_partition(parent,parts,allowed):
    c=parent/'step17c'; elevation={}; groups=defaultdict(list); q=defaultdict(Counter)
    with gzip.open(c/'bev_samples.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            k=int(float(r['VehId'])),int(float(r['Trip']))
            if parts[k] not in allowed: continue
            key=(*k,float(r['Timestamp(ms)']))
            if key in elevation: raise ValueError('duplicate sample')
            elevation[key]=floatval(r['Elevation Smoothed[m]'])
    with gzip.open(c/'intervals.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            k=int(r['vehicle_id']),int(r['trip_id'])
            if parts[k] not in allowed: continue
            t0,t1=float(r['t0_ms']),float(r['t1_ms']); dt=float(r['dt_s']); q[k]['source_s']+=dt
            a,reason=interval(r,elevation[(*k,t0)],elevation[(*k,t1)])
            q[k][reason]+=1
            if a is not None:
                q[k]['accepted_s']+=dt; q[k]['accepted_m']+=a[1]; groups[k].append((t0,t1,*a))
    return groups,q

def block_data(groups,q,parts,part):
    keys=sorted(k for k in groups if parts[k]==part and q[k]['source_s']>0 and q[k]['accepted_s']/q[k]['source_s']>=.8 and q[k]['accepted_m']>0)
    if not keys: raise ValueError('empty partition '+part)
    a,b,t=prepare(groups,keys); agg=lambda v:np.bincount(b,weights=v)
    dt,d=agg(a[:,0]),agg(a[:,1]); rise=agg(a[:,1]*a[:,4]/np.hypot(1,a[:,4])); sine=np.divide(rise,d,out=np.zeros_like(d),where=d>0); grade=sine/np.sqrt(1-sine*sine)
    ids=t[np.r_[True,np.diff(b)!=0]]; y=agg(a[:,-1]); plant=agg(predict(a,X0))
    v=Vehicle('audit',0,0,12000,BASE); base=DistanceGradePredictor(reference_speed_mps=10.)
    phys=np.array([base.predict_segment(v,distance_m=float(di),grade=float(gi),passenger_count=0).predicted_energy_wh if di>0 else BASE.aux_power_w*ti/3600 for di,ti,gi in zip(d,dt,grade)])
    return dict(dt=dt,d=d,grade=grade,trip=ids,y=y,plant=plant,base=phys,keys=keys,features=np.array([features(di,ti,gi) for di,ti,gi in zip(d,dt,grade)]),expected_trips=sum(p==part for p in parts.values()))

def fit_model(data,degree,alpha):
    f=data['features']; dt=data['dt']; center=f.mean(0); scale=f.std(0); scale=np.where(scale>1e-12,scale,1.)
    z=design((f-center)/scale,degree); z=np.column_stack((np.ones(len(z)),z)); w=np.sqrt(dt/dt.mean()); target=(data['y']-data['base'])*3600/dt
    # Ridge on duration-weighted average power, intercept unpenalized.
    zw=z*w[:,None]; reg=np.eye(z.shape[1])*alpha*len(z); reg[0,0]=0
    coef=np.linalg.solve(zw.T@zw+reg,zw.T@(target*w))
    return LearnedModel(degree,alpha,tuple(center),tuple(scale),tuple(f.min(0)),tuple(f.max(0)),float(coef[0]),tuple(coef[1:]),tuple(getattr(BASE,k) for k in PHYS_FIELDS))

def infer(model,data):
    f=data['features']; valid=np.all((f>=np.array(model.lower)-1e-9)&(f<=np.array(model.upper)+1e-9),axis=1)
    correction=np.zeros(len(f)); z=design((f[valid]-model.center)/model.scale,model.degree); correction[valid]=(model.intercept_w+z@model.coefficients_w)*data['dt'][valid]/3600
    return data['base']+correction,valid

def score(data, pred):
    y=data['y']; t=data['trip']; agg=lambda x:np.bincount(t,weights=x)
    report={'block':metrics(y,pred),'retained_trip':metrics(agg(y),agg(pred)),'vehicle':{}}
    for v in sorted(set(k[0] for k in data['keys'])):
        ix=np.array([k[0]==v for k in data['keys']]); report['vehicle'][str(v)]=metrics(agg(y)[ix],agg(pred)[ix])
    return report

def choose(train,val):
    results=[]; models=[]
    for degree in (1,2):
        for alpha in ALPHAS:
            model=fit_model(train,degree,alpha); p,support=infer(model,val); m=score(val,p)
            results.append(dict(degree=degree,alpha=alpha,validation=m,support_fraction=float(support.mean())))
            models.append(model)
    i=min(range(len(results)),key=lambda i:(results[i]['validation']['retained_trip']['rmse_wh'],results[i]['validation']['block']['rmse_wh'],results[i]['degree'],-results[i]['alpha']))
    return models[i],results,i

def evaluate(model,data):
    p,support=infer(model,data)
    return {'retained_trips':len(data['keys']),'partition_trips':data['expected_trips'],'duration_s':float(data['dt'].sum()),'distance_km':float(data['d'].sum()/1000),'support_fraction':float(support.mean()),'learned':score(data,p),'distance_grade':score(data,data['base']),'trajectory_plant_privileged':score(data,data['plant'])}

def main():
    parent=ROOT/'data/eved/processed'; final=parent/'step18'
    if final.exists(): raise SystemExit('STEP18 output already exists; refusing to overwrite held-out results')
    parts=partitions(parent)
    for name in ('step17e','step17f'): read_manifest(parent/name)
    f=json.loads((parent/'step17f/residual_report.json').read_text())
    if f['selected_reference']!='baseline' or f['held_out_outcomes_used'] is not False or json.loads((parent/'step17f/reference_vehicle_params.json').read_text())!=asdict(BASE): raise ValueError('17F reference mismatch')
    for name,sha in f['source_manifests'].items():
        if digest(parent/name/'manifest.json')!=sha: raise ValueError('17F lineage mismatch')
    for name,sha in f['source_sha256'].items():
        if digest(ROOT/name)!=sha: raise ValueError('17F code mismatch')
    groups,q=load_partition(parent,parts,('train','validation')); train=block_data(groups,q,parts,'train'); val=block_data(groups,q,parts,'validation'); del groups,q
    if (len(train['keys']),len(val['keys']),len(train['y']),len(val['y']))!=(303,60,10804,1982): raise ValueError('development coverage differs from STEP17E')
    model,choices,index=choose(train,val)
    dev={'train':evaluate(model,train),'validation':evaluate(model,val)}
    preferred=dev['validation']['learned']['retained_trip']['rmse_wh']<dev['validation']['distance_grade']['retained_trip']['rmse_wh']
    with tempfile.TemporaryDirectory(prefix='.step18_',dir=parent) as tmp:
        out=Path(tmp)/'out';out.mkdir(); artifact=out/'learned_model.json'
        artifact.write_text(json.dumps(model.artifact(),indent=2,allow_nan=False)+'\n'); sha=digest(artifact)
        lock={'model_sha256':sha,'selected_index':index,'selection_rule':'min validation trip RMSE, then block RMSE, lower degree, higher alpha','validation_beats_distance_grade':preferred,'candidates':choices,'source_manifests':{k:digest(parent/k/'manifest.json') for k in ('step17c','step17d','step17e','step17f')}}
        (out/'selection_lock.json').write_text(json.dumps(lock,indent=2,allow_nan=False)+'\n')
        print('=== MODEL LOCKED BEFORE HELD-OUT EVALUATION ===',sha,'degree',model.degree,'alpha',model.alpha,'validation better than distance-grade:',preferred,flush=True)
        model=load_model(artifact,sha)
        groups,q=load_partition(parent,parts,('test','external_vehicle'))
        held={p:evaluate(model,block_data(groups,q,parts,p)) for p in ('test','external_vehicle')}
        report={'status':'offline_evaluation_complete_runtime_candidate','model_sha256':sha,'validation_beats_distance_grade':preferred,'scores':{**dev,**held},'versions':{'python':platform.python_version(),'numpy':np.__version__},'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),ROOT/'src/fleets/energy/learned.py',ROOT/'src/fleets/energy/information.py')},'limitations':['Measured blocks use realized speed/elevation summaries; dispatch uses planned distance/time/grade, a domain shift.','Three BEVs, same model, unknown actual passenger load; incremental load effect is physics-only.','The trajectory plant sees actual speed endpoints and is not an equal-information baseline.','No empirical plant residual injection. No held-out-driven refit.']}
        (out/'evaluation_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        (out/'manifest.json').write_text(json.dumps({p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(out.iterdir())},indent=2)+'\n')
        os.rename(out,final)
    for part,r in report['scores'].items():
        print(part,'retained',r['retained_trips'],'of',r['partition_trips'],'support',round(r['support_fraction'],4))
        for m in ('learned','distance_grade','trajectory_plant_privileged'):
            print(' ',m,'block MAE',round(r[m]['block']['mae_wh'],4),'trip MAE',round(r[m]['retained_trip']['mae_wh'],4),'trip RMSE',round(r[m]['retained_trip']['rmse_wh'],4),'trip bias',round(r[m]['retained_trip']['bias_wh'],4))
    print('Outputs:',final); print('STEP 18 PASS: model locked, independent evaluation and export complete; scientific acceptance pending')

if __name__=='__main__': main()
