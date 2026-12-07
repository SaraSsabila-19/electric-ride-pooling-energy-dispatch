#!/usr/bin/env python3
"""Development-only bounded calibration of the existing segment-work plant."""
import csv, gzip, json, math, os, tempfile, platform
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import least_squares
from fleets.config import VehicleParams
from fleets.vehicle import Vehicle
from fleets.energy.plant import EnergyPlant
from step17d_eved_partitions import digest, verify_inputs

ROOT = Path(__file__).resolve().parents[1]
BASE = VehicleParams(1600,75,4,.01,1.225,.29,2.2,.9,.7,30000,500,1.5,2,24000,.2,1.05)
NAMES = ('c_rr','eta_drive','eta_regen','aux_power_w')
LOW = np.array([.004,.65,0.,0.]); HIGH = np.array([.025,1.,.95,5000.])
X0 = np.array([getattr(BASE,k) for k in NAMES])
SCALE = np.array([.01,.2,.5,1000.])
PARTS = ('train','validation')

def read_manifest(directory):
    m=json.loads((directory/'manifest.json').read_text())
    for name, item in m.items():
        if Path(name).name != name: raise ValueError('Invalid manifest path')
        p=directory/name
        if p.stat().st_size != item['bytes'] or digest(p)!=item['sha256']:
            raise ValueError(f'Integrity failure: {p}')
    return m

def partitions(parent):
    c=parent/'step17c'; d=parent/'step17d'
    verify_inputs(c); read_manifest(d)
    report=json.loads((d/'partition_report.json').read_text())
    if report['input_manifest_sha256']!=digest(c/'manifest.json'):
        raise ValueError('Partition input manifest mismatch')
    result={}
    with (d/'trip_partitions.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            k=(int(row['vehicle_id']),int(row['trip_id']))
            if k in result: raise ValueError('Duplicate partition trip')
            result[k]=row['partition']
    if Counter(result.values())!=Counter(train=303,validation=60,test=61,external_vehicle=10,quality_excluded=70):
        raise ValueError('Unexpected partition totals')
    if any(k[0]==541 and p in PARTS for k,p in result.items()): raise ValueError('External vehicle leakage')
    return result

def floatval(x):
    try: return float(x)
    except (ValueError,TypeError): return math.nan

def interval(r,z0,z1):
    """Return plant inputs and measured Wh, or a target-independent rejection reason."""
    dt,d,v0,v1,y=(floatval(r[k]) for k in ('dt_s','distance_m','speed0_kmh','speed1_kmh','signed_IV_Wh'))
    v0/=3.6; v1/=3.6; y=-y
    if not all(map(math.isfinite,(dt,d,v0,v1,y))) or not 0<dt<=10 or min(d,v0,v1)<0:
        return None,'invalid_or_gap'
    if not math.isclose(d,(v0+v1)*dt/2,rel_tol=1e-8,abs_tol=1e-8): raise ValueError('Distance/time mismatch')
    if max(v0,v1)>55 or abs(v1-v0)/dt>8: return None,'motion_outlier'
    if d==0:
        g=0. # stationary auxiliary; elevation jitter does not represent travel
    else:
        if not all(map(math.isfinite,(z0,z1))): return None,'missing_elevation'
        s=(z1-z0)/d # road-arc distance, sin(theta)
        if abs(s)> .25/math.hypot(1,.25): return None,'grade_outlier'
        g=s/math.sqrt(1-s*s)
    return (dt,d,v0,v1,g,y),'accepted'

def load(parent,parts):
    c=parent/'step17c'; elevation={}
    with gzip.open(c/'bev_samples.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            k=(int(float(r['VehId'])),int(float(r['Trip'])))
            if parts[k] not in PARTS: continue
            key=(*k,float(r['Timestamp(ms)']))
            if key in elevation: raise ValueError('Duplicate development timestamp')
            elevation[key]=floatval(r['Elevation Smoothed[m]'])
    groups=defaultdict(list); quality=defaultdict(Counter); grad=[]
    with gzip.open(c/'intervals.csv.gz','rt',newline='') as f:
        for r in csv.DictReader(f):
            k=(int(r['vehicle_id']),int(r['trip_id']))
            if parts[k] not in PARTS: continue
            t0,t1=float(r['t0_ms']),float(r['t1_ms']); dt=float(r['dt_s'])
            q=quality[k]; q['source_interval_s']+=dt; q['source_intervals']+=1
            a,reason=interval(r,elevation[(*k,t0)],elevation[(*k,t1)])
            q[reason]+=1
            if a is None: continue
            q['accepted_s']+=dt; q['accepted_m']+=a[1]
            groups[k].append((t0,t1,*a))
            raw=floatval(r['gradient0_raw'])
            if parts[k]=='train' and a[1]>=5 and abs(a[4])>=.005 and math.isfinite(raw):
                grad.append((a[4],raw))
    return groups,quality,grad

def prepare(groups,keys):
    rows=[]; block_ids=[]; trip_ids=[]; block=-1
    for tid,k in enumerate(keys):
        last=None; elapsed=0
        for a in sorted(groups[k]):
            t0,t1,*values=a
            if last!=t0 or elapsed>=30 or last is None:
                block+=1; elapsed=0
            rows.append(values); block_ids.append(block); trip_ids.append(tid)
            elapsed+=values[0]; last=t1
    if not rows: raise ValueError('Empty development partition')
    return np.asarray(rows),np.array(block_ids),np.array(trip_ids)

def predict(a,x):
    dt,d,v0,v1,g,y=a.T; crr,eta,regen,aux=x
    p=BASE; m=p.mass_empty_kg; h=np.hypot(1,g)
    work=m*9.80665*d*(crr+g)/h+.5*p.rho_air*p.c_d*p.frontal_area_m2*.5*(v0*v0+v1*v1)*d+.5*m*p.rotational_mass_factor*(v1*v1-v0*v0)
    return np.maximum(work,0)/(3600*eta)-np.minimum(np.maximum(-work,0)*regen,p.regen_power_max_w*dt)/3600+aux*dt/3600

def fit(a,b):
    durations=np.bincount(b,weights=a[:,0]); observed=np.bincount(b,weights=a[:,-1])
    # Robust block-average power residual, weighted by sqrt(duration).
    def residual(x): return (np.bincount(b,weights=predict(a,x))-observed)*3600/np.sqrt(durations*30)
    sol=least_squares(residual,X0,bounds=(LOW,HIGH),x_scale=SCALE,loss='soft_l1',f_scale=1000,max_nfev=200)
    if not sol.success or not np.all(np.isfinite(sol.x)): raise RuntimeError(f'Calibration failed: {sol.message}')
    return sol

def metrics(y,p):
    e=p-y
    return {'n':len(y),'mae_wh':float(np.mean(abs(e))), 'rmse_wh':float(np.sqrt(np.mean(e*e))), 'bias_wh':float(np.mean(e)), 'measured_wh':float(np.sum(y)), 'predicted_wh':float(np.sum(p))}

def assess(a,b,t,x):
    y=a[:,-1]; p=predict(a,x)
    agg=lambda v,j:np.bincount(j,weights=v)
    return {'interval':metrics(y,p),'block':metrics(agg(y,b),agg(p,b)), 'retained_trip':metrics(agg(y,t),agg(p,t)), 'duration_s':float(a[:,0].sum()),'distance_km':float(a[:,1].sum()/1000)}

def parity(a,x):
    params=replace(BASE,**dict(zip(NAMES,map(float,x))))
    v=Vehicle('audit',0,0,12000,params); plant=EnergyPlant()
    ix=np.linspace(0,len(a)-1,min(100,len(a)),dtype=int)
    expected=predict(a[ix],x)
    for row,e in zip(a[ix],expected):
        dt,d,v0,v1,g,_=map(float,row)
        got=plant.calculate_segment(v,distance_m=d,duration_s=dt,speed_start_mps=v0,speed_end_mps=v1,grade=g).modelled_net_battery_energy_wh if d>0 else params.aux_power_w*dt/3600
        if not math.isclose(got,float(e),rel_tol=1e-10,abs_tol=1e-9): raise ValueError('Vectorized calibration does not match EnergyPlant')
    return params

def main():
    parent=ROOT/'data/eved/processed'; final=parent/'step17e'
    if final.exists(): raise SystemExit(f'Output exists, refusing overwrite: {final}')
    parts=partitions(parent); groups,q,grad=load(parent,parts)
    # Fixed minimum coverage for measurement-quality safety; no model-dependent exclusions.
    selected={p:sorted(k for k in groups if parts[k]==p and q[k]['accepted_s']/q[k]['source_interval_s']>=.8 and q[k]['accepted_m']>0) for p in PARTS}
    print('=== DEVELOPMENT COVERAGE ===')
    for p in PARTS:
        kk=[k for k in parts if parts[k]==p]; allq=sum((q[k] for k in kk),Counter())
        print(p, 'retained trips',len(selected[p]),'of',len(kk),'interval audit',dict(allq),flush=True)
    if len(selected['train'])<100 or len(selected['validation'])<20: raise ValueError('Insufficient high-coverage development trips; inspect quality before fitting')
    tr=prepare(groups,selected['train']); va=prepare(groups,selected['validation'])
    sol=fit(*tr[:2]); params=parity(tr[0],sol.x); parity(va[0],sol.x)
    scores={p:{'baseline':assess(*a,X0),'calibrated':assess(*a,sol.x)} for p,a in [('train',tr),('validation',va)]}
    # Geometry-only raw-gradient diagnostic; not used to fit or convert gradient.
    diagnostic={'n':len(grad)}
    if grad:
        g=np.asarray(grad); diagnostic.update({f'mae_grade_scale_{s}':float(np.mean(abs(g[:,0]-s*g[:,1]))) for s in (1,.01,.001)})
    bound_hits=[k for k,x,l,h in zip(NAMES,sol.x,LOW,HIGH) if min(x-l,h-x)<.001*(h-l)]
    report={'status':'development_calibration_only','fixed_nominal_parameters':asdict(BASE),'fitted_parameters':dict(zip(NAMES,map(float,sol.x))), 'bounds':{k:[float(l),float(h)] for k,l,h in zip(NAMES,LOW,HIGH)},'bound_hits':bound_hits,'optimizer':{'message':sol.message,'cost':float(sol.cost),'nfev':sol.nfev},'scores':scores,'raw_gradient_diagnostic_training_only':diagnostic,'retained_trips':{p:len(selected[p]) for p in PARTS},'held_out_outcomes_used':False,'grade_method':'smoothed elevation rise / integrated speed road-arc distance, converted to rise/run; raw gradient not used','quality_rule':'10s intervals; finite, speed <=55m/s, |a|<=8m/s2, |grade|<=0.25, >=80% of source interval duration and positive distance per trip; stationary auxiliary only','objective':'soft-L1 robust 30s nominal contiguous block-average power residual with sqrt-duration weighting; no validation tuning','source_manifests':{k:digest(parent/k/'manifest.json') for k in ('step17c','step17d')},'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__},'source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),ROOT/'src/fleets/energy/plant.py',ROOT/'src/fleets/config.py',ROOT/'src/fleets/vehicle.py')}}
    with tempfile.TemporaryDirectory(prefix='.step17e_',dir=parent) as tmp:
        out=Path(tmp)/'output'; out.mkdir()
        for name,obj in [('calibration_report.json',report),('vehicle_params_candidate.json',asdict(params))]: (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
        with (out/'development_trip_quality.csv').open('w',newline='') as f:
            keys=sorted(set().union(*(c.keys() for c in q.values()))); w=csv.writer(f); w.writerow(['vehicle_id','trip_id','partition','retained',*keys]);
            for k in sorted(q): w.writerow([*k,parts[k],int(k in selected[parts[k]]),*(q[k][x] for x in keys)])
        (out/'manifest.json').write_text(json.dumps({p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir())},indent=2)+'\n')
        os.rename(out,final)
    print('=== CANDIDATE CALIBRATION ==='); print(json.dumps(report,indent=2,allow_nan=False)); print('Outputs:',final)
    print('STEP 17E PASS: candidate fitted; validation reported; test and external outcomes untouched')

if __name__=='__main__': main()
