"""Post hoc first-round reanalysis; no simulation calls.
Run from extracted package with Python, numpy, scipy, pandas."""
from pathlib import Path
import zipfile, json, numpy as np
root=Path(__file__).resolve().parent
devz=zipfile.ZipFile(root/'Fleets_STUDY2_25A_development_evidence.zip')
z=zipfile.ZipFile(root/'confirmatory_T0_subset.zip')
from scipy.optimize import linear_sum_assignment
from scipy.stats import t as student_t
import math, pandas as pd
def load(z,city,dev):
    result=[]
    for name in sorted(z.namelist()):
        if city not in name or not name.endswith('_time_only.json' if dev else '_T0.json'): continue
        if dev and not Path(name).name.startswith('dev_'): continue
        if not dev and not name.startswith('confirmatory/runs/'): continue
        obj=json.loads(z.read(name)); sh=obj['result']['shadow']; sample=sh['first_nonempty_round']
        a=np.array([c for p in sample['pairs'] for c in p['candidates']])
        keys=np.array([(p['i'],p['j']) for p in sample['pairs'] for c in p['candidates']])
        result.append((obj['job']['seed'],a,keys,sample['shape'],sample['maximum'],sh['rounds']))
    return result
def cost(a,keys,shape,k,score):
    nr,nc=shape
    matrix=np.full((nr,nc+nr-k),np.inf);matrix[:,nc:]=0
    idx=np.full((nr,nc),-1,dtype=int)
    for j,(i,l) in enumerate(keys):
        if score[j]<matrix[i,l]:
            matrix[i,l]=score[j];idx[i,l]=j
    ii,jj=linear_sum_assignment(matrix)
    chosen=idx[ii[jj<nc],jj[jj<nc]]
    assert len(chosen)==k and min(chosen)>=0
    return math.fsum(a[c,2]/600+a[c,3]/100 for c in chosen)
def ci(d):
    d=np.asarray(d); h=student_t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return (d.mean(),d.mean()-h,d.mean()+h)
all_rows=[]; coefs=[]; verify=[]
for city in ['chicago','ann_arbor']:
    D=load(devz,city,True); C=load(z,city,False)
    assert len(D)==30 and len(C)==360
    for p,j in [('physics',4),('learned',5),('sigma100',6),('sigma300',7)]:
        moments=np.zeros((3,3))
        for _,a,*_ in D:
            A=a[:,[2,j,3]].copy(); A-=A.mean(axis=0); moments+=A.T@A/len(A)
        bT,bE=np.linalg.solve(moments[:2,:2],moments[:2,2])
        marg=np.clip(moments[1,2]/moments[1,1],0,1)
        rs=[r['predictors'][p] for *_,rounds in D for r in rounds if r['n']]
        frozen=np.clip(math.fsum(r['cov'] for r in rs)/math.fsum(r['var'] for r in rs),0,1)
        bias=(moments[0,1]-moments[0,2])/moments[0,0]
        coefs.append(dict(city=city,predictor=p,frozen_lambda=frozen,first_marginal=marg,bT=bT,bE=bE,bias_slope=bias))
        for seed,a,keys,shape,k,rounds in C:
            tm,x,y=a[:,2],a[:,j],a[:,3]; base=tm/600
            opt=cost(a,keys,shape,k,base+y/100)
            scores={'T0':base,'E':base+x/100,'R_frozen':base+frozen*x/100,'R_first':base+marg*x/100,'partial':base+np.clip(bE,0,1)*x/100,'conditional':base+(bT*tm+bE*x)/100}
            out={n:max(0,cost(a,keys,shape,k,s)-opt) for n,s in scores.items()}
            rr=next(r for r in rounds if r['n'])
            verify.extend([abs(out['T0']-rr['t0']['regret']),abs(out['E']-rr['predictors'][p]['E']['regret']),abs(out['R_frozen']-rr['predictors'][p]['R']['regret'])])
            all_rows.append(dict(city=city,predictor=p,seed=seed,**out))
    print(city,'complete')
df=pd.DataFrame(all_rows); cf=pd.DataFrame(coefs)
print('max archived regret discrepancy',max(verify),'checks',len(verify))
print(df[df.predictor=='sigma300'].groupby('city').mean(numeric_only=True))
for city,g in df[df.predictor=='sigma300'].groupby('city'):
    print(city, 'vs T0',ci(g.conditional-g.T0),'vs frozen',ci(g.conditional-g.R_frozen))
assert max(verify)<1e-8
df.to_csv(root/'recomputed_seed_regrets.csv',index=False)
cf.to_csv(root/'recomputed_coefficients.csv',index=False)
