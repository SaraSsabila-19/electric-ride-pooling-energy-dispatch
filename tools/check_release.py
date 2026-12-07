#!/usr/bin/env python3
"""Read-only checks of compact release. No simulator execution or file writes."""
from pathlib import Path
import hashlib, json, math
import numpy as np
import pandas as pd
from scipy.stats import t
R=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-10)
def table(p):return pd.read_csv(R/p)
def read(p):return json.loads((R/p).read_text())
def holm(p):
    out=np.empty(len(p));v=0
    for rank,i in enumerate(np.argsort(p)):
        v=max(v,(len(p)-rank)*p[i]);out[i]=min(1,v)
    return out
for f in ['results/step21/freeze/protocol.json','results/study2/freeze_v1/protocol.json']:
    x=read(f)['source_sha256'];assert all(digest(R/k)==v for k,v in x.items()); print(f'{len(x)} frozen source hashes verified: {f}')
A='results/step23/analysis/'
a=table(A+'run_metrics.csv'); b=table('results/step24/amendment_A1_v1/run_metrics.csv'); c=table('results/step24/amendments_A2_A5_v1/run_metrics.csv'); key=['cell','arm','seed'];
assert len(a)==8640 and len(b)==360 and len(c)==12552
old=pd.concat([a,b]).set_index(key); ext=c.set_index(key); assert old.index.is_unique and ext.index.is_unique
both=old.index.intersection(ext.index);assert len(both)==7560
pd.testing.assert_frame_equal(old.loc[both].sort_index(),ext.loc[both,old.columns].sort_index(),check_dtype=False,check_exact=True)
assert len(old.index.union(ext.index))==13992
p=a.pivot(index='seed',columns=['cell','arm'],values='battery_wh_per_completed');assert list(p.index)==list(range(310001,310361))
def effect(cell,ref='time_ride',target='energy_oracle'):return 100*(1-p[cell,target]/p[cell,ref])
ce,ae,cf,af=[effect(x) for x in ['chicago_on','ann_arbor_on','chicago_off','ann_arbor_off']]
v={'flat_oracle_vs_standard':effect('chicago_flat_off'),'flat_oracle_vs_equivalent':effect('chicago_flat_off','time_ride_equivalent'),'flat_oracle_vs_placebo':effect('chicago_flat_off','placebo'),'network_contrast_on':ae-ce,'regen_interaction_mean_networks':(ce-cf+ae-af)/2,'learned_vs_standard_mean_networks':(effect('chicago_on',target='energy_learned')+effect('ann_arbor_on',target='energy_learned'))/2}
s=table(A+'primary_seed_effects.csv').set_index('seed');r=table(A+'primary_results.csv').set_index('contrast');raw=[]
for k,x in v.items():
    eq(x,s[k]);m=x.mean();se=x.std(ddof=1)/math.sqrt(len(x));q=2*t.sf(abs(m/se),len(x)-1);raw.append(q);eq(m,r.loc[k,'mean']);eq(q,r.loc[k,'p']);h=t.ppf(1-.05/(2*6),359)*se;eq([m-h,m+h],r.loc[k,['simultaneous_low','simultaneous_high']].astype(float))
eq(holm(raw),r.loc[list(v),'holm_p']);print('Study 1: 13,992 unique runs; 6 primary effects and Holm/Bonferroni results verified.')
B='results/study2/analysis_v1/'
a=table(B+'run_metrics.csv'); assert len(a)==7200 and not a.duplicated(key).any();p=a.pivot(index='seed',columns=['cell','arm'],values='battery_wh_per_completed');assert list(p.index)==list(range(330001,330361))
r=read(B+'analysis_report.json')['primary']; s=table(B+'primary_seed_effects.csv').set_index(['city','seed']);raw=[];ks=[]
for city in ['chicago','ann_arbor']:
 for ident,ref,target in [('P1','T0','E-oracle'),('P2','T0','E-learned'),('P3','T0','R-sigma300'),('P4','E-sigma300','R-sigma300')]:
    k=f'{city}:{ident}';ks.append(k);x=100*(1-p[city,target]/p[city,ref]);eq(x,s.loc[city,ident]);m=x.mean();se=x.std(ddof=1)/math.sqrt(len(x));q=t.sf((m+1)/se,359) if ident=='P3' else 2*t.sf(abs(m/se),359);raw.append(q);eq(m,r[k]['energy']['mean']);eq(q,r[k]['raw_p']);
    if ident=='P3':eq(m-t.ppf(1-.05/8,359)*se,r[k]['bonferroni_ni_lower'])
    else:
        h=t.ppf(1-.05/16,359)*se;eq([m-h,m+h],r[k]['bonferroni_ci'])
    y=a[(a.cell==city)&(a.arm==target)].set_index('seed').sort_index();z=a[(a.cell==city)&(a.arm==ref)].set_index('seed').sort_index();gate=[]
    for metric,mult,lab in [('completion_rate',100,'completion'),('wait_s_picked_mean',1,'wait'),('ride_s_completed_mean',1,'ride')]:
        d=mult*(y[metric]-z[metric]);mu=d.mean();h=t.ppf(.95,359)*d.std(ddof=1)/math.sqrt(360);eq([mu-h,mu+h],r[k]['service'][lab]['ci']);gate.append(mu+h<(1 if lab=='completion' else 60) and (lab!='completion' or mu-h>-1))
    assert all(gate)==r[k]['service']['all_pass']
eq(holm(raw),[r[k]['holm_p'] for k in ks]);print('Study 2: 7,200 runs; 8 primary effects, Holm/Bonferroni results and mean service gates verified.')
s=table('analysis/first_round/seed_regrets.csv');r=table('analysis/first_round/paired_contrasts.csv');assert len(s)==2880 and not s.duplicated(['city','predictor','seed']).any()
for q in r.itertuples(index=False):
    d=s[(s.city==q.city)&(s.predictor==q.predictor)];x=d[q.alternative]-d[q.reference];m=x.mean();h=t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x));eq([m,m-h,m+h],[q.mean_difference,q.lower95,q.upper95])
print(f'First-round post hoc: {len(r)} paired intervals reproduced from saved seed regret table (not a candidate-level rerun).')
print('Compact evidence audit PASS; no simulations executed.')
