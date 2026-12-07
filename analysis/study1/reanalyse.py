#!/usr/bin/env python3
'''Read-only post-review reanalysis from exported run tables. Usage: python reanalyse.py evidence.zip output_dir. Requires pandas, numpy, scipy, matplotlib. No simulation or frozen file writes.'''
import sys, json, hashlib, zipfile, io
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
Z=Path(sys.argv[1]); O=Path(sys.argv[2]); O.mkdir(parents=True,exist_ok=True)
KEY=['cell','arm','seed']
with zipfile.ZipFile(Z) as z:
    inv=json.loads(z.read('EVIDENCE_SHA256.json')); assert len(inv)==5483
    assert set(z.namelist())==set(inv)|{'EVIDENCE_SHA256.json'}
    for k,v in inv.items(): assert hashlib.sha256(z.read(k)).hexdigest()==v,k
    def read(p): return pd.read_csv(io.BytesIO(z.read(p)))
    m=read('results/step23/analysis/run_metrics.csv'); a=read('results/step24/amendment_A1_v1/run_metrics.csv'); e=read('results/step24/amendments_A2_A5_v1/run_metrics.csv')
assert len(m)==8640 and len(a)==360 and len(e)==12552
old=pd.concat([m,a],ignore_index=True); assert not old.duplicated(KEY).any() and not e.duplicated(KEY).any()
oldi=old.set_index(KEY); ei=e.set_index(KEY); both=oldi.index.intersection(ei.index); assert len(both)==7560
pd.testing.assert_frame_equal(oldi.loc[both].sort_index(),ei.loc[both,oldi.columns].sort_index(),check_dtype=False,check_exact=True)
D=pd.concat([oldi,ei.loc[~ei.index.isin(oldi.index)]],sort=False).reset_index(); assert len(D)==13992
# Preserve diagnostics in extension file; overlap rows contain no new diagnostic data.
for k in ['authorized_requests','reserve_screen_rejections','reserve_screen_calls']:
    D[k]=D.set_index(KEY).index.map(ei[k])
D['nonaux_wh']=D.battery_net_depletion_wh-D.auxiliary_wh
D['nonaux_wh_per_completed']=D.nonaux_wh/D.completed.replace(0,np.nan)
D['aux_share_pct']=100*D.auxiliary_wh/D.battery_net_depletion_wh
D['final_soc_pct']=100*D.final_battery_wh/(D.initial_battery_wh/np.where(D.cell.str.endswith('low_soc'),.32,.8))
D['traction_wh_per_km']=D.traction_wh/D.vehicle_km.replace(0,np.nan)
D['screen_rejection_pct']=100*D.reserve_screen_rejections/D.reserve_screen_calls.replace(0,np.nan)
G={(c,a):g.set_index('seed').sort_index() for (c,a),g in D.groupby(['cell','arm'])}
def ci(x,alpha=.05):
    x=np.asarray(x,float); n=len(x); good=np.isfinite(x); k=int(good.sum());
    if k!=n or n<2:return (float(np.mean(x[good])) if k else np.nan,np.nan,np.nan,k)
    v=float(x.mean()); h=float(stats.t.ppf(1-alpha/2,n-1)*x.std(ddof=1)/np.sqrt(n)); return v,v-h,v+h,n
def add(out,p,x,alpha=.05):
    v,l,h,n=ci(x,alpha); out.update({p:v,p+'_lo':l,p+'_hi':h,p+'_n':n})
def pair(c,b,a,family=None):
    B,A=G[c,b],G[c,a]; assert B.index.equals(A.index); o=dict(cell=c,baseline=b,arm=a,n=len(B),analysis='post_review_exploratory')
    save=lambda k:100*(1-A[k]/B[k].where(B[k]>0))
    add(o,'saving_pct',save('battery_wh_per_completed')); add(o,'total_saving_pct',save('battery_net_depletion_wh')); add(o,'nonaux_saving_pct',save('nonaux_wh_per_completed')); add(o,'nonaux_total_saving_pct',save('nonaux_wh'))
    if family:add(o,'simultaneous_saving_pct',save('battery_wh_per_completed'),.05/family)
    add(o,'completion_pp',100*(A.completion_rate-B.completion_rate),.10)
    for k,field in [('wait_s','wait_s_picked_mean'),('ride_s','ride_s_completed_mean')]:add(o,k,A[field]-B[field],.10)
    for k,field in [('wait_p95_s','wait_s_picked_p95'),('ride_p95_s','ride_s_completed_p95')]:add(o,k,A[field]-B[field])
    for k in ['vehicle_km','empty_vehicle_km','passenger_km','traction_wh_per_km','pooling_rate_completed']:
        add(o,k+'_difference',A[k]-B[k]);add(o,k+'_relative_saving',save(k))
    for label,g in [('baseline',B),('arm',A)]:
        for k in ['completion_rate','battery_wh_per_completed','battery_net_depletion_wh','nonaux_wh_per_completed','aux_share_pct','wait_s_picked_mean','ride_s_completed_mean','ride_s_completed_p95','pooling_rate_completed','vehicle_km','empty_vehicle_km','passenger_km','traction_wh_per_km']:
            o[label+'_'+k]=g[k].mean()
    ok=lambda v:bool(np.isfinite(v))
    o['completion_equivalence']=bool(ok(o['completion_pp_lo']) and o['completion_pp_lo']>-1 and o['completion_pp_hi']<1)
    o['completion_noninferiority']=bool(ok(o['completion_pp_lo']) and o['completion_pp_lo']>-1)
    o['wait_noninferiority']=bool(ok(o['wait_s_hi']) and o['wait_s_hi']<60);o['ride_noninferiority']=bool(ok(o['ride_s_hi']) and o['ride_s_hi']<60)
    o['frozen_style_gate']=all(o[k] for k in ['completion_equivalence','wait_noninferiority','ride_noninferiority']);o['sensitivity_gate']=all(o[k] for k in ['completion_noninferiority','wait_noninferiority','ride_noninferiority']);return o
cities=['chicago_on','ann_arbor_on']; arms=['energy_oracle','energy_physics','energy_learned','error_100','error_300','error_1000'];
strong=pd.DataFrame([pair(c,'time_only',a,12) for c in cities for a in arms]);strong.to_csv(O/'time_only_comparisons.csv',index=False)
# Frozen-style gates are reproduced as definitions, not amended confirmatory outcomes.
standard=pd.DataFrame([pair(c,'time_ride',a) for c,a in G if a!='time_ride']);standard.to_csv(O/'standard_comparisons_and_decomposition.csv',index=False)
other=pd.DataFrame([pair(c,b,a) for c,b,a in [('chicago_flat_off','time_only','energy_oracle'),('chicago_flat_off','time_only','oracle_only'),('chicago_flat_off','time_ride_equivalent','time_ride_implied'),('chicago_flat_off','time_ride_implied','energy_oracle')]]);other.to_csv(O/'flat_comparator_diagnostics.csv',index=False)
# Historical policy comparisons against time-only; fixed-window exploratory results.
pd.DataFrame([pair(c,'time_only',a) for c in sorted({c for c,a in G if c.startswith('window')}) for a in ['energy_oracle','energy_learned']]).to_csv(O/'historical_time_only.csv',index=False)
# Compare low-SOC and original matched high-SOC relative savings for first 30 seeds.
inter=[]
for c in ['chicago','ann_arbor']:
    for a in ['energy_oracle','energy_learned']:
        low=G[c+'_low_soc',a]; ls=100*(1-low.battery_wh_per_completed/G[c+'_low_soc','time_ride'].battery_wh_per_completed); high=G[c+'_on',a].loc[low.index]; hs=100*(1-high.battery_wh_per_completed/G[c+'_on','time_ride'].loc[low.index].battery_wh_per_completed); o=dict(city=c,arm=a,analysis='post_review_exploratory_low_minus_high');add(o,'saving_difference_pp',ls-hs);inter.append(o)
pd.DataFrame(inter).to_csv(O/'low_soc_interaction.csv',index=False)
cols=['battery_wh_per_completed','battery_net_depletion_wh','nonaux_wh_per_completed','aux_share_pct','completion_rate','wait_s_picked_mean','wait_s_picked_p95','ride_s_completed_mean','ride_s_completed_p95','pooling_rate_completed','vehicle_km','empty_vehicle_km','passenger_km','traction_wh_per_km','final_soc_pct','screen_rejection_pct','authorized_requests']
agg=D.groupby(['cell','arm'])[cols].mean();agg['n']=D.groupby(['cell','arm']).size();agg['charge_sessions_total']=D.groupby(['cell','arm']).charge_sessions.sum();agg['reserve_breach_steps_total']=D.groupby(['cell','arm']).reserve_breach_steps.sum();agg['pooled_completed_total']=D.groupby(['cell','arm']).pooled_completed.sum();agg['screen_calls_total']=D.groupby(['cell','arm']).reserve_screen_calls.sum(min_count=1);agg['screen_rejections_total']=D.groupby(['cell','arm']).reserve_screen_rejections.sum(min_count=1);agg['screen_rejection_pct_pooled_calls']=100*agg.screen_rejections_total/agg.screen_calls_total;agg.to_csv(O/'arm_diagnostics.csv')
# Three separate vector plots with exact data; mean points are policy tradeoffs, not an optimized frontier.
weights={'time_only':0,'w005':.05,'w010':.10,'time_ride_equivalent':.13625,'w020':.20,'time_ride_implied':.28701222967676576,'w050':.5,'w075':.75,'time_ride':1}
for c in ['chicago_flat_off']+cities:
    aa=agg.loc[c]; tt=aa.loc[[a for a in weights if a in aa.index]]; fig,ax=plt.subplots(figsize=(6.4,4.2)); ax.plot(tt.ride_s_completed_mean,tt.battery_wh_per_completed,'o-',label='Time-based grid',color='#555555');
    for a,r in tt.iterrows():ax.annotate(f'{weights[a]:.3g}',(r.ride_s_completed_mean,r.battery_wh_per_completed),xytext=(4,5),textcoords='offset points',fontsize=7)
    for a,mark,col in [('energy_oracle','s','#0072B2'),('energy_physics','^','#009E73'),('energy_learned','D','#D55E00'),('oracle_only','P','#CC79A7')]:
        if a in aa.index:r=aa.loc[a];ax.scatter(r.ride_s_completed_mean,r.battery_wh_per_completed,marker=mark,color=col,label=a.replace('_',' '),s=38)
    ax.set(xlabel='Mean of run-level mean ride time (s)',ylabel='Mean battery depletion per completion (Wh)',title=c.replace('_',' '));ax.legend(fontsize=7);fig.tight_layout();fig.savefig(O/(c+'_energy_service.svg'));plt.close(fig)
# Error plot uses new 12-comparison family for time-only; original error intervals remain frozen.
fig,axes=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
for c,ax in zip(cities,axes):
    for b,lab in [('time_ride','Standard'),('time_only','Time-only')]:
        ss=[pair(c,b,a,8 if b=='time_ride' else 12) for a in ['energy_oracle','error_100','error_300','error_1000']]; v=np.array([r['simultaneous_saving_pct'] for r in ss]);l=np.array([r['simultaneous_saving_pct_lo'] for r in ss]);h=np.array([r['simultaneous_saving_pct_hi'] for r in ss]);ax.errorbar([0,100,300,1000],v,yerr=[v-l,h-v],marker='o',capsize=3,label=lab)
    ax.axhline(0,color='black',linewidth=.7);ax.set(title=c.replace('_on','').replace('_',' ').title(),xlabel='Imposed error scale (Wh/km)');ax.legend(fontsize=8)
axes[0].set_ylabel('Energy saving per completion (%)');fig.tight_layout();fig.savefig(O/'error_comparator_sensitivity.svg');plt.close(fig)
print('Archive entries:',len(inv),'unique records:',len(D),'exact reused rows:',len(both));print(strong[['cell','arm','saving_pct','saving_pct_lo','saving_pct_hi','simultaneous_saving_pct_lo','simultaneous_saving_pct_hi','frozen_style_gate','sensitivity_gate']].to_string(index=False));print(agg.loc[[k for k in agg.index if 'low_soc' in k[0]],['completion_rate','final_soc_pct','screen_rejection_pct_pooled_calls','aux_share_pct','charge_sessions_total']].to_string());print(standard[standard.cell.str.contains('low_soc|stop_|steady_')][['cell','arm','completion_pp','completion_pp_lo','completion_pp_hi','wait_noninferiority','ride_noninferiority','completion_equivalence','sensitivity_gate']].to_string(index=False));print(other[['baseline','arm','saving_pct','saving_pct_lo','saving_pct_hi','nonaux_saving_pct']].to_string(index=False))
