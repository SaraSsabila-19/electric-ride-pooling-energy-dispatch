"""Prospectively specified Study 2 analysis; no simulator execution."""
import math
from scipy.stats import t
import study2_stage25b as b
A=b.analysis

def primary(cells):
    results={}
    for city in b.a.CITIES:
        for ident,ref,target,ni in b.CONTRASTS:
            v=A.effects(cells,city,ref,target);s=A.summary(v);n=s['n'];mu=s['mean'];sd=s['sd'];valid=not s['missing'] and n>=2 and sd is not None and sd>0
            p=None;lower=None;sim=None
            if valid:
                se=sd/math.sqrt(n)
                if ni:p=float(t.sf((mu+1)/se,n-1));lower=mu-float(t.ppf(1-b.ALPHA,n-1))*se
                else:p=float(2*t.sf(abs(mu/se),n-1));sim=A.summary(v,b.ALPHA)['ci']
            elif not s['missing'] and n>=2 and sd==0:
                if ni:lower=mu
                else:sim=[mu,mu]
            c=comparison(cells,city,ref,target)
            s['descriptive_two_sided_zero_p']=s.pop('p')
            results[city+':'+ident]=dict(reference=ref,target=target,noninferiority=ni,energy=s,raw_p=p,valid_test=bool(valid),bonferroni_ci=sim,bonferroni_ni_lower=lower,ordinary_ni_lower=(mu-float(t.ppf(.95,n-1))*sd/math.sqrt(n) if ni and not s['missing'] and n>=2 and sd is not None else None),service=c['service'])
    for x,p in zip(results.values(),A.holm([x['raw_p'] for x in results.values()]),strict=True):
        x['holm_p']=p;x['reject_null']=bool(x['valid_test'] and p<=.05);x['favorable_energy']=bool(x['reject_null'] and (x['noninferiority'] or x['energy']['mean']>0));x['favorable_energy_service']=bool(x['favorable_energy'] and x['service']['all_pass'] is True);x['criterion_label']='noninferiority_only' if x['noninferiority'] else 'positive_saving'
    return results

def comparison(cells,city,ref,target):
    c=A.direct(cells,city,ref,target);svc=c['service'];comp=svc['completion'];lo=comp['ci'][0] if not comp['missing'] and comp['ci'] is not None else None
    svc['completion_NI_sensitivity']=dict(lower_one_sided_95=lo,margin_pp=-1.,passed=None if lo is None else bool(lo>-1))
    flags=[svc['completion_NI_sensitivity']['passed'],svc['wait']['pass'],svc['ride']['pass']];svc['NI_combined_sensitivity_pass']=False if False in flags else None if None in flags else True
    B,T=A.records(cells,city,ref),A.records(cells,city,target)
    def nonaux(s):return s['battery_net_depletion_wh']-s['auxiliary_wh']
    def per(s):return nonaux(s)/s['completed'] if s['completed'] else None
    def ratio(x,y):return 100*(1-y/x) if A.finite(x) and x>0 and A.finite(y) else None
    c['nonaux_per_completion_saving']=A.summary([ratio(per(x),per(y)) for x,y in zip(B,T,strict=True)])
    c['nonaux_fleet_saving']=A.summary([ratio(nonaux(x),nonaux(y)) for x,y in zip(B,T,strict=True)])
    return c

def analyze(cells,seeds):
    b.require(set(cells)==set(b.a.CITIES),'city inventory')
    for city in b.a.CITIES:
        b.require(set(cells[city])==set(b.ARMS),'arm inventory')
        for arm in b.ARMS:b.require([x['summary']['seed'] for x in cells[city][arm]]==list(seeds),'seed order/inventory')
    return dict(primary=primary(cells),exploratory={city:{f'{ref}:{target}':comparison(cells,city,ref,target) for ref,target in [( 'T0',a) for a in b.ARMS[1:]]+[(f'E-{p}',f'R-{p}') for p in b.PREDICTORS]} for city in b.a.CITIES},arm_summaries={city:{arm:{**{k:A.summary([x['summary'].get(k) for x in cells[city][arm]]) for k in A.METRICS},**{f'{k}_{q}':A.summary([x['summary'][k][q] for x in cells[city][arm]]) for k in ('wait_s_picked','ride_s_completed') for q in ('mean','p95')}} for arm in b.ARMS} for city in b.a.CITIES})


def seed_diagnostics(row):
    """Per-seed descriptive shadow statistics, retaining the raw checkpoint as evidence."""
    return b.diagnostics([row])
