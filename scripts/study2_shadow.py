"""Read-only candidate diagnostics and prespecified round-centered calibration."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from unittest.mock import patch
import math
import numpy as np
import fleets.runner as runner
from fleets.dispatch.insertion import evaluate_plan
from fleets.dispatch.algorithms import assign_hungarian
from fleets.energy.information import InformationPolicy, build_information_predictor
import step21_memo as memo
from study2_dispatch import propose_round

NAMES=('oracle','physics','learned','sigma100','sigma300')
TOL=1e-9

def policies(mp,mh):
    return (InformationPolicy('oracle'),InformationPolicy('physics'),
            InformationPolicy('learned',model_path=str(mp),model_sha256=mh),
            InformationPolicy('degraded_oracle',100.),InformationPolicy('degraded_oracle',300.))

def energy(v,ev,service,predict):
    # Exactly the addition order in frozen evaluate_plan, including dwell.
    total=0.
    for t in ev.stops:
        for seg in t.segments:total+=predict(v,seg,t.passengers_before)
        dwell=service.board_dwell_s if t.stop.kind=='pickup' else service.alight_dwell_s
        total+=v.params.aux_power_w*dwell/3600.
    return total

def centered(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    xc=x-x.mean();yc=y-y.mean()
    return float(np.mean(xc*yc)),float(np.mean(xc*xc))

def slope(rows):
    num=math.fsum(r['cov'] for r in rows);den=math.fsum(r['var'] for r in rows)
    raw=num/den if den>1e-12 else None
    return dict(cov=num,var=den,raw=raw,lambda_clipped=0. if raw is None else min(1.,max(0.,raw)),identified=raw is not None)

def pair_counts(x,y):
    # Same-request feasible alternatives, including different vehicles;
    # count strict oracle order only; predicted ties receive half credit.
    strict=agree=ties=oracle_ties=0
    for i in range(len(y)-1):
        d=y[i]-y[i+1:];q=x[i]-x[i+1:];mask=np.abs(d)>TOL
        strict+=int(mask.sum());oracle_ties+=int((~mask).sum())
        agree+=int((mask & (np.abs(q)>TOL) & (np.sign(q)==np.sign(d))).sum())
        ties+=int((mask & (np.abs(q)<=TOL)).sum())
    return strict,agree,ties,oracle_ties

class Observer:
    def __init__(self,cfg,net,mp,mh,active,weights=None):
        self.predictors=[memo.memoize_builtin(build_information_predictor(cfg,net,p)) for p in policies(mp,mh)]
        self.active=active;self.weights=weights or {};self.cfg=cfg;self.rounds=[];self.sample=None;self.begin()
    def begin(self):self.catalog={};self.base={}
    def pair(self,i,j,v,request,candidates,net,service,registry,picked,now):
        if i not in self.base:
            ev=evaluate_plan(v,v.planned_stops,network=net,service=service,requests=registry,onboard_pickup_s=picked,now_s=now,edge_predictor=self.predictors[0])
            if len(ev.stops)!=len(v.planned_stops):raise ValueError('shadow baseline unreachable')
            self.base[i]=[energy(v,ev,service,p) for p in self.predictors]
        rows=[]
        for c in candidates:
            e=[energy(v,c.evaluation,service,p)-b for p,b in zip(self.predictors,self.base[i],strict=True)]
            if self.active in NAMES and not math.isclose(e[NAMES.index(self.active)],c.delta.predicted_energy_wh,rel_tol=1e-11,abs_tol=1e-8):raise ValueError('shadow/active candidate energy mismatch')
            rows.append((c.pickup_index,c.dropoff_index,c.delta.route_time_s,*e))
        self.catalog[i,j]=rows
    def finish(self,shape,maximum,selected):
        n=sum(map(len,self.catalog.values()))
        if not n:
            if maximum!=0:raise ValueError('empty shadow catalog with matches')
            self.rounds.append(dict(n=0,maximum=0,feasible_pairs=0));return
        keys=list(self.catalog);A=np.array([r for k in keys for r in self.catalog[k]],dtype=float);y=A[:,3];by_request=defaultdict(list)
        for (i,j),rows in self.catalog.items():by_request[j].extend(rows)
        # Native pair-local tie order and maximum-cardinality solver.
        def solve(index,weight):
            costs=np.full(shape,np.inf);choices={}
            for key,rows in self.catalog.items():
                k=min(range(len(rows)),key=lambda q:rows[q][2]/self.cfg.dispatch.time_ref_s+weight*rows[q][3+index]/self.cfg.dispatch.energy_ref_wh)
                r=rows[k];costs[key]=r[2]/self.cfg.dispatch.time_ref_s+weight*r[3+index]/self.cfg.dispatch.energy_ref_wh;choices[key]=r
            pairs=assign_hungarian(costs)
            if len(pairs)!=maximum:raise ValueError('shadow cardinality mismatch')
            return {k:choices[k] for k in pairs}
        def true_cost(a):return math.fsum(r[2]/self.cfg.dispatch.time_ref_s+r[3]/self.cfg.dispatch.energy_ref_wh for r in a.values())
        def identity(a):return {(i,j,r[0],r[1]) for (i,j),r in a.items()}
        oracle=solve(0,1.);ref=true_cost(oracle);oid=identity(oracle);t0=solve(0,0.);tid=identity(t0)
        d=self.cfg.dispatch
        if d.beta==1 and d.beta_ride==0 and d.gamma==0 and self.active in NAMES and d.objective in ('time_only','energy_weighted'):
            active_identity={(i,j,c.pickup_index,c.dropoff_index) for (i,j),c in selected.items()}
            if active_identity!=identity(solve(NAMES.index(self.active),d.alpha)):
                raise ValueError('native and matching shadow assignment differ')
        def quality(chosen):
            regret=true_cost(chosen)-ref
            if regret < -1e-8:raise ValueError('negative oracle regret')
            ident=identity(chosen)
            return dict(regret=max(0.,regret),exact_oracle=int(ident==oid),oracle_overlap=len(ident&oid),changed_from_t0=int(ident!=tid))
        out=dict(n=n,maximum=maximum,feasible_pairs=len(self.catalog),t0=quality(t0),predictors={})
        for k,name in enumerate(NAMES):
            x=A[:,3+k];d=x-y;cov,var=centered(x,y);counts=np.zeros(4,dtype=np.int64)
            for rs in by_request.values():
                v=np.asarray(rs,dtype=float);counts+=pair_counts(v[:,3+k],v[:,3])
            out['predictors'][name]=dict(cov=cov,var=var,abs_error_sum=float(np.abs(d).sum()),sq_error_sum=float((d*d).sum()),signed_error_sum=float(d.sum()),strict=int(counts[0]),agree=int(counts[1]),predicted_ties=int(counts[2]),oracle_ties=int(counts[3]),E=quality(solve(k,1.)))
            if name in self.weights:out['predictors'][name]['R']=quality(solve(k,self.weights[name]))
        # Store one complete round per run for independent diagnostic checks.
        if self.sample is None:self.sample=dict(shape=list(shape),maximum=maximum,pairs=[dict(i=i,j=j,candidates=rs) for (i,j),rs in self.catalog.items()])
        self.rounds.append(out)
    def result(self):return dict(rounds=self.rounds,first_nonempty_round=self.sample,energy_columns=list(NAMES))
    def close(self):
        for p in self.predictors:p.cache_clear()

@contextmanager
def observe(cfg,net,mp,mh,active,weights=None):
    obs=Observer(cfg,net,mp,mh,active,weights)
    def wrapper(*a,**kw):
        obs.begin();return propose_round(*a,**kw,observer=obs)
    try:
        with patch.object(runner,'propose_round',wrapper):yield obs
    finally:obs.close()
