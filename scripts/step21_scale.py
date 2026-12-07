#!/usr/bin/env python3
"""Development-only scale and routing audit. No protocol freeze or new dependencies."""
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import math, json, random, shutil, signal, time, platform
import networkx as nx
import numpy as np
import scipy
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import step20_pilot as pilot
from step21_readiness import read, digest, verify_files, require
from fleets.network import RoadNetwork, RoadSegment
from fleets.config import RunConfig, EnergyParams
from fleets.charging import ChargingStation
from fleets.dispatch.insertion import RideRequest
from fleets.state import FleetState
from fleets.vehicle import Vehicle
from fleets.runner import run_simulation

ROOT=pilot.ROOT
SEED=21201
LIMIT_S=900 # development runtime cap per run; no outcome-based stopping
MIN_FREE=2*1024**3

class TreeNetwork(RoadNetwork):
    """Cached destination trees, with reference fallback for numerical/path ties.
    Immutable graph per run. All weights and parallel-edge choices match reference.
    """
    def __init__(self,graph):
        require(graph.is_directed() and graph.is_multigraph(),'directed multigraph required')
        super().__init__(graph)
        self.reference=pilot.PilotNetwork(graph)
        self.nodes=tuple(sorted(graph.nodes)); self.index={n:i for i,n in enumerate(self.nodes)}
        self.segments={}; self.outgoing=[[] for _ in self.nodes]
        rows=[]; cols=[]; weights=[]
        for u,v in graph.edges():
            if (u,v) in self.segments: continue
            k,a=min(graph[u][v].items(),key=lambda q:self._travel_time_for_attrs(q[1]))
            d=a['length']; t=self._travel_time_for_attrs(a)
            zu=graph.nodes[u].get('elevation',graph.nodes[u].get('ele')); zv=graph.nodes[v].get('elevation',graph.nodes[v].get('ele'))
            grade=(zv-zu)/d if zu is not None and zv is not None and math.isfinite(zu) and math.isfinite(zv) else None
            seg=RoadSegment(u,v,k,d,t,grade); self.segments[u,v]=seg
            i,j=self.index[u],self.index[v]; self.outgoing[i].append((j,t)); rows.append(j);cols.append(i);weights.append(t)
        self.reverse=csr_matrix((weights,(rows,cols)),shape=(len(self.nodes),len(self.nodes)))
        self.reverse.sort_indices()
        self.trees=lru_cache(maxsize=96)(self._tree)
        self.paths=lru_cache(maxsize=8192)(self._path)
        self.counts=Counter()
    def _tree(self,target):
        self.counts['tree_builds']+=1
        return dijkstra(self.reverse,directed=True,indices=target,return_predecessors=True)
    def _path(self,source,target):
        if source not in self.index or target not in self.index: raise nx.NodeNotFound('unknown route node')
        if source==target: return ()
        i,j=self.index[source],self.index[target]; dist,pred=self.trees(j)
        if not math.isfinite(dist[i]): raise nx.NetworkXNoPath(f'{source} to {target}')
        result=[]; origin=i
        while i!=j:
            k=int(pred[i]); require(k>=0 and dist[k]<dist[i],'invalid predecessor tree')
            # A near-tie (including floating-point ambiguity) uses the existing reference path.
            tol=1e-9+1e-11*abs(float(dist[i]))
            alternatives=sum(n!=k and math.isfinite(dist[n]) and abs(float(dist[n])+w-float(dist[i]))<=tol for n,w in self.outgoing[i])
            if alternatives:
                self.counts['reference_tie_fallbacks']+=1
                return self.reference.route_segments(source,target)
            result.append(self.segments[self.nodes[i],self.nodes[k]]); i=k
            require(len(result)<len(self.nodes),'routing cycle')
        require(math.isclose(math.fsum(s.travel_time_s for s in result),float(dist[origin]),rel_tol=1e-10,abs_tol=1e-7),'tree path duration mismatch')
        return tuple(result)
    def route_segments(self,source,target,*,objective='time'):
        if objective!='time': return self.reference.route_segments(source,target,objective=objective)
        self.counts['route_calls']+=1
        return self.paths(source,target)
    def shortest_time_path(self,source,target):
        return [source]+[s.target for s in self.route_segments(source,target)]
    def clear_cache(self):
        super().clear_cache();self.reference.clear_cache();self.trees.cache_clear();self.paths.cache_clear();self.counts.clear()
    def stats(self):
        return dict(self.counts,tree_cache=self.trees.cache_info()._asdict(),path_cache=self.paths.cache_info()._asdict())


def route_check(net,case,n=128):
    rng=random.Random(SEED); req=rng.sample(case['requests'],min(n,len(case['requests'])))
    # Real dispatch-like repeated destinations and request OD paths.
    pairs=[(r['pickup_node'],r['dropoff_node']) for r in req]
    for r in req[:min(16,len(req))]:
        pairs.extend((u,r['pickup_node']) for u in case['initial_nodes'][:8])
    pairs=list(dict.fromkeys(pairs));ref=[]; net.clear_cache()
    start=time.perf_counter()
    for a,b in pairs: ref.append(net.reference.route_segments(a,b))
    old=time.perf_counter()-start;net.clear_cache();start=time.perf_counter()
    for (a,b),r in zip(pairs,ref): require(net.route_segments(a,b)==r,'route tuple mismatch: '+str((a,b)))
    new=time.perf_counter()-start
    out={'pairs':len(pairs),'exact_matches':len(pairs),'reference_s':old,'tree_s':new,'cache':net.stats()};net.clear_cache();return out


def synthetic_case(chicago,source,aa,seed=SEED):
    """Synthetic OD with Chicago modeled direct-time template; not observed AA demand."""
    rng=random.Random(seed); zones=rng.sample(list(aa.nodes),min(64,len(aa.nodes)))
    require(len(zones)>=2,'insufficient synthetic nodes')
    # Use a fixed set of zone nodes; this is a stylized controlled scenario.
    zone_idx=[aa.index[n] for n in zones]
    time_table=np.stack([aa.trees(j)[0][zone_idx] for j in zone_idx],axis=1)
    errors=[]; requests=[]
    for r in source['requests']:
        target=math.fsum(s.travel_time_s for s in chicago.route_segments(r['pickup_node'],r['dropoff_node']))
        i=rng.randrange(len(zones)); eligible=[j for j in range(len(zones)) if j!=i and math.isfinite(time_table[i,j])]
        require(eligible,'synthetic origin unreachable'); ranked=sorted(eligible,key=lambda j:(abs(time_table[i,j]-target),j))
        j=rng.choice(ranked[:min(3,len(ranked))]); actual=float(time_table[i,j]);errors.append(actual-target)
        requests.append({'trip_id':'synthetic-aa-'+str(len(requests)), 'pickup_node':zones[i], 'dropoff_node':zones[j], 'arrival_s':r['arrival_s'], 'pooling_allowed':r['pooling_allowed'], 'template_direct_s':target, 'synthetic_direct_s':actual})
    nodes=rng.sample(list(aa.nodes),len(source['initial_nodes']))
    case={'seed':seed,'requests':requests,'initial_nodes':nodes,'stations':nodes[:4],'arrival_window_s':source['arrival_window_s'],'horizon_s':source['horizon_s'],'demand_source':'synthetic Ann Arbor OD; Chicago arrival/consent template and approximate modeled direct-time matching; no observed AA demand'}
    return case,{'zones':len(zones),'requests':len(requests),'mean_direct_time_difference_s':float(np.mean(errors)),'mae_direct_time_s':float(np.mean(np.abs(errors))), 'p90_absolute_difference_s':float(np.quantile(np.abs(errors),.9))}


def subset(case,n,fleet_n,seed):
    require(n<=len(case['requests']) and 4<=fleet_n<=len(case['initial_nodes']),'invalid scale')
    rs=random.Random(seed).sample(case['requests'],n);rs.sort(key=lambda r:(r['arrival_s'],r['trip_id']))
    return dict(case,seed=seed,requests=rs,initial_nodes=case['initial_nodes'][:fleet_n])


def execute(net,case,nid,name,model_path,model_hash):
    d,info,placebo=pilot.arm(name,model_path,model_hash)
    seed=case['seed']; cfg=RunConfig(seed,pilot.BASE,pilot.SERVICE,d,EnergyParams('physics','physics','none',0),nid,{'phase':'step21_scale_development','input_sha256':pilot.object_hash(case),'network_sha256':nid})
    rs=[RideRequest(r['trip_id'],r['pickup_node'],r['dropoff_node'],r['arrival_s'],r['pooling_allowed']) for r in case['requests']]
    fleet=FleetState(seed,[Vehicle(str(i),n,n,pilot.BASE.battery_wh*.8,pilot.BASE) for i,n in enumerate(case['initial_nodes'])])
    stations=[ChargingStation(n,36000,.9) for n in case['stations']]
    result=run_simulation(cfg,fleet,net,rs,horizon_s=case['horizon_s'],stations=stations,charging_policy=pilot.CHARGE,trace=True,information_policy=info,placebo_policy=placebo)
    s=result.summary;pilot.audit_run(s,info,placebo,len(rs))
    assignments={};picked={};dropped={};arrivals={r.request_id:r.arrival_s for r in rs}
    for e in result.events:
        k=e['kind'];r=e.get('request_id')
        if k=='assignment': require(r not in assignments,'duplicate assignment');assignments[r]=e['vehicle_id']
        if k=='pickup':
            require(r not in picked and assignments[r]==e['vehicle_id'],'pickup mismatch');picked[r]=e['time_s'];require(-1e-7<=picked[r]-arrivals[r]<=pilot.SERVICE.max_wait_s+1e-6,'wait bound')
        if k=='dropoff': require(r in picked and r not in dropped and assignments[r]==e['vehicle_id'],'dropoff mismatch');dropped[r]=e['time_s']
    require(len(picked)==s['picked_up'] and len(dropped)==s['completed'],'trace counts')
    for r in rs:
        if r.request_id in dropped:
            direct=math.fsum(x.travel_time_s for x in net.route_segments(r.pickup_node,r.dropoff_node)); actual=dropped[r.request_id]-picked[r.request_id]
            require(-1e-7<=actual<=min(pilot.SERVICE.max_ride_factor*direct,direct+pilot.SERVICE.max_extra_ride_s)+1e-6,'ride bound')
    return {'summary':s,'assignments':assignments,'completed_ids':sorted(dropped),'pickup_times':picked,'dropoff_times':dropped}

class RuntimeCap(Exception): pass

def bounded(fn,limit_s=LIMIT_S):
    def timeout(signum,frame): raise RuntimeCap('development runtime cap reached')
    old=signal.signal(signal.SIGALRM,timeout); start=time.monotonic();signal.setitimer(signal.ITIMER_REAL,limit_s)
    try:
        try: r=fn(); return {'status':'completed','wall_s':time.monotonic()-start,'result':r}
        except RuntimeCap: return {'status':'runtime_cap','wall_s':time.monotonic()-start}
    finally: signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)


def main():
    require(shutil.disk_usage(ROOT).free>MIN_FREE,'less than 2 GiB available; inspect storage first')
    prep=ROOT/'results/step21/preparation';m=read(prep/'manifest.json');require(m['authorization_for_main_campaign'] is False,'unexpected authorization');verify_files(prep,m['outputs']);verify_files(ROOT,m['inputs']);verify_files(ROOT/'data/raw/step21_preparation',m['cache'])
    c19=ROOT/'data/processed/chicago/step19';m19=read(c19/'manifest.json');verify_files(c19,m19['outputs'])
    modeldir=ROOT/'data/eved/processed/step18';pilot.read_manifest(modeldir);lock=read(modeldir/'selection_lock.json');mp=modeldir/'learned_model.json';mh=lock['model_sha256'];require(digest(mp)==mh,'model mismatch')
    cases=read(prep/'candidate_cases.json');source=cases[sorted(cases)[0]]
    out=ROOT/'results/step21/scale';out.mkdir(parents=True,exist_ok=True);runs=out/'runs';runs.mkdir(exist_ok=True)
    hashes={'chicago':m19['outputs']['chicago.graphml'],'ann_arbor':m['outputs']['ann_arbor.graphml']}
    net={'chicago':TreeNetwork(nx.read_graphml(c19/'chicago.graphml',force_multigraph=True)),'ann_arbor':TreeNetwork(nx.read_graphml(prep/'ann_arbor.graphml',force_multigraph=True))}
    design={'status':'development_only','authorization_for_main_campaign':False,'seed':SEED,'limit_s':LIMIT_S,'preparation_sha256':digest(prep/'manifest.json'),'model_sha256':mh,'networks':hashes,'script_sha256':digest(Path(__file__)),'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'networkx':nx.__version__}}
    did=pilot.object_hash(design)
    if (out/'manifest.json').exists():
        previous=read(out/'manifest.json');require(previous['design_sha256']==did,'existing scale design differs');verify_files(out,previous['files']);print('Existing verified scale audit:',out);print('STEP 21 SCALE AUDIT COMPLETE: inspect runtime/service results; PROTOCOL NOT FROZEN');return
    if (out/'design.json').exists(): require(pilot.object_hash(read(out/'design.json'))==did,'existing scale design differs')
    else: pilot.atomic(out/'design.json',design)
    def cache(key,identity,fn): return pilot.checkpoint(runs,key,pilot.object_hash({'design':did,'identity':identity}),fn)
    aa=cache('synthetic_demand',pilot.object_hash(source),lambda:dict(zip(('case','audit'),synthetic_case(net['chicago'],source,net['ann_arbor']))));aa_case=aa['case'];print('SYNTHETIC ANN ARBOR',json.dumps(aa['audit']),flush=True)
    profiles={}; localcases={'chicago':source,'ann_arbor':aa_case}
    for city,c in localcases.items():
        network=net[city]; route=cache(city+'_routing',pilot.object_hash(c),lambda:route_check(network,c));print('ROUTING',city,json.dumps(route),flush=True)
        # Small end-to-end exact replay vs the prior routing implementation.
        small=subset(c,24,12,SEED+1)
        def replay():
            network.clear_cache(); a=bounded(lambda:execute(network.reference,small,hashes[city],'energy_oracle',mp,mh));network.clear_cache(); b=bounded(lambda:execute(network,small,hashes[city],'energy_oracle',mp,mh));require(a['status']==b['status']=='completed','reference replay incomplete');require(a['result']==b['result'],'end-to-end reference/accelerated replay mismatch');return {'exact':True,'reference_s':a['wall_s'],'accelerated_s':b['wall_s']}
        eq=cache(city+'_replay',pilot.object_hash(small),replay);print('REPLAY',city,json.dumps(eq),flush=True)
        cityreport={'routing':route,'replay':eq,'runs':{}};profiles[city]=cityreport
        for n,f in ((100,25),(1000,100)):
            c1=subset(c,n,f,SEED+2)
            for arm in ('time_ride','energy_oracle'):
                # Do not launch full scale if the smaller pair failed or timed out.
                if n==1000 and any(cityreport['runs'].get('100_'+a,{}).get('status')!='completed' for a in ('time_ride','energy_oracle')): continue
                require(shutil.disk_usage(ROOT).free>MIN_FREE,'storage guard before new run')
                key=f'{city}_{n}_{arm}'
                def job():
                    network.clear_cache();print('START',key,'development cap',LIMIT_S,'s',flush=True); result=bounded(lambda:execute(network,c1,hashes[city],arm,mp,mh));result['routing_cache']=network.stats();return result
                r=cache(key,pilot.object_hash({'case':c1,'arm':arm}),job); s=r.get('result',{}).get('summary',{}); row={'status':r['status'],'wall_s':r['wall_s'],'requests':n,'vehicles':f,'completed':s.get('completed'),'rejected':s.get('rejected'),'battery_wh':s.get('battery_net_depletion_wh'),'vehicles_below_reserve':s.get('vehicles_ever_below_reserve'),'routing_cache':r.get('routing_cache'),'wait_s_picked':s.get('wait_s_picked'),'ride_s_completed':s.get('ride_s_completed')}; cityreport['runs'][f'{n}_{arm}']=row;print('SCALE',key,json.dumps(row),flush=True)
    report={'status':'DEVELOPMENT_ONLY_NOT_FROZEN','authorization_for_main_campaign':False,'design_sha256':did,'synthetic_demand':aa['audit'],'profiles':profiles,'limitations':['One scale seed per city and size; not a sizing pilot or inference','Synthetic Ann Arbor OD; matched approximately on modeled time only','Constant speed, deterministic nominal plant, no empirical residual sampling or kinetic braking','Runtime cap is not evidence of infeasibility or energy outcome; capped runs have no outcomes','No new predictor fit or test-set tuning']}
    pilot.atomic(out/'scale_report.json',report);pilot.atomic(out/'manifest.json',{'design_sha256':did,'files':{str(p.relative_to(out)):digest(p) for p in sorted(out.rglob('*.json')) if p.name!='manifest.json'}})
    print('Outputs:',out,flush=True);print('STEP 21 SCALE AUDIT COMPLETE: inspect runtime/service results; PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__': main()
