#!/usr/bin/env python3
"""Development-only preparation of larger inputs and a candidate independent network.
Never freezes the protocol, changes prior outputs, or runs a main campaign.
"""
from contextlib import contextmanager
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
from urllib.parse import urlparse
import json, math, random, shutil, tempfile, time
import networkx as nx
import numpy as np
import tifffile
import step19_chicago as s19
from step20_pilot import PilotNetwork, STANDARD, ENERGY, SERVICE, CHARGE, BASE, object_hash
from step21_readiness import audit, verify_files, digest, read, require
from fleets.network import RoadNetwork
from fleets.motion import stop_to_stop
from fleets.config import RunConfig, EnergyParams
from fleets.energy.information import InformationPolicy, build_information_predictor
from fleets.dispatch.insertion import RideRequest, enumerate_insertions
from fleets.dispatch.objectives import score_insertion
from fleets.vehicle import Vehicle, PassengerStop
from fleets.charging import ChargingStation, ReserveScreen

ROOT=s19.ROOT
DATES=('2024-06-12','2024-06-13')
AA=(42.24,-83.79,42.32,-83.70) # provisional bounded candidate, not prequalified as hilly
SEED=21101
N_REQUESTS=1000
N_FLEET=100
MIN_FREE=3*1024**3
MAX_CACHE=256*1024**2

@contextmanager
def location(bbox=None,stamp=None):
    old=(s19.S,s19.W,s19.N,s19.E,s19.STAMP)
    try:
        if bbox is not None: s19.S,s19.W,s19.N,s19.E=bbox
        if stamp is not None: s19.STAMP=stamp
        yield
    finally: s19.S,s19.W,s19.N,s19.E,s19.STAMP=old

def guard(root,cache):
    require(shutil.disk_usage(root).free>MIN_FREE,'need >3 GiB available; free space safely before continuing')
    require(sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())<=MAX_CACHE,'development source cache exceeds 256 MiB; inspect before continuing')

def fetch(root,cache,name,url,params=None):
    guard(root,cache)
    p=s19.fetch(cache,name,url,params)
    guard(root,cache)
    return p

def timestamps(day):
    start=datetime.fromisoformat(day+'T17:00:00')
    return [(start+timedelta(minutes=15*i)).isoformat(timespec='milliseconds') for i in range(4)]

def demand_bin(root,cache,graph,stamp):
    prefix=stamp[:10].replace('-','')+'_'+stamp[11:16].replace(':','')
    with location(stamp=stamp):
        where=f"trip_start_timestamp = '{stamp}'"+''.join(f' AND {p}_centroid_latitude between {s19.S} and {s19.N} AND {p}_centroid_longitude between {s19.W} and {s19.E}' for p in ('pickup','dropoff'))
        n=int(read(fetch(root,cache,prefix+'_count.json',s19.CITY,{'$select':'count(*) as n','$where':where}))[0]['n'])
        require(0<=n<10000,'unexpected demand count; no silent truncation')
        cols='trip_id,trip_start_timestamp,pickup_centroid_latitude,pickup_centroid_longitude,dropoff_centroid_latitude,dropoff_centroid_longitude,shared_trip_authorized,shared_trip_match,trip_seconds,trip_miles'
        rows=read(fetch(root,cache,prefix+'_rows.json',s19.CITY,{'$select':cols,'$where':where,'$order':'trip_id','$limit':10000}))
        require(isinstance(rows,list) and len(rows)==n,'incomplete or changed demand query')
        return s19.map_trips(rows,graph)

def make_case(bins,graph,seed,n=N_REQUESTS,fleet_n=N_FLEET):
    pool=[]; seen=set()
    for i,rows in enumerate(bins):
        for row in rows:
            require(row['trip_id'] not in seen,'duplicate trip across bins'); seen.add(row['trip_id'])
            require(row['pickup_node'] in graph and row['dropoff_node'] in graph,'unknown mapped node')
            pool.append((i,row))
    require(len(pool)>=n and len(graph)>=fleet_n,'insufficient mapped demand or fleet nodes for provisional scale')
    selected=random.Random(seed).sample(sorted(pool,key=lambda v:v[1]['trip_id']),n)
    rng=random.Random(seed+1)
    requests=sorted([dict(r,arrival_s=i*900+rng.random()*900,source_bin=i) for i,r in selected],key=lambda r:(r['arrival_s'],r['trip_id']))
    nodes=random.Random(seed+2).sample(sorted(graph.nodes),fleet_n)
    return {'seed':seed,'requests':requests,'initial_nodes':nodes,'stations':nodes[:4], 'arrival_window_s':3600,'horizon_s':5400,'demand_source':'Chicago TNP rounded trip starts; modeled within-bin arrivals','scope':'development_candidate_only'}

def acquire_ann_arbor(root,cache):
    with location(bbox=AA):
        osm=fetch(root,cache,'aa_osm.json',s19.OVERPASS,{'data':s19.osm_query()})
        g,uncertain,ways=s19.graph_from_osm(read(osm)); before={'nodes':len(g),'edges':g.number_of_edges()}; g=s19.largest_scc(g)
        S,W,N,E=AA
        dm=read(fetch(root,cache,'aa_dem.json',s19.DEM,{'bbox':f'{W-.001},{S-.001},{E+.001},{N+.001}','bboxSR':'4326','imageSR':'4326','size':'1000,1000','adjustAspectRatio':'false','format':'tiff','pixelType':'F32','compression':'None','interpolation':'RSP_BilinearInterpolation','f':'json'}))
        require('href' in dm and 'extent' in dm,'DEM export failed: '+str(dm))
        require(dm['extent']['spatialReference']['wkid']==4326,'unexpected DEM CRS')
        h=urlparse(dm['href']); require(h.scheme in ('http','https') and h.hostname and h.hostname.endswith('.nationalmap.gov'),'unexpected DEM host')
        p=fetch(root,cache,'aa_dem.tif',h._replace(scheme='https').geturl()); arr=tifffile.imread(p)
        require(arr.shape==(int(dm['height']),int(dm['width'])),'DEM shape mismatch')
        missing=s19.add_elevation(g,uncertain,arr,dm['extent'])
    return g,{'bbox':AA,'osm_snapshot_requested':s19.OSM_DATE,'before_scc':before,'way_audit':dict(ways),'missing_elevation_reasons':dict(missing),'demand':'not acquired; any later synthetic demand must be explicitly labeled'}

def grade_audit(g):
    base=s19.graph_audit(g); known=0.; weighted=0.; bands={str(t):0. for t in (.03,.05,.10,.15,.20)}
    for u,v,a in g.edges(data=True):
        z0=g.nodes[u].get('elevation'); z1=g.nodes[v].get('elevation'); d=a['length']
        if z0 is None or z1 is None: continue
        slope=abs(z1-z0)/d; known+=d; weighted+=slope*d
        for t in bands:
            if slope>float(t): bands[t]+=d
    require(known>0,'no known grades')
    base.update(known_grade_length_km=known/1000, length_weighted_mean_abs_grade=weighted/known,
                known_length_fraction_above_abs_grade={t:v/known for t,v in bands.items()})
    return base

def route_benchmark(g,pairs):
    # Cold unique OD paths, exact path/parallel-edge equivalence; same-path motion sensitivity.
    reference=RoadNetwork(g); fast=PilotNetwork(g)
    records=[]
    for u,v in pairs:
        start=time.perf_counter(); a=reference.route_segments(u,v); t0=time.perf_counter()-start
        start=time.perf_counter(); b=fast.route_segments(u,v); t1=time.perf_counter()-start
        require(a==b,'cached routing differs from reference')
        duration=math.fsum(e.travel_time_s for e in a); distance=math.fsum(e.distance_m for e in a)
        require(duration>0 and distance>0,'invalid benchmark route')
        stopped=math.fsum(stop_to_stop(e.distance_m,e.distance_m/e.travel_time_s,BASE.accel_max,BASE.brake_max).duration_s for e in a)
        records.append({'source':u,'target':v,'edges':len(a),'distance_m':distance,'constant_s':duration,'node_stop_same_path_s':stopped,'reference_wall_s':t0,'cached_wall_s':t1})
    require(bool(records),'empty benchmark')
    return {'pairs':len(records),'exact_matches':len(records),'reference_wall_s':sum(x['reference_wall_s'] for x in records),'cached_wall_s':sum(x['cached_wall_s'] for x in records),'median_node_stop_time_ratio':float(np.median([x['node_stop_same_path_s']/x['constant_s'] for x in records])),'records':records}

def candidate_panel(net,case,model_path,model_hash):
    # Fixed, constructed node-based states, not a sample from realized pilot decisions.
    # Same requests/commitments/reserve filter across all prediction modes.
    cfg=RunConfig(SEED,BASE,SERVICE,STANDARD,EnergyParams('physics','physics','none',0),'step21_development',{})
    modes={'oracle':InformationPolicy('oracle'),'physics':InformationPolicy('physics'),'learned':InformationPolicy('learned',model_path=str(model_path),model_sha256=model_hash),**{f'error_{s}':InformationPolicy('degraded_oracle',s) for s in (100,300,1000)}}
    pred={k:build_information_predictor(cfg,net,v) for k,v in modes.items()}
    screen=ReserveScreen(net,[ChargingStation(n,36000,.9) for n in case['stations']],CHARGE)
    chosen=random.Random(SEED+9).sample(case['requests'],20)
    rows=[]; states=[]
    for state in range(4):
        batch=chosen[state*5:state*5+5]; r=batch[0]
        new=RideRequest(r['trip_id'],r['pickup_node'],r['dropoff_node'],0.,r['pooling_allowed'])
        values={name:{} for name in modes}
        for j,old in enumerate(batch[1:]):
            node=new.pickup_node if j==0 else old['pickup_node']
            v=Vehicle(str(j),node,node,BASE.battery_wh*.8,BASE)
            registry={}; oldplan=()
            if j%2:
                prior=RideRequest(old['trip_id'],old['pickup_node'],old['dropoff_node'],0.,old['pooling_allowed'])
                registry[prior.request_id]=prior
                oldplan=(PassengerStop(prior.request_id,'pickup',prior.pickup_node),PassengerStop(prior.request_id,'dropoff',prior.dropoff_node))
                v.set_stop_plan(oldplan)
            for mode,p in pred.items():
                for c in enumerate_insertions(v,new,network=net,service=SERVICE,requests=registry,onboard_pickup_s={},now_s=0.,edge_predictor=p):
                    if not screen(v,new,c): continue
                    key=(j,c.pickup_index,c.dropoff_index); values[mode][key]=(c.delta.predicted_energy_wh,score_insertion(c.delta,ENERGY),c.delta.route_time_s,c.delta.passenger_ride_s)
        ref=values['oracle']; keys=sorted(ref)
        for name,table in values.items():
            require(set(table)==set(ref),'predictor-dependent candidate feasibility')
            require(all(table[k][2:]==ref[k][2:] for k in keys),'predictor-dependent service timing')
        winners={name:list(min(keys,key=lambda k:(table[k][1],k))) if keys else None for name,table in values.items()}
        states.append({'state':state,'request_id':new.request_id,'feasible_insertions':len(keys),'winners':winners})
        for k in keys:
            rows.append({'state':state,'candidate':list(k),'delta_wh':{name:table[k][0] for name,table in values.items()},'scores':{name:table[k][1] for name,table in values.items()}})
    require(bool(rows),'no feasible insertion candidates in fixed panel')
    stats={}
    for name in modes:
        errors=np.asarray([r['delta_wh'][name]-r['delta_wh']['oracle'] for r in rows]); comparable=[s for s in states if s['feasible_insertions']>1]
        stats[name]={'mae_wh':float(np.abs(errors).mean()),'rmse_wh':float(np.sqrt(np.square(errors).mean())),'winner_changes':sum(s['winners'][name]!=s['winners']['oracle'] for s in comparable),'states_with_multiple_candidates':len(comparable)}
    return {'reference':'deterministic modeled insertion energy, not measured insertion truth','design':'four constructed states, four candidate vehicles/state, alternating committed and idle; not operationally representative','states':states,'candidates':rows,'statistics':stats}

def main(root=ROOT):
    parent=root/'results/step21'; final=parent/'preparation'; cache=root/'data/raw/step21_preparation'; cache.mkdir(parents=True,exist_ok=True)
    guard(root,cache)
    # Verify previous immutable evidence again; no simulation replay.
    ready=audit(root); require(ready['status']=='BLOCKED_NOT_FROZEN','unexpected readiness status')
    if final.exists():
        m=read(final/'manifest.json'); verify_files(final,m['outputs']); verify_files(cache,m['cache']); verify_files(root,m['inputs']); require(m['authorization_for_main_campaign'] is False,'unexpected authorization')
        print('Existing verified preparation:',final); print('STEP 21 PREPARATION PASS: development inputs staged; PROTOCOL NOT FROZEN'); return
    c19=root/'data/processed/chicago/step19'; c18=root/'data/eved/processed/step18'; m19=read(c19/'manifest.json')
    g=nx.read_graphml(c19/'chicago.graphml',force_multigraph=True); report={'authorization_for_main_campaign':False,'status':'development_inputs_only','network':{'chicago':grade_audit(g)},'windows':{}}
    print('CHICAGO TERRAIN',json.dumps(report['network']['chicago']),flush=True)
    cases={}
    for day in DATES:
        bins=[]; counts=[]
        for stamp in timestamps(day):
            if stamp==s19.STAMP:
                mapped=read(c19/'mapped_trips.json'); info=read(c19/'integration_report.json')['demand']
            else: mapped,info=demand_bin(root,cache,g,stamp)
            bins.append(mapped); counts.append(dict(info)); print('DEMAND',stamp,json.dumps(dict(info)),flush=True)
        n=sum(len(x) for x in bins)
        report['windows'][day]={'bins':counts,'mapped_total':n,'candidate_size':N_REQUESTS,'sufficient_for_candidate':n>=N_REQUESTS}
        if n>=N_REQUESTS: cases[day]=make_case(bins,g,SEED+len(cases))
    require(len(cases)==len(DATES),'at least one proposed demand window has fewer than 1000 mapped trips; do not resample or fabricate')
    aa,aa_meta=acquire_ann_arbor(root,cache); require(not set(aa.nodes)&set(g.nodes),'candidate independent graph overlaps Chicago node IDs')
    report['network']['ann_arbor']=dict(grade_audit(aa),**aa_meta)
    print('ANN ARBOR TERRAIN',json.dumps(report['network']['ann_arbor']),flush=True)
    # Small reproducible performance samples; no extrapolation to full-scale run time.
    r0=random.Random(SEED+3).sample(cases[DATES[0]]['requests'],16)
    chicago_pairs=list(dict.fromkeys((r['pickup_node'],r['dropoff_node']) for r in r0))
    rng=random.Random(SEED+4); nodes=sorted(aa.nodes); aa_pairs=[tuple(rng.sample(nodes,2)) for _ in range(16)]
    report['routing']={'chicago':route_benchmark(g,chicago_pairs),'ann_arbor':route_benchmark(aa,aa_pairs)}
    for k,v in report['routing'].items(): print('ROUTING',k,json.dumps({a:b for a,b in v.items() if a!='records'}),flush=True)
    lock=read(c18/'selection_lock.json'); panel=candidate_panel(PilotNetwork(g),cases[DATES[0]],c18/'learned_model.json',lock['model_sha256'])
    print('INSERTION PANEL',json.dumps(panel['statistics']),flush=True)
    report['limitations']=['No larger simulation or new power estimates executed','Ann Arbor is a candidate; not certified hilly, no observed demand or validated road-deck grades','Candidate Chicago windows are adjacent weekday historical bins; arrivals are reconstructed, not observed','Stop at every node is only a same-path timing sensitivity; no realistic motion validation','Insertion panel is small, constructed and model-relative, not measured decision-time truth','Empirical residual transfer and final statistical decisions remain unresolved']
    report['pilot_manifest_sha256']=ready['step20_manifest_sha256']; report['model_sha256']=lock['model_sha256']
    with tempfile.TemporaryDirectory(dir=parent,prefix='.prepare_') as td:
        out=Path(td); nx.write_graphml(aa,out/'ann_arbor.graphml'); reloaded=nx.read_graphml(out/'ann_arbor.graphml',force_multigraph=True)
        require(set(reloaded.nodes)==set(aa.nodes) and set(reloaded.edges(keys=True))==set(aa.edges(keys=True)),'network roundtrip mismatch')
        s19.dump(out/'candidate_cases.json',cases); s19.dump(out/'preparation_report.json',report); s19.dump(out/'insertion_panel.json',panel)
        input_paths=['scripts/step21_prepare.py','scripts/step21_readiness.py','scripts/step20_pilot.py','scripts/step19_chicago.py','data/processed/chicago/step19/manifest.json','data/eved/processed/step18/manifest.json','results/step20/manifest.json']
        input_paths+= [str(p.relative_to(root)) for p in sorted((root/'src/fleets').rglob('*.py'))]
        manifest={'authorization_for_main_campaign':False,'outputs':{p.name:digest(p) for p in out.iterdir() if p.is_file()},'cache':{p.name:digest(p) for p in cache.iterdir() if p.is_file()},'inputs':{name:digest(root/name) for name in input_paths}}
        s19.dump(out/'manifest.json',manifest); out.rename(final)
    print('Outputs:',final,flush=True); print('STEP 21 PREPARATION PASS: development inputs staged; PROTOCOL NOT FROZEN',flush=True)

if __name__=='__main__': main()
