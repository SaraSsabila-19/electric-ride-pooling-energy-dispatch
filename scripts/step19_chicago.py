#!/usr/bin/env python3
"""Bounded Chicago engineering integration; not a confirmatory demand sample."""
from dataclasses import asdict
from datetime import datetime, timezone
from collections import Counter
import hashlib, json, math, random, re, shutil, tempfile, platform
from pathlib import Path
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
import tifffile
from fleets.network import RoadNetwork
from fleets.config import RunConfig, ServiceParams, DispatchParams, EnergyParams
from fleets.dispatch.insertion import RideRequest
from fleets.state import FleetState
from fleets.vehicle import Vehicle
from fleets.charging import ChargingStation, ChargingPolicy
from fleets.energy.information import InformationPolicy
from fleets.energy.learned import load_model
from fleets.runner import run_simulation
from step17e_calibrate import BASE

ROOT=Path(__file__).resolve().parents[1]
S,W,N,E=41.86,-87.66,41.93,-87.60
STAMP='2024-06-12T17:00:00.000'
OSM_DATE='2024-06-12T22:00:00Z'
SEED=1901
ROADS={'motorway','trunk','primary','secondary','tertiary','unclassified','residential','motorway_link','trunk_link','primary_link','secondary_link','tertiary_link','living_street','service'}
OVERPASS='https://overpass-api.de/api/interpreter'
CITY='https://data.cityofchicago.org/resource/n26f-ihde.json'
DEM='https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage'
MAX_BYTES=64*1024**2

def digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def dump(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')

def require(ok,msg):
    if not ok: raise ValueError(msg)

def fetch(cache,name,url,params=None):
    full=url+('?' + urlencode(params) if params else '')
    p=cache/name; meta=cache/(name+'.provenance.json')
    if p.exists() or meta.exists():
        require(p.is_file() and meta.is_file(),f'incomplete cached source {name}; inspect before retry')
        m=json.loads(meta.read_text()); require(m['url']==full and m['sha256']==digest(p),f'cached source mismatch: {name}')
        return p
    print('Fetching',name,flush=True)
    req=Request(full,headers={'User-Agent':'Fleets-research/step19 (bounded academic engineering audit)','Accept':'*/*'})
    with tempfile.NamedTemporaryFile(dir=cache,delete=False) as tmp:
        t=Path(tmp.name)
        try:
            with urlopen(req,timeout=240) as response:
                size=0
                while chunk:=response.read(1024*1024):
                    size+=len(chunk); require(size<=MAX_BYTES,'source exceeds 64 MiB limit'); tmp.write(chunk)
                response_url=response.geturl()
            tmp.close(); require(size>0,'empty source'); t.rename(p)
            dump(meta,{'url':full,'response_url':response_url,'retrieved_utc':datetime.now(timezone.utc).isoformat(),'bytes':size,'sha256':digest(p)})
        finally:
            if t.exists(): t.unlink()
    return p

def inside(lat,lon): return S<=lat<=N and W<=lon<=E

def osm_query():
    regex='|'.join(sorted(ROADS))
    return f'[out:json][timeout:180][date:"{OSM_DATE}"];way["highway"~"^({regex})$"]({S},{W},{N},{E});(._;>;);out body;'

def allowed(tags):
    if tags.get('highway') not in ROADS: return False
    access=next((tags[k] for k in ('motorcar','motor_vehicle','vehicle','access') if k in tags),'yes')
    if access not in ('yes','permissive','designated'): return False
    if tags.get('service') in ('parking_aisle','driveway','drive-through','emergency_access'): return False
    if any(k in tags for k in ('access:conditional','vehicle:conditional','motor_vehicle:conditional','motorcar:conditional','oneway:conditional')): return False
    if tags.get('oneway') not in (None,'yes','1','true','no','0','false','-1'): return False
    return True

def directions(tags):
    flag=tags.get('oneway')
    if flag=='-1': return (-1,)
    if flag in ('yes','1','true') or (flag is None and (tags.get('junction') in ('roundabout','circular') or tags.get('highway') in ('motorway','motorway_link'))): return (1,)
    return (1,-1)

def speed(tags, direction):
    raw=tags.get('maxspeed:forward' if direction==1 else 'maxspeed:backward',tags.get('maxspeed',''))
    m=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(mph|km/h|kph)?\s*',str(raw).lower())
    if m:
        val=float(m[1])*(1.609344 if m[2]=='mph' else 1)
        if 5<=val<=130: return val,'tag'
    return 22.,'default'

def graph_from_osm(obj):
    require(not obj.get('remark'),f'Overpass incomplete: {obj.get("remark")}')
    elements=obj['elements']; nodes={str(e['id']):(float(e['lat']),float(e['lon'])) for e in elements if e['type']=='node'}
    g=nx.MultiDiGraph(); audit=Counter(); uncertain=set()
    for way in sorted((e for e in elements if e['type']=='way'),key=lambda e:e['id']):
        tags=way.get('tags',{}); audit['ways_seen']+=1
        if not allowed(tags): audit['ways_excluded']+=1; continue
        ids=list(map(str,way['nodes'])); require(all(n in nodes for n in ids),'incomplete OSM way nodes')
        for idx,(a,b) in enumerate(zip(ids,ids[1:])):
            if a==b or not inside(*nodes[a]) or not inside(*nodes[b]): continue
            d=RoadNetwork._haversine_m(nodes[a],nodes[b])
            if d<.1: audit['short_segments_excluded']+=1; continue
            for k in (a,b): g.add_node(k,y=nodes[k][0],x=nodes[k][1])
            if any(tags.get(k,'no') not in ('no','false','0') for k in ('bridge','tunnel')): uncertain.update((a,b))
            for direction in directions(tags):
                u,v=(a,b) if direction==1 else (b,a); cap,source=speed(tags,direction)
                g.add_edge(u,v,key=f'{way["id"]}:{idx}:{direction}',length=d,maxspeed=cap,speed_source=source,highway=tags['highway'],osm_way=str(way['id']))
    require(g.number_of_nodes()>=2 and g.number_of_edges()>0,'empty road graph')
    return g,uncertain,audit

def largest_scc(g):
    comp=max(nx.strongly_connected_components(g),key=lambda c:(len(c),min(c)))
    require(len(comp)>=2,'no routable strongly connected component')
    return g.subgraph(sorted(comp)).copy()

def add_elevation(g,uncertain,arr,extent):
    require(arr.ndim==2 and arr.dtype.kind=='f','DEM must be a 2D floating point raster')
    x0,y0,x1,y1=[float(extent[k]) for k in ('xmin','ymin','xmax','ymax')]
    require(x0<=W+1e-8 and y0<=S+1e-8 and x1>=E-1e-8 and y1>=N-1e-8,'DEM extent does not cover graph')
    h,w=arr.shape; missing=Counter()
    for n,a in g.nodes(data=True):
        if n in uncertain: missing['bridge_tunnel_adjacent']+=1; continue
        # Pixel-center bilinear interpolation; no extrapolation or nodata filling.
        col=(a['x']-x0)/(x1-x0)*w-.5; row=(y1-a['y'])/(y1-y0)*h-.5
        i,j=math.floor(row),math.floor(col)
        if not (0<=i<h-1 and 0<=j<w-1): missing['edge_of_raster']+=1; continue
        z=arr[i:i+2,j:j+2].astype(float)
        if not (np.isfinite(z).all() and ((z>=-100)&(z<=1000)).all()): missing['nodata_or_implausible']+=1; continue
        u,v=col-j,row-i; a['elevation']=float((1-v)*((1-u)*z[0,0]+u*z[0,1])+v*((1-u)*z[1,0]+u*z[1,1]))
    # Mark endpoints of implausible slopes as unknown rather than clipping them.
    bad=set()
    for u,v,a in g.edges(data=True):
        z0=g.nodes[u].get('elevation'); z1=g.nodes[v].get('elevation')
        if z0 is not None and z1 is not None and abs(z1-z0)/a['length']>.25: bad.update((u,v))
    for n in bad: g.nodes[n].pop('elevation',None)
    missing['implausible_slope_endpoints']=len(bad)
    return missing

def xyz(lat,lon):
    a,b=math.radians(lat),math.radians(lon); return (math.cos(a)*math.cos(b),math.cos(a)*math.sin(b),math.sin(a))

def map_trips(rows,g):
    ids=sorted(g.nodes); tree=cKDTree([xyz(g.nodes[n]['y'],g.nodes[n]['x']) for n in ids]); audit=Counter(); accepted=[]; seen=set()
    for row in rows:
        tid=row['trip_id']; require(tid not in seen,'duplicate trip ID'); seen.add(tid)
        try:
            require(datetime.fromisoformat(row['trip_start_timestamp'])==datetime.fromisoformat(STAMP),'unexpected timestamp')
            coords=[(float(row[f'{p}_centroid_latitude']),float(row[f'{p}_centroid_longitude'])) for p in ('pickup','dropoff')]
            require(all(inside(*c) for c in coords),'out-of-bounds coordinate')
        except (ValueError,TypeError,KeyError): audit['invalid_or_outside']+=1; continue
        nodes=[ids[int(tree.query(xyz(*c))[1])] for c in coords]
        snaps=[RoadNetwork._haversine_m(c,(g.nodes[n]['y'],g.nodes[n]['x'])) for c,n in zip(coords,nodes)]
        if max(snaps)>500: audit['snap_over_500m']+=1; continue
        if nodes[0]==nodes[1]: audit['same_node']+=1; continue
        consent=row.get('shared_trip_authorized')
        if not (consent is None or type(consent) is bool or consent in ('true','false')): raise ValueError('unknown consent field')
        if consent is None: audit['missing_consent_nonpoolable']+=1
        accepted.append({'trip_id':tid,'pickup_node':nodes[0],'dropoff_node':nodes[1],'pooling_allowed':consent is True or consent=='true','snap_m':snaps,'source_timestamp':row['trip_start_timestamp']})
    audit['input_rows']=len(rows); audit['mapped_rows']=len(accepted)
    return accepted,audit

def sample_requests(mapped,n=24,seed=SEED):
    require(len(mapped)>=n,f'only {len(mapped)} eligible rows; need {n}')
    chosen=random.Random(seed).sample(sorted(mapped,key=lambda r:r['trip_id']),n)
    rng=random.Random(seed+1)
    return sorted([dict(r,arrival_s=rng.uniform(0,900)) for r in chosen],key=lambda r:(r['arrival_s'],r['trip_id']))

def graph_audit(g):
    lengths=[]; grades=[]; missing=0.; default=0
    for u,v,a in g.edges(data=True):
        d=a['length']; lengths.append(d); default+=a['speed_source']=='default'
        z0=g.nodes[u].get('elevation'); z1=g.nodes[v].get('elevation')
        if z0 is None or z1 is None: missing+=d
        else: grades.append((z1-z0)/d)
    return {'nodes':len(g),'edges':len(lengths),'directed_length_km':sum(lengths)/1000,'default_speed_edges':default,'grade_known_edges':len(grades),'grade_missing_length_fraction':missing/sum(lengths),'grade_percentiles':np.percentile(grades,[0,5,50,95,100]).tolist() if grades else None}

def smoke(g,selected,model_path,model_hash,network_sha):
    net=RoadNetwork(g); model=load_model(model_path,model_hash)
    require(model.edge_predictor(BASE) is not None,'model/physical parameters inconsistent')
    rng=random.Random(SEED+2); nodes=rng.sample(sorted(g.nodes),12)
    stations=[ChargingStation(n,36000,.9) for n in nodes[:2]]
    requests=[RideRequest(r['trip_id'],r['pickup_node'],r['dropoff_node'],r['arrival_s'],r['pooling_allowed']) for r in selected]
    spec={'source':'Chicago TNP n26f-ihde','seed':SEED,'timestamp':STAMP,'n':len(requests),'arrival':'uniform modeled within 15 min bin','network_sha256':network_sha}
    configs=[]; results={}
    for name,objective,info in [('time_ride','time_ride',InformationPolicy('physics')),('energy_learned','energy_weighted',InformationPolicy('learned',model_path=str(model_path),model_sha256=model_hash)),('energy_oracle','energy_weighted',InformationPolicy('oracle'))]:
        config=RunConfig(SEED,BASE,ServiceParams(900,2,600,20,15,'stay'),DispatchParams(60,60,'hungarian',objective,0 if objective=='time_ride' else 1,1,1,0,100,600,4),EnergyParams('physics','physics','none',0),'step19/chicago.graphml',spec)
        fleet=FleetState(SEED,[Vehicle(str(i),n,n,BASE.battery_wh*.8,BASE) for i,n in enumerate(nodes)])
        s=run_simulation(config,fleet,net,requests,horizon_s=2700,stations=stations,charging_policy=ChargingPolicy(350,.25,.8)).summary
        require(s['requests']==len(requests)==s['completed']+s['rejected']+s['onboard_at_end']+s['unpicked_at_end'],'request balance')
        require(abs(s['initial_battery_wh']+s['battery_added_wh']-s['battery_net_depletion_wh']-s['final_battery_wh'])<1e-4,'SOC balance')
        require(s['battery_deficit_wh']<1e-6 and s['stranded_vehicles']==0,'battery deficit or stranding')
        require(s['completed']>0,'no completed trips in engineering run')
        configs.append({'name':name,'config':asdict(config),'information':info.metadata()}); results[name]=s
        print(name,'completed',s['completed'],'rejected',s['rejected'],'battery Wh',round(s['battery_net_depletion_wh'],3),flush=True)
    # Fixed all-edge domain support diagnostic, not executed-edge accuracy.
    supported=known=total=0; support_m=all_m=0.
    for u,v,k,a in g.edges(keys=True,data=True):
        total+=1; all_m+=a['length']; z0=g.nodes[u].get('elevation'); z1=g.nodes[v].get('elevation')
        if z0 is None or z1 is None: continue
        known+=1; d=a['length']; t=net._travel_time_for_attrs(a); _,ok=model.correction(d,t,(z1-z0)/d)
        if ok: supported+=1; support_m+=d
    return {'configs':configs,'initial_nodes':nodes,'stations':[asdict(s) for s in stations],'charging_policy':asdict(ChargingPolicy(350,.25,.8)),'horizon_s':2700,'summaries':results,'all_edge_support':{'edges':total,'known_grade':known,'supported':supported,'supported_fraction':supported/total,'supported_length_fraction':support_m/all_m}}

def main():
    require(shutil.disk_usage(ROOT).free>1024**3,'need at least 1 GiB free')
    model_dir=ROOT/'data/eved/processed/step18'; model_path=model_dir/'learned_model.json'; lock=json.loads((model_dir/'selection_lock.json').read_text()); model_hash=lock['model_sha256']
    load_model(model_path,model_hash)
    require(lock['validation_beats_distance_grade'] is True,'learned model not selected as validation improvement')
    cache=ROOT/'data/raw/osm/step19_sources'; cache.mkdir(parents=True,exist_ok=True)
    parent=ROOT/'data/processed/chicago'; parent.mkdir(parents=True,exist_ok=True); final=parent/'step19'; require(not final.exists(),'step19 output already exists; do not overwrite')
    osm=fetch(cache,'osm.json',OVERPASS,{'data':osm_query()}); g,uncertain,ga=graph_from_osm(json.loads(osm.read_text())); before={'nodes':len(g),'edges':g.number_of_edges()}; g=largest_scc(g)
    # Pad raster extent to allow pixel-center interpolation at network boundary.
    dem_meta=fetch(cache,'dem.json',DEM,{'bbox':f'{W-.001},{S-.001},{E+.001},{N+.001}','bboxSR':'4326','imageSR':'4326','size':'1000,1000','adjustAspectRatio':'false','format':'tiff','pixelType':'F32','compression':'None','interpolation':'RSP_BilinearInterpolation','f':'json'})
    dm=json.loads(dem_meta.read_text()); require('href' in dm and 'extent' in dm,f'DEM export failed: {dm}')
    require(dm['extent']['spatialReference']['wkid']==4326,'unexpected DEM CRS'); h=urlparse(dm['href']); require(h.scheme in ('http','https') and h.hostname and h.hostname.endswith('.nationalmap.gov'),'unexpected DEM download host')
    dem_url=h._replace(scheme='https').geturl()
    dem=fetch(cache,'dem.tif',dem_url); arr=tifffile.imread(dem); require(arr.shape==(int(dm['height']),int(dm['width'])),'DEM shape mismatch'); missing=add_elevation(g,uncertain,arr,dm['extent'])
    audit=graph_audit(g); require(audit['grade_known_edges']>0,'no measured DEM grades'); print('NETWORK',json.dumps(audit),flush=True)
    where=f"trip_start_timestamp = '{STAMP}'" + ''.join(f' AND {p}_centroid_latitude between {S} and {N} AND {p}_centroid_longitude between {W} and {E}' for p in ('pickup','dropoff'))
    count_path=fetch(cache,'tnp_count.json',CITY,{'$select':'count(*) as n','$where':where}); count=int(json.loads(count_path.read_text())[0]['n']); require(24<=count<10000,f'unexpected source count {count}')
    columns='trip_id,trip_start_timestamp,pickup_centroid_latitude,pickup_centroid_longitude,dropoff_centroid_latitude,dropoff_centroid_longitude,shared_trip_authorized,shared_trip_match,trip_seconds,trip_miles'
    rows_path=fetch(cache,'tnp_rows.json',CITY,{'$select':columns,'$where':where,'$order':'trip_id','$limit':10000}); rows=json.loads(rows_path.read_text()); require(isinstance(rows,list) and len(rows)==count,'TNP query incomplete or changed')
    mapped,da=map_trips(rows,g); selected=sample_requests(mapped); print('DEMAND',json.dumps(da),flush=True)
    with tempfile.TemporaryDirectory(dir=parent,prefix='.step19_') as td:
        out=Path(td); nx.write_graphml(g,out/'chicago.graphml'); flat=g.copy()
        for n in flat: flat.nodes[n]['elevation']=0.
        nx.write_graphml(flat,out/'chicago_flat_counterfactual.graphml'); del flat
        # Reload persisted graph before executing smoke.
        reloaded=RoadNetwork.from_graphml(out/'chicago.graphml').graph
        dump(out/'mapped_trips.json',mapped); dump(out/'requests.json',selected)
        result=smoke(reloaded,selected,model_path,model_hash,digest(out/'chicago.graphml')); dump(out/'smoke_results.json',result)
        report={'status':'bounded_engineering_integration_only','bbox':[S,W,N,E],'osm_snapshot_requested':OSM_DATE,'osm_before_scc':before,'osm_way_audit':dict(ga),'network':audit,'missing_elevation_reasons':dict(missing),'demand':dict(da),'timestamp':STAMP,'sample_n':len(selected),'seed':SEED,'model_sha256':model_hash,'versions':{'python':platform.python_version(),'numpy':np.__version__,'networkx':nx.__version__,'tifffile':tifffile.__version__},'limitations':['OSM road graph not turn-restriction or traffic calibrated; constant speed engineering mode only','DEM is bare earth, not measured road deck; bridge/tunnel-adjacent grades unknown, extreme slopes masked','Centroid OD and uniform modeled arrivals, selected downtown timestamp and sample not representative citywide demand','Two hypothetical chargers, no queue or real station claim','Flat counterfactual is same topology, not an independent second network','No empirical residual injection; learned support measured on fixed directed edges, not accuracy']}
        dump(out/'integration_report.json',report)
        dump(out/'manifest.json',{'sources':{p.name:digest(p) for p in sorted(cache.iterdir()) if p.is_file()},'outputs':{p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()},'model_sha256':model_hash,'source_script_sha256':digest(Path(__file__))})
        out.rename(final)
    print('Outputs:',final); print('STEP 19 PASS: bounded Chicago network, demand and engineering integration complete; scientific acceptance pending')

if __name__=='__main__': main()
