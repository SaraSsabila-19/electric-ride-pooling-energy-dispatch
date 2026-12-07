#!/usr/bin/env python3
"""STEP 13 engineering smoke campaign; no empirical or confirmatory claims."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import tempfile
import csv
import networkx as nx
import numpy
import scipy
from fleets.config import VehicleParams, ServiceParams, DispatchParams, EnergyParams, RunConfig
from fleets.vehicle import Vehicle
from fleets.state import FleetState
from fleets.network import RoadNetwork
from fleets.dispatch.insertion import RideRequest
from fleets.charging import ChargingStation, ChargingPolicy
from fleets.runner import run_simulation

ROOT = Path(__file__).resolve().parents[1]
POLICY = ChargingPolicy(250, .25, .8)
STATIONS = [ChargingStation('P', 36000, .9)]
OBJECTIVES = {'time_only': (0, 1, 0), 'time_ride': (0, 1, 1),
              'energy_weighted': (1, 1, 1), 'energy_only': (1, 0, 0)}


def config(objective):
    a, b, r = OBJECTIVES[objective]
    return RunConfig(seed=123, vehicle=VehicleParams(1500,75,4,.01,1.225,.29,2.2,.9,.7,30000,500,1.5,2,60000,.2),
        service=ServiceParams(100,3,100,2,3,'stay'),
        dispatch=DispatchParams(30,60,'hungarian',objective,a,b,r,0,100,600,6),
        energy=EnergyParams('physics','physics','none',0),
        network_path='synthetic:step13',demand_spec={'source':'synthetic:step13'})


def graph(hill=False):
    g=nx.DiGraph()
    for i, (n,z) in enumerate([('A',-30 if hill else 0),('B',0),('P',0),('D',0)]):
        g.add_node(n,x=i*.001,y=0,elevation=z)
    for u,v,d in [('A','P',300),('B','P',400),('P','D',200)]:
        g.add_edge(u,v,length=d,maxspeed=36)
        g.add_edge(v,u,length=d,maxspeed=36)
    return g


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def near(actual, expected, label):
    require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-7),f'{label}: {actual} != {expected}')


def run_case(name, objective, hill, initial, requests, horizon):
    c = config(objective)
    def execute():
        fleet=FleetState(c.seed,[Vehicle(vehicle_id=k,node=n,home_node=n,soc_wh=s,params=c.vehicle) for k,n,s in initial])
        return run_simulation(c,fleet,RoadNetwork(graph(hill)),requests,horizon_s=horizon,
                              stations=STATIONS,charging_policy=POLICY,trace=True)
    result=execute()
    require(result==execute(),f'{name}: non-reproducible result')
    s=result.summary
    near(s['initial_battery_wh']+s['battery_added_wh']-s['battery_net_depletion_wh'],s['final_battery_wh'],'SOC balance')
    near(s['moving_vehicle_seconds']+s['stationary_vehicle_seconds']+s['charging_vehicle_seconds'],len(initial)*horizon,'time balance')
    require(s['requests']==s['completed']+s['rejected']+s['onboard_at_end']+s['unpicked_at_end'],'request balance')
    near(s['battery_deficit_wh'],0,'battery deficit')
    require(s['vehicles_ever_below_reserve']==0 and s['stranded_vehicles']==0,'unexpected reserve breach or stranding')
    return {'case':name,'objective':objective,'hill':hill,'inputs':{'config':asdict(c), 'initial_vehicles':initial,
            'requests':[asdict(r) for r in requests], 'horizon_s':horizon,'network':nx.node_link_data(graph(hill)),
            'stations':[asdict(x) for x in STATIONS],'charging_policy':asdict(POLICY)},
            'summary':s,'events':result.events,'terminal_positions':result.terminal_positions,'exact_replay_passed':True}


def main():
    records=[]
    # Test an isolated passenger and known 200 m trip, with 2 s boarding.
    one=run_case('single','time_only',False,[('V','P',50000)],[RideRequest('r','P','D',0,True)],100)
    s=one['summary']
    require(s['completed']==1,'single completion'); near(s['vehicle_km'],.2,'single distance'); near(s['passenger_km'],.2,'single passenger distance')
    near(s['wait_s_picked']['mean'],2,'single wait'); near(s['ride_s_completed']['mean'],20,'single ride')
    # Independent flat-road physics calculation: total auxiliary covers horizon.
    p=config('time_only').vehicle
    traction=(p.c_rr*(p.mass_empty_kg+p.passenger_mass_kg)*9.80665+.5*p.rho_air*p.c_d*p.frontal_area_m2*10**2)*200/(p.eta_drive*3600)
    near(s['battery_net_depletion_wh'],traction+p.aux_power_w*100/3600,'analytic single energy')
    records.append(one)
    for consent in (True,False):
        rec=run_case('pool_consent' if consent else 'pool_no_consent','time_only',False,[('V','P',50000)],
                     [RideRequest('r','P','D',0,consent),RideRequest('s','P','D',0,True)],150)
        require(rec['summary']['completed']==2,'pool case completion')
        require(rec['summary']['pooled_completed']==(2 if consent else 0),'pool consent')
        near(rec['summary']['vehicle_km'],.2 if consent else .6,'pool vehicle distance')
        records.append(rec)
    charge=run_case('charge','time_only',False,[('V','P',15000)],[],4000)
    s=charge['summary']; require(s['completed_charge_sessions']==1,'charge completion'); near(s['battery_added_wh'],33000,'charge added'); near(s['grid_charging_wh'],33000/.9,'grid energy')
    records.append(charge)
    partial=run_case('charge_partial','time_only',False,[('V','P',15000)],[],10)
    s=partial['summary']; require(s['partial_charge_sessions']==1,'partial charge'); near(s['battery_added_wh'],90,'partial battery added'); near(s['grid_charging_wh'],100,'partial grid')
    records.append(partial)
    for hill in (False,True):
        for objective in OBJECTIVES:
            rec=run_case(('hill' if hill else 'flat')+'_'+objective,objective,hill,[('A','A',50000),('B','B',50000)],[RideRequest('r','P','D',0,True)],100)
            s=rec['summary']; require(s['completed']==1,'ranking completion')
            ass=[e['vehicle_id'] for e in rec['events'] if e['kind']=='assignment']
            expected='B' if hill and objective in ('energy_weighted','energy_only') else 'A'
            require(ass==[expected],f'expected {expected}, got {ass}')
            near(s['vehicle_km'],.6 if expected=='B' else .5,'ranking distance')
            near(s['wait_s_picked']['mean'],42 if expected=='B' else 32,'ranking wait')
            rec['assigned_vehicle']=expected; records.append(rec)
    lookup={r['case']:r['summary'] for r in records}
    require(lookup['hill_energy_weighted']['battery_net_depletion_wh'] < lookup['hill_time_ride']['battery_net_depletion_wh'],'hill ranking should save energy in constructed case')
    # Outputs are generated only after every assertion and deterministic replay succeeds.
    outbase=ROOT/'results'/'step13'; outbase.mkdir(parents=True,exist_ok=True)
    out=Path(tempfile.mkdtemp(prefix='smoke_',dir=outbase))
    source_files=sorted((ROOT/'src'/'fleets').rglob('*.py'))+[Path(__file__).resolve()]
    manifest={'engineering_only':True,'scenario_count':len(records),'exact_replays':len(records),
              'versions':{'python':platform.python_version(),'numpy':numpy.__version__,'scipy':scipy.__version__,'networkx':nx.__version__},
              'source_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}}
    def dump(path,value):
        path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    dump(out/'runs.json',records)
    fields=['case','objective','assigned_vehicle','requests','completed','rejected','pooled_completed','vehicle_km','battery_net_depletion_wh','grid_charging_wh','wait_mean_s','ride_mean_s','prediction_mae_wh','unaccounted_vehicle_seconds']
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
        for rec in records:
            s=rec['summary']; row={k:s.get(k,rec.get(k)) for k in fields}
            row.update(wait_mean_s=s['wait_s_picked']['mean'],ride_mean_s=s['ride_s_completed']['mean']); writer.writerow(row)
            print(f"{rec['case']:24s} completed={s['completed']} assigned={rec.get('assigned_vehicle','-')} battery_Wh={s['battery_net_depletion_wh']:.4f} grid_Wh={s['grid_charging_wh']:.4f}")
    manifest['output_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    dump(out/'manifest.json',manifest)
    print(f'STEP 13 PASS: {len(records)} scenarios, {len(records)} exact replays, all engineering checks passed')
    print(f'Outputs: {out}')

if __name__=='__main__':
    main()
