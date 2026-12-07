import unittest
from dataclasses import replace
import math
import networkx as nx
from fleets.energy.information import InformationPolicy, build_information_predictor, edge_standard_error
from fleets.energy.plant import EnergyPlant
from fleets.network import RoadNetwork, RoadSegment
from fleets.motion import StopToStopNetwork
from fleets.state import FleetState
from fleets.vehicle import Vehicle
from fleets.runner import run_simulation
from fleets.dispatch.insertion import RideRequest
from fleets.charging import ChargingPolicy, ChargingStation
from test_config import make_config
from test_vehicle import make_vehicle


def setup(dynamic=False, hill=True, objective='energy_weighted', seed=123):
    c=make_config()
    c=replace(c,seed=seed,dispatch=replace(c.dispatch,algorithm='hungarian',objective=objective,
        alpha=1 if objective=='energy_weighted' else 0,beta=1,beta_ride=1),
        service=replace(c.service,board_dwell_s=2,alight_dwell_s=3,max_wait_s=100,max_ride_factor=3,max_extra_ride_s=100))
    g=nx.DiGraph()
    for i,(n,z) in enumerate([('A',-30 if hill else 0),('B',0),('P',0),('D',0)]):
        g.add_node(n,x=i*.001,y=0,elevation=z)
    for a,b,d in [('A','P',300),('B','P',400),('P','D',200)]:
        g.add_edge(a,b,length=d,maxspeed=36);g.add_edge(b,a,length=d,maxspeed=36)
    n=StopToStopNetwork(g,accel_mps2=c.vehicle.accel_max,brake_mps2=c.vehicle.brake_max) if dynamic else RoadNetwork(g)
    return c,n


def run(policy, *, dynamic=False, objective='energy_weighted', hill=True, seed=123):
    c,n=setup(dynamic,hill,objective,seed)
    fleet=FleetState(c.seed,[Vehicle(k,k,k,50000,c.vehicle) for k in ('A','B')])
    return run_simulation(c,fleet,n,[RideRequest('r','P','D',0,True)],horizon_s=150,
        stations=[ChargingStation('P',36000,.9)],charging_policy=ChargingPolicy(250,.25,.8),
        trace=True,information_policy=policy)


class InformationTests(unittest.TestCase):
    def test_invalid_policy(self):
        for args in [('unknown',0),('oracle',1),('physics',1),('degraded_oracle',-1),('degraded_oracle',float('nan')),('degraded_oracle',True)]:
            with self.subTest(args=args), self.assertRaises(ValueError): InformationPolicy(*args)

    def test_oracle_static_matches_plant(self):
        c,n=setup(); v=Vehicle('v','A','A',50000,c.vehicle)
        s=n.route_segments('A','P')[0]
        x=EnergyPlant().calculate_segment(v,distance_m=s.distance_m,duration_s=s.travel_time_s,speed_start_mps=10,speed_end_mps=10,grade=s.grade)
        self.assertAlmostEqual(build_information_predictor(c,n,InformationPolicy('oracle'))(v,s,0),x.net_battery_energy_wh)

    def test_hypothetical_load_and_purity(self):
        c,n=setup(True); v=Vehicle('v','A','A',50000,c.vehicle)
        s=n.route_segments('A','P')[0]; p=build_information_predictor(c,n,InformationPolicy('oracle'))
        self.assertGreater(p(v,s,3),p(v,s,0));self.assertEqual((v.soc_wh,v.node,v.onboard_request_ids,v.planned_stops),(50000,'A',[],[]))
        for load in (-1,5,True):
            with self.assertRaises(ValueError): p(v,s,load)

    def test_clipping_not_oracle_target(self):
        c,n=setup(); s=n.route_segments('P','A')[0]
        p=build_information_predictor(c,n,InformationPolicy('oracle'))
        v=Vehicle('v','P','P',c.vehicle.battery_wh,c.vehicle)
        self.assertLess(p(v,s,0),0)
        v.soc_wh=10000
        self.assertLess(p(v,s,0),0)
        self.assertEqual(p(v,s,0),p(Vehicle('u','P','P',60000,c.vehicle),s,0))

    def test_stable_error_keys(self):
        c,n=setup(); s=n.route_segments('A','P')[0]; z=edge_standard_error(123,s,0)
        self.assertEqual(z,edge_standard_error(123,s,0))
        self.assertNotEqual(z,edge_standard_error(124,s,0))
        self.assertNotEqual(z,edge_standard_error(123,s,1))
        self.assertNotEqual(z,edge_standard_error(123,replace(s,source='P',target='A'),0))
        self.assertNotEqual(z,edge_standard_error(123,replace(s,edge_key=0),0))
        self.assertNotEqual(edge_standard_error(123,replace(s,edge_key=0),0),edge_standard_error(123,replace(s,edge_key='0'),0))

    def test_error_scale(self):
        c,n=setup(); s=n.route_segments('A','P')[0];v=Vehicle('v','A','A',50000,c.vehicle)
        def p(mode,sigma=0):return build_information_predictor(c,n,InformationPolicy(mode,sigma))(v,s,2)
        a=p('oracle'); self.assertEqual(a,p('degraded_oracle'))
        self.assertAlmostEqual(p('degraded_oracle',100)-a,100*s.distance_m/1000*edge_standard_error(c.seed,s,2))
        self.assertAlmostEqual(p('degraded_oracle',200)-a,2*(p('degraded_oracle',100)-a))

    def test_error_no_global_rng(self):
        import random
        c,n=setup(); s=n.route_segments('A','P')[0]; before=random.getstate()
        edge_standard_error(c.seed,s,0); self.assertEqual(before,random.getstate())

    def test_oracle_both_motion_modes(self):
        for dynamic in (False,True):
            with self.subTest(dynamic=dynamic):
                r=run(InformationPolicy('oracle'),dynamic=dynamic)
                self.assertEqual(r.summary['completed'],1); self.assertEqual(r.summary['prediction_n'],2)
                self.assertAlmostEqual(r.summary['prediction_mae_wh'],0,places=8)
                self.assertAlmostEqual(r.summary['prediction_rmse_wh'],0,places=8)
                self.assertEqual([e['vehicle_id'] for e in r.events if e['kind']=='assignment'],['B'])

    def test_zero_error_same_physical_output(self):
        a=run(InformationPolicy('oracle'),dynamic=True); b=run(InformationPolicy('degraded_oracle'),dynamic=True)
        self.assertEqual(a.events,b.events)
        self.assertEqual({k:v for k,v in a.summary.items() if not k.startswith('information_')},{k:v for k,v in b.summary.items() if not k.startswith('information_')})
        self.assertNotEqual(a.summary['information_fingerprint'],b.summary['information_fingerprint'])

    def test_time_control_unchanged_by_error(self):
        a=run(InformationPolicy('oracle'),objective='time_ride'); b=run(InformationPolicy('degraded_oracle',1000),objective='time_ride')
        self.assertEqual(a.events,b.events)
        for k in ('completed','battery_net_depletion_wh','vehicle_km','wait_s_picked','ride_s_completed','dispatch_feasible_pairs'):
            self.assertEqual(a.summary[k],b.summary[k])
        self.assertGreater(b.summary['prediction_mae_wh'],0)

    def test_error_replay_and_fingerprint(self):
        a=run(InformationPolicy('degraded_oracle',100),dynamic=True)
        self.assertEqual(a,run(InformationPolicy('degraded_oracle',100),dynamic=True))
        b=run(InformationPolicy('degraded_oracle',200),dynamic=True)
        self.assertNotEqual(a.summary['information_fingerprint'],b.summary['information_fingerprint'])

    def test_physics_backward_compatible(self):
        a=run(None);b=run(InformationPolicy())
        self.assertEqual(a.events,b.events)
        self.assertEqual(a.summary,{k:v for k,v in b.summary.items() if not k.startswith('information_')})

    def test_no_empirical_residual_oracle(self):
        c,n=setup();c=replace(c,energy=replace(c.energy,error_model='empirical',error_scale=1))
        with self.assertRaises(ValueError): build_information_predictor(c,n,InformationPolicy('oracle'))

    def test_energy_ranking_changes_under_error(self):
        a=run(InformationPolicy('oracle'))
        # A deliberately extreme error field must reverse at least one seed's choice.
        changes=[]
        for seed in range(8):
            b=run(InformationPolicy('degraded_oracle',10000),seed=seed)
            changes.append([e['vehicle_id'] for e in b.events if e['kind']=='assignment']==['A'])
            self.assertEqual(b.summary['completed'],1)
            self.assertEqual(b.summary['dispatch_feasible_pairs'],a.summary['dispatch_feasible_pairs'])
        self.assertTrue(any(changes))
