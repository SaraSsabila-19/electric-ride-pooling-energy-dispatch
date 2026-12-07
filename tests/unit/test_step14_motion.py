import math
import unittest
from dataclasses import replace
import networkx as nx
from fleets.motion import stop_to_stop, StopToStopNetwork
from fleets.runner import run_simulation
from fleets.network import RoadNetwork
from fleets.state import FleetState
from fleets.dispatch.insertion import RideRequest
from fleets.charging import ChargingPolicy, ChargingStation
from test_config import make_config
from test_vehicle import make_vehicle


class MotionTests(unittest.TestCase):
    def test_long_profile(self):
        p=stop_to_stop(100,10,2,2)
        self.assertEqual((p.accel_s,p.cruise_s,p.brake_s,p.duration_s),(5,5,5,15))
        self.assertAlmostEqual(sum(x.distance_m for x in p.slices()),100)

    def test_short_profile(self):
        p=stop_to_stop(10,10,2,2)
        self.assertEqual(p.cruise_s,0)
        self.assertAlmostEqual(p.peak_speed_mps,math.sqrt(20))
        self.assertAlmostEqual(sum(x.distance_m for x in p.slices()),10)

    def test_asymmetric_limits(self):
        p=stop_to_stop(100,10,1,2)
        self.assertEqual((p.accel_s,p.brake_s),(10,5))
        self.assertAlmostEqual(sum(x.distance_m for x in p.slices()),100)

    def test_slices_kinematics(self):
        p=stop_to_stop(123,9,1.2,2.1)
        xs=list(p.slices(max_step_s=.7))
        self.assertEqual(xs[0].speed_start_mps,0)
        self.assertEqual(xs[-1].speed_end_mps,0)
        for x,y in zip(xs,xs[1:]):
            self.assertAlmostEqual(x.speed_end_mps,y.speed_start_mps)
        for x in xs:
            self.assertLessEqual(x.duration_s,.7+1e-10)
            self.assertAlmostEqual(x.distance_m,x.duration_s*(x.speed_start_mps+x.speed_end_mps)/2)
        self.assertAlmostEqual(sum(x.duration_s for x in xs),p.duration_s)
        self.assertAlmostEqual(sum(x.distance_m for x in xs),123)

    def test_prefix_acceleration(self):
        p=stop_to_stop(100,10,2,2)
        self.assertAlmostEqual(sum(x.distance_m for x in p.slices(2)),4)

    def test_prefix_braking(self):
        p=stop_to_stop(100,10,2,2)
        self.assertAlmostEqual(sum(x.distance_m for x in p.slices(13)),96)

    def test_prefix_grid(self):
        p=stop_to_stop(100,10,2,2)
        full=list(p.slices()); cut=list(p.slices(3.3))
        self.assertEqual(full[:3],cut[:3])
        self.assertAlmostEqual(sum(x.duration_s for x in cut),3.3)

    def test_invalid(self):
        for args in [(0,10,2,2),(100,0,2,2),(100,10,-2,2),(100,10,2,float('nan'))]:
            with self.assertRaises(ValueError): stop_to_stop(*args)
        with self.assertRaises(ValueError): list(stop_to_stop(100,10,2,2).slices(99))

    def test_parallel_edges(self):
        g=nx.MultiDiGraph()
        g.add_node(0,x=0,y=0,elevation=0); g.add_node(1,x=1,y=0,elevation=2)
        g.add_edge(0,1,key='short',length=20,maxspeed=18)
        g.add_edge(0,1,key='fast',length=21,maxspeed=72)
        n=StopToStopNetwork(g,accel_mps2=2,brake_mps2=2)
        seg=n.route_segments(0,1)[0]
        self.assertAlmostEqual(n.profile_for(seg).duration_s,seg.travel_time_s)
        self.assertEqual(seg.edge_key,'fast')
        self.assertAlmostEqual(seg.grade,2/21)

    def case(self, *, horizon=100, regen=.7, dynamic=True, start=50000, wait=100, step=1., mismatch=False, regen_cap=100000):
        g=nx.DiGraph()
        for i in range(3): g.add_node(i,x=i*.001,y=0,elevation=0)
        for i in range(2):
            g.add_edge(i,i+1,length=100,maxspeed=36); g.add_edge(i+1,i,length=100,maxspeed=36)
        c=make_config()
        c=replace(c,vehicle=replace(c.vehicle,accel_max=2,brake_max=2,eta_regen=regen,regen_power_max_w=regen_cap),
            service=replace(c.service,max_wait_s=wait,max_ride_factor=10,max_extra_ride_s=100,board_dwell_s=2,alight_dwell_s=3),
            dispatch=replace(c.dispatch,algorithm='hungarian'))
        n=StopToStopNetwork(g,accel_mps2=1 if mismatch else 2,brake_mps2=2,max_step_s=step) if dynamic else RoadNetwork(g)
        fleet=FleetState(c.seed,[make_vehicle(node=0,home_node=0,soc_wh=start,params=c.vehicle)])
        r=run_simulation(c,fleet,n,[RideRequest('r',1,2,0,True)],horizon_s=horizon,
            stations=[ChargingStation(0,36000,.9)],charging_policy=ChargingPolicy(250,.25,.8),trace=True)
        s=r.summary
        self.assertAlmostEqual(s['unaccounted_vehicle_seconds'],0)
        self.assertAlmostEqual(s['initial_battery_wh']+s['battery_added_wh']-s['battery_net_depletion_wh'],s['final_battery_wh'])
        return r

    def test_dynamic_service_timing(self):
        s=self.case().summary
        self.assertEqual(s['completed'],1)
        self.assertAlmostEqual(s['wait_s_picked']['mean'],17)
        self.assertAlmostEqual(s['ride_s_completed']['mean'],15)
        self.assertAlmostEqual(s['vehicle_km'],.2)
        self.assertEqual(s['prediction_n'],2)
        self.assertTrue(s['motion_policy']['stop_at_every_node'])

    def test_dynamic_reject_wait(self):
        self.assertEqual(self.case(wait=14).summary['rejected'],1)
        self.assertEqual(self.case(wait=14,dynamic=False).summary['completed'],1)

    def test_dynamic_partial(self):
        r=self.case(horizon=2)
        self.assertAlmostEqual(r.summary['vehicle_km'],.004)
        self.assertAlmostEqual(r.terminal_positions[0]['fraction'],.04)
        self.assertEqual(r.summary['prediction_n'],0)

    def test_regen_effect(self):
        on=self.case().summary; off=self.case(regen=0).summary
        self.assertGreater(on['regen_before_soc_clipping_wh'],0)
        self.assertEqual(off['regen_before_soc_clipping_wh'],0)
        self.assertLess(on['battery_net_depletion_wh'],off['battery_net_depletion_wh'])
        self.assertAlmostEqual(off['battery_net_depletion_wh']-on['battery_net_depletion_wh'],on['regen_before_soc_clipping_wh'])

    def test_replay(self):
        self.assertEqual(self.case(),self.case())

    def test_mismatch(self):
        with self.assertRaisesRegex(ValueError,'must match'): self.case(mismatch=True)

    def test_legacy(self):
        s=self.case(dynamic=False).summary
        self.assertEqual(s['runner_model'],'node_event_constant_speed_v1')
        self.assertAlmostEqual(s['wait_s_picked']['mean'],12)
        self.assertNotIn('motion_policy',s)

    def test_regen_power_limit(self):
        s=self.case(regen_cap=100).summary
        self.assertGreater(s['regen_before_soc_clipping_wh'],0)
        self.assertLessEqual(s['regen_before_soc_clipping_wh'],100*10/3600+1e-10)
        self.assertLess(s['regen_before_soc_clipping_wh'],self.case().summary['regen_before_soc_clipping_wh'])

    def test_partial_braking(self):
        r=self.case(horizon=13)
        self.assertAlmostEqual(r.summary['vehicle_km'],.096)
        self.assertAlmostEqual(r.terminal_positions[0]['fraction'],.96)
        self.assertGreater(r.summary['regen_before_soc_clipping_wh'],0)
        self.assertEqual(r.summary['prediction_n'],0)

    def test_full_battery_ledger(self):
        s=self.case(start=60000).summary
        self.assertEqual(s['completed'],1)
        self.assertGreater(s['regen_before_soc_clipping_wh'],0)
        self.assertLess(s['final_battery_wh'],60000)

    def test_step_refinement(self):
        # This fixture has no active clipping/power limit; its phase work is
        # invariant under splitting constant-acceleration steps.
        a=self.case(step=1.).summary
        b=self.case(step=.25).summary
        self.assertAlmostEqual(a['battery_net_depletion_wh'],b['battery_net_depletion_wh'],places=7)
