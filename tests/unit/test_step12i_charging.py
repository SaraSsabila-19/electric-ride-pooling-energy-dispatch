import unittest
from dataclasses import replace
import networkx as nx
from fleets.charging import (ChargingPolicy, ChargingStation, ReserveScreen,
                             begin_charge, finish_charge)
from fleets.config import ServiceParams, DispatchParams
from fleets.dispatch.insertion import RideRequest, enumerate_insertions
from fleets.dispatch.dispatcher import propose_round
from fleets.network import RoadNetwork
from fleets.vehicle import PassengerStop
from test_vehicle import make_vehicle


class ChargingTests(unittest.TestCase):
    def setUp(self):
        g = nx.DiGraph()
        for i in range(5):
            g.add_node(i, x=.001*i, y=0)
        for i in range(3):
            g.add_edge(i,i+1,length=1000,maxspeed=36)
            g.add_edge(i+1,i,length=1000,maxspeed=36)
        self.net = RoadNetwork(g)
        self.station = ChargingStation(0, 10000, .8)
        self.policy = ChargingPolicy(200,.3,.8)
        self.screen = ReserveScreen(self.net,[self.station],self.policy)
        self.v = make_vehicle(node=0, soc_wh=13000)
        self.r = RideRequest('r',0,2,0,True)
        self.service = ServiceParams(1000,2,1000,0,0,'stay')

    def candidate(self, prediction=0, service=None):
        return enumerate_insertions(self.v,self.r,network=self.net,
            service=service or self.service, requests={},onboard_pickup_s={},
            now_s=0, edge_predictor=lambda *a: prediction)[0]

    def test_service_and_return_energy(self):
        a=self.screen.assess(self.v,self.candidate())
        self.assertEqual(a.service_energy_wh,400)
        self.assertEqual(a.predicted_end_soc_wh,12600)
        self.assertEqual(a.reserve_wh,12000)
        self.assertEqual(a.station_route.energy_wh,400)
        self.assertTrue(a.feasible)

    def test_exact_reserve_boundary(self):
        self.v.soc_wh=12800
        self.assertTrue(self.screen.assess(self.v,self.candidate()).feasible)
        self.v.soc_wh-=.01
        self.assertFalse(self.screen.assess(self.v,self.candidate()).feasible)

    def test_no_regen_or_ranking_prediction_credit(self):
        self.v.soc_wh=12500
        a=self.screen.assess(self.v,self.candidate(-100000))
        b=self.screen.assess(self.v,self.candidate(100000))
        self.assertEqual(a,b)
        self.assertFalse(a.feasible)

    def test_dwell_energy(self):
        a=self.screen.assess(self.v,self.candidate(service=replace(self.service,board_dwell_s=36,alight_dwell_s=36)))
        self.assertEqual(a.service_energy_wh,410)

    def test_no_mutation(self):
        before=(self.v.soc_wh,self.v.node,self.v.status,list(self.v.planned_stops))
        self.screen.assess(self.v,self.candidate())
        self.assertEqual(before,(self.v.soc_wh,self.v.node,self.v.status,self.v.planned_stops))

    def test_unreachable_station(self):
        screen=ReserveScreen(self.net,[ChargingStation(4,10000,1)],self.policy)
        self.assertFalse(screen.assess(self.v,self.candidate()).feasible)

    def test_station_at_current_node(self):
        route=self.screen.reachable_station(self.v,node=0,soc_wh=12000)
        self.assertEqual((route.energy_wh,route.travel_time_s,route.segments),(0,0,()))

    def test_below_reserve(self):
        self.v.soc_wh=11999
        self.assertIsNone(self.screen.charging_route(self.v))
        self.assertFalse(self.screen.assess(self.v,self.candidate()).feasible)

    def test_station_choice(self):
        screen=ReserveScreen(self.net,[self.station,ChargingStation(3,20000,1)],self.policy)
        route=screen.reachable_station(self.v,node=2,soc_wh=12200)
        self.assertEqual(route.station.node,3)

    def test_charging_trigger(self):
        self.assertIsNotNone(self.screen.charging_route(self.v))
        self.v.soc_wh=18001
        self.assertIsNone(self.screen.charging_route(self.v))
        self.v.soc_wh=18000
        self.assertIsNotNone(self.screen.charging_route(self.v))

    def test_commitments_prevent_charging(self):
        self.v.set_stop_plan([PassengerStop('r','pickup',0),PassengerStop('r','dropoff',2)])
        self.assertIsNone(self.screen.charging_route(self.v))
        with self.assertRaises(ValueError):
            begin_charge(self.v,self.station,now_s=0,policy=self.policy)

    def test_charging_energy_balance_and_duration(self):
        session=begin_charge(self.v,self.station,now_s=100,policy=self.policy)
        self.assertEqual(self.v.status,'charging')
        self.assertEqual(self.v.soc_wh,13000)
        self.assertEqual(session.battery_added_wh,35000)
        self.assertEqual(session.grid_energy_wh,43750)
        self.assertEqual(session.loss_wh,8750)
        self.assertEqual(session.end_s,15850)
        self.assertEqual(finish_charge(self.v,session,now_s=session.end_s),session)
        self.assertEqual((self.v.soc_wh,self.v.status),(48000,'idle'))

    def test_early_finish_and_replay(self):
        s=begin_charge(self.v,self.station,now_s=0,policy=self.policy)
        with self.assertRaises(ValueError):
            finish_charge(self.v,s,now_s=s.end_s-1)
        self.assertEqual(self.v.soc_wh,13000)
        finish_charge(self.v,s,now_s=s.end_s)
        with self.assertRaises(ValueError):
            finish_charge(self.v,s,now_s=s.end_s)

    def test_changed_soc_or_node_blocks_finish(self):
        s=begin_charge(self.v,self.station,now_s=0,policy=self.policy)
        self.v.soc_wh-=1
        with self.assertRaises(ValueError):
            finish_charge(self.v,s,now_s=s.end_s)
        self.v.soc_wh+=1
        self.v.node=1
        with self.assertRaises(ValueError):
            finish_charge(self.v,s,now_s=s.end_s)

    def test_not_at_station_or_already_charging(self):
        self.v.node=1
        with self.assertRaises(ValueError):
            begin_charge(self.v,self.station,now_s=0,policy=self.policy)
        self.v.node=0
        begin_charge(self.v,self.station,now_s=0,policy=self.policy)
        with self.assertRaises(ValueError):
            begin_charge(self.v,self.station,now_s=0,policy=self.policy)

    def test_target_already_reached(self):
        self.v.soc_wh=48000
        with self.assertRaises(ValueError):
            begin_charge(self.v,self.station,now_s=0,policy=self.policy)
        self.assertEqual(self.v.status,'idle')

    def test_invalid_policy(self):
        for args in [(0,.3,.8),(200,.8,.8),(200,.3,1.1),(float('nan'),.3,.8),(200,-.1,.8)]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                ChargingPolicy(*args)
        screen=ReserveScreen(self.net,[self.station],ChargingPolicy(200,.1,.8))
        with self.assertRaises(ValueError):
            screen.charging_route(self.v)

    def test_invalid_station(self):
        for args in [(0,0,1),(0,10000,0),(0,10000,1.1),(0,float('inf'),1)]:
            with self.subTest(args=args),self.assertRaises(ValueError):
                ChargingStation(*args)
        for stations in [[],[self.station,self.station],[ChargingStation(99,10000,1)]]:
            with self.assertRaises(ValueError):
                ReserveScreen(self.net,stations,self.policy)

    def test_dispatch_common_filter(self):
        self.v.soc_wh=12500
        other=make_vehicle(vehicle_id='other',node=0,soc_wh=13000)
        args=dict(vehicles=[self.v,other],pending=[self.r],available_vehicle_ids=[self.v.vehicle_id,other.vehicle_id],
                  requests={},onboard_pickup_s={},network=self.net,service=self.service,now_s=0,
                  tie_seed=42,common_filter=self.screen)
        d=DispatchParams(30,60,'hungarian','time_only',0,1,0,0,100,100,6)
        a=propose_round(**args,dispatch=d,edge_predictor=lambda *a:1)
        b=propose_round(**args,dispatch=replace(d,objective='energy_only',alpha=1,beta=0),
                        edge_predictor=lambda v,*a: -1000 if v is self.v else 1000)
        self.assertEqual((a.feasible_pairs,b.feasible_pairs),(1,1))
        self.assertEqual(a.assignments[0].vehicle_id,'other')
        self.assertEqual(b.assignments[0].vehicle_id,'other')

    def test_no_eligible_station_does_not_mutate(self):
        self.v.node=4
        self.assertIsNone(self.screen.charging_route(self.v))
        self.assertEqual(self.v.status,'idle')
