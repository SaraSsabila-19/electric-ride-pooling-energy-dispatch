import unittest
from dataclasses import replace
import networkx as nx
from fleets.config import ServiceParams
from fleets.network import RoadNetwork
from fleets.vehicle import PassengerStop
from fleets.dispatch.insertion import (RideRequest, enumerate_insertions, evaluate_plan,
                                       physics_edge_predictor)
from fleets.energy.predictor import DistanceGradePredictor
from test_vehicle import make_vehicle, make_params


class InsertionTests(unittest.TestCase):
    def setUp(self):
        g = nx.DiGraph()
        for i in range(4):
            g.add_node(i, x=i*.001, y=0)
        for i in range(3):
            g.add_edge(i, i+1, length=100, maxspeed=36)
            g.add_edge(i+1, i, length=100, maxspeed=36)
        self.net = RoadNetwork(g)
        self.service = ServiceParams(100, 10, 100, 2, 3, 'stay')
        self.v = make_vehicle(node=0, home_node=0)
        self.r = RideRequest('new', 1, 3, 0, True)

    def kwargs(self, **changes):
        k = dict(network=self.net, service=self.service, requests={},
                 onboard_pickup_s={}, now_s=0,
                 edge_predictor=lambda v,s,n: s.distance_m*(n+1)/100)
        k.update(changes)
        return k

    def existing(self, *, consent=True, onboard=False, capacity=4):
        r = RideRequest('old', 0, 2, 0, consent)
        plan = [PassengerStop('old','dropoff',2)]
        if not onboard:
            plan.insert(0, PassengerStop('old','pickup',0))
        v = make_vehicle(node=0, home_node=0, params=make_params(capacity),
                         planned_stops=plan, onboard_request_ids=['old'] if onboard else [])
        return v, self.kwargs(requests={'old':r}, onboard_pickup_s={'old':0} if onboard else {})

    def test_idle_exact_accounting(self):
        c, = enumerate_insertions(self.v,self.r,**self.kwargs())
        self.assertAlmostEqual(c.delta.route_time_s,35)
        self.assertAlmostEqual(c.delta.passenger_ride_s,20)
        self.assertAlmostEqual(c.delta.predicted_energy_wh,5+500*5/3600)
        self.assertEqual(c.evaluation.distance_m,300)
        self.assertEqual(c.evaluation.stops[0].departure_s,12)
        self.assertEqual(self.v.planned_stops,[])
        self.assertEqual(self.v.soc_wh,50000)

    def test_all_six_order_preserving_insertions(self):
        v,k=self.existing()
        cs=enumerate_insertions(v,self.r,**k)
        self.assertEqual(len(cs),6)
        for c in cs:
            self.assertEqual(tuple(s for s in c.plan if s.request_id=='old'),tuple(v.planned_stops))
        self.assertEqual(len(v.planned_stops),2)

    def test_capacity_one_allows_sequential(self):
        v,k=self.existing(capacity=1)
        cs=enumerate_insertions(v,self.r,**k)
        self.assertEqual(len(cs),2)
        self.assertTrue(all(max(s.passengers_before for s in c.evaluation.stops)<=1 for c in cs))

    def test_nonpooling_old(self):
        v,k=self.existing(consent=False)
        self.assertEqual(len(enumerate_insertions(v,self.r,**k)),2)

    def test_nonpooling_new(self):
        v,k=self.existing()
        self.assertEqual(len(enumerate_insertions(v,replace(self.r,pooling_allowed=False),**k)),2)

    def test_wait_includes_boarding(self):
        self.assertEqual(enumerate_insertions(self.v,self.r,**self.kwargs(service=replace(self.service,max_wait_s=11))),())
        self.assertEqual(len(enumerate_insertions(self.v,self.r,**self.kwargs(service=replace(self.service,max_wait_s=12)))),1)

    def test_existing_onboard_past_time(self):
        v,k=self.existing(onboard=True)
        k.update(now_s=15,service=replace(self.service,max_extra_ride_s=16))
        cs=enumerate_insertions(v,self.r,**k)
        self.assertEqual(len(cs),1)
        self.assertEqual(cs[0].plan[0].request_id,'old')
        self.assertAlmostEqual(cs[0].delta.passenger_ride_s,20)

    def test_ride_factor_independent_of_extra(self):
        v,k=self.existing()
        k['service']=replace(self.service,max_ride_factor=1)
        cs=enumerate_insertions(v,self.r,**k)
        self.assertEqual(len(cs),2)

    def test_unreachable(self):
        self.net.graph.remove_edge(1,2)
        self.net.clear_cache()
        self.assertEqual(enumerate_insertions(self.v,self.r,**self.kwargs()),())

    def test_future_request(self):
        with self.assertRaises(ValueError):
            enumerate_insertions(self.v,replace(self.r,arrival_s=1),**self.kwargs())

    def test_duplicate_commitment(self):
        v,k=self.existing()
        with self.assertRaises(ValueError):
            enumerate_insertions(v,k['requests']['old'],**k)

    def test_invalid_onboard_time(self):
        v,k=self.existing(onboard=True)
        k['onboard_pickup_s']={}
        with self.assertRaises(ValueError):
            enumerate_insertions(v,self.r,**k)

    def test_bad_predictor_fails_loudly(self):
        with self.assertRaises(ValueError):
            enumerate_insertions(self.v,self.r,**self.kwargs(edge_predictor=lambda *a:float('nan')))

    def test_energy_changes_not_service_feasibility(self):
        v,k=self.existing()
        a=enumerate_insertions(v,self.r,**k)
        k['edge_predictor']=lambda *a:-10
        b=enumerate_insertions(v,self.r,**k)
        self.assertEqual([c.plan for c in a],[c.plan for c in b])
        self.assertNotEqual([c.delta for c in a],[c.delta for c in b])

    def test_physics_predictor_adapter(self):
        p=DistanceGradePredictor(reference_speed_mps=10)
        c,=enumerate_insertions(self.v,self.r,**self.kwargs(edge_predictor=physics_edge_predictor(p)))
        self.assertGreater(c.delta.predicted_energy_wh,0)
        self.assertEqual(self.v.soc_wh,50000)

    def test_same_node_trip(self):
        c,=enumerate_insertions(self.v,replace(self.r,pickup_node=0,dropoff_node=0),**self.kwargs())
        self.assertEqual(c.delta.passenger_ride_s,0)
        self.assertEqual(c.delta.route_time_s,5)
        self.assertAlmostEqual(c.delta.predicted_energy_wh,500*5/3600)

    def test_existing_wait_is_protected(self):
        v,k=self.existing()
        k.update(now_s=15,service=replace(self.service,max_wait_s=20))
        cs=enumerate_insertions(v,replace(self.r,arrival_s=15),**k)
        self.assertTrue(cs)
        self.assertTrue(all(c.plan[0].request_id=='old' for c in cs))

    def test_pooled_passenger_time_includes_intervening_dwell(self):
        v,k=self.existing()
        cs=enumerate_insertions(v,self.r,**k)
        c=next(c for c in cs if [(s.request_id,s.kind) for s in c.plan]==[
            ('old','pickup'),('new','pickup'),('old','dropoff'),('new','dropoff')])
        # Old rides 22 s, new 23 s; baseline old rides 20 s.
        self.assertAlmostEqual(c.evaluation.passenger_ride_s,45)
        self.assertAlmostEqual(c.delta.passenger_ride_s,25)
        self.assertAlmostEqual(c.delta.route_time_s,15)

    def test_score_insertion_compatibility(self):
        from fleets.config import DispatchParams
        from fleets.dispatch.objectives import score_insertion
        c,=enumerate_insertions(self.v,self.r,**self.kwargs())
        p=DispatchParams(30,60,'greedy','time_only',0,1,0,0,100,100,6)
        self.assertAlmostEqual(score_insertion(c.delta,p),.35)

    def test_unreachable_existing_baseline_is_not_silently_used(self):
        v,k=self.existing()
        self.net.graph.remove_edge(1,2)
        self.net.clear_cache()
        with self.assertRaisesRegex(ValueError,'existing plan is unreachable'):
            enumerate_insertions(v,self.r,**k)
