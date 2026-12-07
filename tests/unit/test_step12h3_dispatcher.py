import unittest
from dataclasses import replace
import networkx as nx
from fleets.config import DispatchParams, ServiceParams
from fleets.network import RoadNetwork
from fleets.vehicle import PassengerStop
from fleets.dispatch.insertion import RideRequest
from fleets.dispatch.dispatcher import propose_round, apply_round
from test_vehicle import make_vehicle


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        g = nx.DiGraph()
        for i in range(4):
            g.add_node(i, x=i*.001, y=0)
        for i in range(3):
            g.add_edge(i, i+1, length=100, maxspeed=36)
            g.add_edge(i+1, i, length=100, maxspeed=36)
        self.net = RoadNetwork(g)
        self.v = [make_vehicle(vehicle_id='a', node=0), make_vehicle(vehicle_id='b', node=3)]
        self.r = [RideRequest('x', 0, 1, 0, True), RideRequest('y', 3, 2, 0, True)]
        self.params = DispatchParams(30, 60, 'hungarian', 'time_only', 0, 1, 0, 0, 100, 100, 6)

    def propose(self, **changes):
        kwargs = dict(vehicles=self.v, pending=self.r, available_vehicle_ids=['a','b'],
                      requests={}, onboard_pickup_s={}, network=self.net,
                      service=ServiceParams(100,10,100,2,3,'stay'), dispatch=self.params,
                      now_s=0, edge_predictor=lambda v,s,n:s.distance_m/100,
                      tie_seed=42)
        kwargs.update(changes)
        return propose_round(**kwargs)

    def test_optimal_pairs(self):
        p = self.propose()
        self.assertEqual({(a.vehicle_id,a.request.request_id) for a in p.assignments}, {('a','x'),('b','y')})
        self.assertEqual((p.feasible_pairs,p.feasible_insertions,p.maximum_matches),(4,4,2))
        self.assertEqual(p.unmatched_request_ids,())

    def test_propose_does_not_mutate(self):
        self.propose()
        self.assertTrue(all(v.planned_stops==[] and v.soc_wh==50000 for v in self.v))

    def test_commit_only_plans(self):
        p=self.propose()
        apply_round(self.v,p,now_s=0)
        self.assertEqual([v.planned_stops[0].request_id for v in self.v],['x','y'])
        self.assertTrue(all(v.status=='idle' and v.soc_wh==50000 for v in self.v))

    def test_stale_proposal_atomic(self):
        p=self.propose()
        self.v[1].soc_wh-=1
        with self.assertRaisesRegex(ValueError,'stale'):
            apply_round(self.v,p,now_s=0)
        self.assertEqual(self.v[0].planned_stops,[])

    def test_stale_clock(self):
        with self.assertRaisesRegex(ValueError,'stale'):
            apply_round(self.v,self.propose(),now_s=1)

    def test_replay_rejected(self):
        p=self.propose()
        apply_round(self.v,p,now_s=0)
        with self.assertRaisesRegex(ValueError,'stale'):
            apply_round(self.v,p,now_s=0)

    def test_unavailable(self):
        p=self.propose(available_vehicle_ids=['b'])
        self.assertEqual([a.vehicle_id for a in p.assignments],['b'])
        self.assertEqual(p.unmatched_request_ids,('x',))

    def test_empty_rounds(self):
        self.assertEqual(self.propose(available_vehicle_ids=[]).unmatched_request_ids,('x','y'))
        self.assertEqual(self.propose(pending=[]).assignments,())
        self.assertEqual(self.propose(vehicles=[],available_vehicle_ids=[]).maximum_matches,0)

    def test_filter_rejection(self):
        p=self.propose(common_filter=lambda v,r,c:False)
        self.assertEqual(p.assignments,())
        self.assertEqual(p.feasible_pairs,0)

    def test_filter_type(self):
        with self.assertRaises(TypeError):
            self.propose(common_filter=lambda *a:1)

    def test_greedy_cardinality_diagnostic(self):
        filt=lambda v,r,c:not (v.vehicle_id=='b' and r.request_id=='y')
        # a-x and b-y originally cheapest, but b-y forbidden; a-x greedy first.
        # Force b-x to be expensive and a-y expensive, so greedy cannot recover.
        greedy=self.propose(dispatch=replace(self.params,algorithm='greedy'),common_filter=filt)
        hungarian=self.propose(common_filter=filt)
        self.assertEqual(len(greedy.assignments),1)
        self.assertEqual(greedy.maximum_matches,2)
        self.assertEqual(len(hungarian.assignments),2)

    def test_energy_reversal_same_feasible_pairs(self):
        r=[self.r[0]]
        time=self.propose(pending=r)
        energy=self.propose(pending=r,dispatch=replace(self.params,objective='energy_only',alpha=1,beta=0),
                            edge_predictor=lambda v,s,n:100 if v.vehicle_id=='a' else 1)
        self.assertEqual(time.assignments[0].vehicle_id,'a')
        self.assertEqual(energy.assignments[0].vehicle_id,'b')
        self.assertEqual(time.feasible_pairs,energy.feasible_pairs)

    def test_seeded_ties(self):
        self.v[1].node=0
        choices=[self.propose(pending=self.r[:1],tie_seed=i).assignments[0].vehicle_id for i in range(20)]
        self.assertEqual(set(choices),{'a','b'})
        self.assertEqual(self.propose(),self.propose())

    def test_duplicate_pending(self):
        with self.assertRaisesRegex(ValueError,'duplicate pending'):
            self.propose(pending=[self.r[0],self.r[0]])

    def test_duplicate_fleet(self):
        with self.assertRaisesRegex(ValueError,'duplicate fleet'):
            self.propose(vehicles=[self.v[0],self.v[0]])

    def test_unknown_availability(self):
        with self.assertRaisesRegex(ValueError,'available'):
            self.propose(available_vehicle_ids=['c'])

    def test_duplicate_commitment_unavailable_vehicle(self):
        self.v[1].set_stop_plan([PassengerStop('x','pickup',0),PassengerStop('x','dropoff',1)])
        with self.assertRaisesRegex(ValueError,'already committed'):
            self.propose(available_vehicle_ids=['a'])

    def test_existing_commitment_preserved(self):
        old=RideRequest('old',0,2,0,True)
        self.v[0].set_stop_plan([PassengerStop('old','pickup',0),PassengerStop('old','dropoff',2)])
        baseline=tuple(self.v[0].planned_stops)
        p=self.propose(available_vehicle_ids=['a'],pending=self.r[:1],requests={'old':old})
        self.assertEqual(len(p.assignments),1)
        apply_round(self.v,p,now_s=0)
        self.assertEqual(tuple(s for s in self.v[0].planned_stops if s.request_id=='old'),baseline)

    def test_future_pending(self):
        with self.assertRaisesRegex(ValueError,'future'):
            self.propose(pending=[replace(self.r[0],arrival_s=1)])

    def test_invalid_seed_algorithm_objective(self):
        for changes in ({'tie_seed':-1},{'dispatch':replace(self.params,algorithm='random')},
                        {'dispatch':replace(self.params,objective='random_placebo')}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.propose(**changes)
