import unittest
from dataclasses import replace
import networkx as nx
from fleets.network import RoadNetwork
from fleets.config import DispatchParams
from fleets.dispatch.objectives import InsertionDelta, score_insertion


class RoadSegmentTests(unittest.TestCase):
    def setUp(self):
        g = nx.MultiDiGraph()
        g.add_node('A', x=0, y=0, elevation=10)
        g.add_node('B', x=.001, y=0, elevation=20)
        g.add_node('C', x=.002, y=0)
        g.add_edge('A', 'B', key='short', length=50, maxspeed=10)
        g.add_edge('A', 'B', key='fast', length=100, maxspeed=60)
        g.add_edge('B', 'C', length=100, maxspeed=36)
        self.net = RoadNetwork(g)

    def test_fast_edge_consistency(self):
        a, b = self.net.route_segments('A', 'C')
        self.assertEqual(a.edge_key, 'fast')
        self.assertEqual(a.distance_m, 100)
        self.assertAlmostEqual(a.travel_time_s, 6)
        self.assertAlmostEqual(a.grade, .1)
        self.assertIsNone(b.grade)

    def test_short_edge_consistency(self):
        a, = self.net.route_segments('A', 'B', objective='distance')
        self.assertEqual(a.edge_key, 'short')
        self.assertEqual(a.distance_m, 50)
        self.assertAlmostEqual(a.travel_time_s, 18)
        self.assertAlmostEqual(a.grade, .2)

    def test_same_node(self):
        self.assertEqual(self.net.route_segments('A', 'A'), ())

    def test_unreachable(self):
        with self.assertRaises(nx.NetworkXNoPath):
            self.net.route_segments('C', 'A')


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        self.p = DispatchParams(30, 60, 'greedy', 'time_only', 0, 1, 0, 0, 100, 600, 6)
        self.d = InsertionDelta(60, 120, 50)

    def test_time_only(self):
        self.assertAlmostEqual(score_insertion(self.d, self.p), .1)
        self.assertEqual(score_insertion(self.d, self.p), score_insertion(replace(self.d, predicted_energy_wh=999), self.p))

    def test_ride_time(self):
        p = replace(self.p, objective='time_ride', beta_ride=2)
        self.assertAlmostEqual(score_insertion(self.d, p), .5)
        self.assertEqual(score_insertion(self.d, p), score_insertion(replace(self.d, predicted_energy_wh=999), p))

    def test_energy_weighted(self):
        p = replace(self.p, objective='energy_weighted', alpha=1, beta_ride=2)
        self.assertAlmostEqual(score_insertion(self.d, p), 1.0)

    def test_energy_only_signed(self):
        p = replace(self.p, objective='energy_only', beta=0, alpha=1)
        self.assertAlmostEqual(score_insertion(replace(self.d, predicted_energy_wh=-20), p), -.2)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            InsertionDelta(0, 0, float('nan'))
        for p in (replace(self.p, alpha=1), replace(self.p, gamma=1), replace(self.p, objective='placebo')):
            with self.assertRaises(ValueError):
                score_insertion(self.d, p)

    def test_rank_reversal(self):
        a = InsertionDelta(60, 30, 90)
        b = InsertionDelta(90, 30, 20)
        self.assertLess(score_insertion(a, self.p), score_insertion(b, self.p))
        p = replace(self.p, objective='energy_weighted', alpha=1)
        self.assertGreater(score_insertion(a, p), score_insertion(b, p))
