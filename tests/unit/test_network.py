import unittest
from pathlib import Path

import networkx as nx

from fleets.network import RoadNetwork


ROOT = Path(__file__).resolve().parents[2]

GRAPHML = (
    ROOT
    / "reference/ugv-benchmark-public/inputs/utp_graph.graphml"
)


class TestSyntheticRoadNetwork(unittest.TestCase):

    def setUp(self):
        graph = nx.MultiDiGraph()

        graph.add_node("A", x=0.0, y=0.0, elevation=10.0)
        graph.add_node("B", x=0.001, y=0.001, elevation=15.0)
        graph.add_node("C", x=0.002, y=0.002, elevation=20.0)

        graph.add_edge(
            "A", "B",
            key="long",
            length=100.0,
            maxspeed="36",
        )

        graph.add_edge(
            "A", "B",
            key="short",
            length=50.0,
            maxspeed="18",
            geometry="LINESTRING (0 0, 0.001 0.001)",
        )

        graph.add_edge(
            "B", "C",
            length=100.0,
        )

        self.network = RoadNetwork(
            graph,
            default_speed_kph=36.0,
        )

    def test_directed_shortest_path(self):
        self.assertEqual(
            self.network.shortest_path("A", "C"),
            ["A", "B", "C"],
        )

    def test_one_way_direction_is_preserved(self):
        with self.assertRaises(nx.NetworkXNoPath):
            self.network.shortest_path("B", "A")

    def test_parallel_edge_distance(self):
        self.assertEqual(
            self.network.edge_distance_m("A", "B"),
            50.0,
        )

    def test_route_distance(self):
        self.assertEqual(
            self.network.route_distance_m(["A", "B", "C"]),
            150.0,
        )

    def test_travel_time(self):
        self.assertAlmostEqual(
            self.network.edge_travel_time_s("A", "B"),
            10.0,
        )

        self.assertAlmostEqual(
            self.network.route_travel_time_s(["A", "B", "C"]),
            20.0,
        )

    def test_elevation_grade(self):
        self.assertAlmostEqual(
            self.network.edge_grade("A", "B"),
            0.1,
        )

    def test_missing_geometry_falls_back_to_nodes(self):
        geometry = self.network.edge_geometry("B", "C")

        self.assertEqual(len(geometry), 2)
        self.assertEqual(geometry[0], (0.001, 0.001))
        self.assertEqual(geometry[1], (0.002, 0.002))

    def test_nearest_node(self):
        self.assertEqual(
            self.network.nearest_node(0.0, 0.0),
            "A",
        )

    def test_route_geometry(self):
        geometry = self.network.route_geometry(["A", "B"])

        self.assertEqual(len(geometry), 2)
        self.assertEqual(geometry[0], (0.0, 0.0))
        self.assertEqual(geometry[-1], (0.001, 0.001))


class TestExistingUTPGraph(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not GRAPHML.is_file():
            raise FileNotFoundError(GRAPHML)

        cls.network = RoadNetwork.from_graphml(
            GRAPHML,
            default_speed_kph=22.0,
        )

    def test_graph_size(self):
        self.assertEqual(
            self.network.graph.number_of_nodes(), 474
        )
        self.assertEqual(
            self.network.graph.number_of_edges(), 1237
        )

    def test_directed_multigraph_preserved(self):
        self.assertTrue(self.network.graph.is_directed())
        self.assertTrue(self.network.graph.is_multigraph())

    def test_graph_has_no_elevation_data(self):
        self.assertFalse(self.network.has_elevation_data)

        u, v = next(iter(self.network.graph.edges()))

        self.assertIsNone(
            self.network.edge_grade(u, v)
        )

    def test_network_summary(self):
        summary = self.network.summary()

        self.assertEqual(summary["nodes"], 474)
        self.assertEqual(summary["edges"], 1237)
        self.assertTrue(summary["directed"])
        self.assertTrue(summary["multigraph"])


if __name__ == "__main__":
    unittest.main()


class TestSeparateRoutingObjectives(unittest.TestCase):

    def test_shortest_distance_and_time_can_differ(self):
        graph = nx.MultiDiGraph()

        for node, x in [
            ("A", 0.0), ("B", 0.001),
            ("C", 0.002), ("D", 0.001)
        ]:
            graph.add_node(node, x=x, y=0.0)

        graph.add_edge("A", "B", length=40, maxspeed="10")
        graph.add_edge("B", "C", length=40, maxspeed="10")

        graph.add_edge("A", "D", length=100, maxspeed="100")
        graph.add_edge("D", "C", length=100, maxspeed="100")

        network = RoadNetwork(graph)

        distance_path = network.shortest_path("A", "C")
        time_path = network.shortest_time_path("A", "C")

        self.assertEqual(distance_path, ["A", "B", "C"])
        self.assertEqual(time_path, ["A", "D", "C"])

        self.assertLess(
            network.route_travel_time_s(time_path),
            network.route_travel_time_s(distance_path)
        )
