"""Independent directed road-network implementation for Fleets."""

from pathlib import Path
from dataclasses import dataclass
from collections.abc import Hashable
import math
import re

import networkx as nx


@dataclass(frozen=True, slots=True)
class RoadSegment:
    """One selected directed edge; all attributes refer to the same edge."""

    source: Hashable
    target: Hashable
    edge_key: Hashable | None
    distance_m: float
    travel_time_s: float
    grade: float | None


class RoadNetwork:
    """Road network with explicit graph ownership and cached routing."""

    def __init__(self, graph, default_speed_kph=22.0):
        if not isinstance(graph, nx.Graph):
            raise TypeError("graph must be a NetworkX graph.")

        if not math.isfinite(float(default_speed_kph)) or default_speed_kph <= 0:
            raise ValueError("default_speed_kph must be positive.")

        self.graph = graph
        self.default_speed_kph = float(default_speed_kph)
        self._path_cache = {}

        self._validate_and_normalise()

    @classmethod
    def from_graphml(cls, path, default_speed_kph=22.0):
        """Load a GraphML network while preserving direction and parallel edges."""
        path = Path(path)

        if not path.is_file():
            raise FileNotFoundError(f"GraphML file not found: {path}")

        graph = nx.read_graphml(path, force_multigraph=True)

        return cls(graph, default_speed_kph=default_speed_kph)

    def _validate_and_normalise(self):
        if self.graph.number_of_nodes() < 2:
            raise ValueError("Road network needs at least two nodes.")

        if self.graph.number_of_edges() == 0:
            raise ValueError("Road network contains no edges.")

        # Normalise node coordinates and available elevation.
        for node, attrs in self.graph.nodes(data=True):
            for field in ("x", "y"):
                if field not in attrs:
                    raise ValueError(
                        f"Node {node} is missing coordinate {field}."
                    )

                value = float(attrs[field])

                if not math.isfinite(value):
                    raise ValueError(
                        f"Node {node} has invalid coordinate {field}."
                    )

                attrs[field] = value

            for field in ("elevation", "ele"):
                if field in attrs:
                    try:
                        attrs[field] = float(attrs[field])
                    except (TypeError, ValueError):
                        attrs.pop(field)

        # Validate edge lengths. GraphML frequently stores these as strings.
        if self.graph.is_multigraph():
            edges = self.graph.edges(keys=True, data=True)
            iterator = (
                (u, v, data) for u, v, _, data in edges
            )
        else:
            iterator = self.graph.edges(data=True)

        for u, v, attrs in iterator:
            try:
                length = float(attrs["length"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(
                    f"Edge {u} -> {v} has no valid length."
                )

            if not math.isfinite(length) or length <= 0:
                raise ValueError(
                    f"Edge {u} -> {v} has invalid length."
                )

            attrs["length"] = length

    @staticmethod
    def _haversine_m(point_a, point_b):
        """Distance between (latitude, longitude) points in metres."""
        lat1, lon1 = map(math.radians, point_a)
        lat2, lon2 = map(math.radians, point_b)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1) * math.cos(lat2)
            * math.sin(dlon / 2) ** 2
        )

        return 2 * 6371008.8 * math.asin(math.sqrt(a))

    def nearest_node(self, latitude, longitude):
        """Return the closest graph node to a geographic coordinate."""
        query = (float(latitude), float(longitude))

        if not all(math.isfinite(v) for v in query):
            raise ValueError("Coordinates must be finite.")

        return min(
            self.graph.nodes,
            key=lambda node: self._haversine_m(
                query,
                (
                    self.graph.nodes[node]["y"],
                    self.graph.nodes[node]["x"],
                ),
            ),
        )

    def _edge_records(self, u, v):
        data = self.graph.get_edge_data(u, v)

        if data is None:
            raise KeyError(f"Road edge {u} -> {v} does not exist.")

        if self.graph.is_multigraph():
            return list(data.values())

        return [data]

    def _best_edge(self, u, v, objective="distance"):
        """Select the best parallel edge for distance or travel time."""
        records = self._edge_records(u, v)

        if objective == "distance":
            return min(records, key=lambda attrs: attrs["length"])

        if objective == "time":
            return min(
                records,
                key=self._travel_time_for_attrs,
            )

        raise ValueError("objective must be distance or time")

    def shortest_path(self, source, target):
        """Find the minimum-distance directed path."""
        key = ("distance", source, target)

        if key not in self._path_cache:
            path = nx.shortest_path(
                self.graph,
                source=source,
                target=target,
                weight="length",
                method="dijkstra",
            )
            self._path_cache[key] = tuple(path)

        return list(self._path_cache[key])

    def shortest_time_path(self, source, target):
        """Find the minimum-travel-time directed path."""

        key = ("time", source, target)

        if key not in self._path_cache:

            def travel_time_weight(u, v, data):
                if self.graph.is_multigraph():
                    return min(
                        self._travel_time_for_attrs(attrs)
                        for attrs in data.values()
                    )

                return self._travel_time_for_attrs(data)

            path = nx.shortest_path(
                self.graph,
                source=source,
                target=target,
                weight=travel_time_weight,
                method="dijkstra",
            )

            self._path_cache[key] = tuple(path)

        return list(self._path_cache[key])

    def route_segments(self, source, target, *, objective="time"):
        """Resolve a path into consistent edge records for dispatch and motion.

        For equal edge weights, preserve the graph's stored edge order.
        Missing grade is represented by None, not silently converted to zero.
        Existing node-path APIs remain unchanged for legacy consumers.
        """
        if objective not in ("time", "distance"):
            raise ValueError("objective must be distance or time")
        path = (self.shortest_time_path(source, target) if objective == "time"
                else self.shortest_path(source, target))
        segments = []
        for u, v in zip(path[:-1], path[1:]):
            records = self.graph.get_edge_data(u, v)
            candidates = records.items() if self.graph.is_multigraph() else [(None, records)]
            key, attrs = min(candidates, key=lambda item: (
                self._travel_time_for_attrs(item[1]) if objective == "time"
                else item[1]["length"]
            ))
            distance = attrs["length"]
            start, end = self.graph.nodes[u], self.graph.nodes[v]
            z0 = start.get("elevation", start.get("ele"))
            z1 = end.get("elevation", end.get("ele"))
            grade = None
            if z0 is not None and z1 is not None and math.isfinite(z0) and math.isfinite(z1):
                grade = (z1 - z0) / distance
            segments.append(RoadSegment(u, v, key, distance,
                                        self._travel_time_for_attrs(attrs), grade))
        return tuple(segments)

    def edge_distance_m(self, u, v):
        return self._best_edge(u, v)["length"]

    def route_distance_m(self, path):
        """Total distance of a route in metres."""
        return math.fsum(
            self.edge_distance_m(u, v)
            for u, v in zip(path[:-1], path[1:])
        )

    def _speed_kph(self, value):
        """Parse a usable OSM maxspeed value, otherwise use default speed."""
        if isinstance(value, (list, tuple)):
            value = value[0] if value else None

        if value is None:
            return self.default_speed_kph

        text = str(value).strip().lower()

        match = re.search(r"\d+(?:\.\d+)?", text)

        if not match:
            return self.default_speed_kph

        speed = float(match.group())

        if "mph" in text:
            speed *= 1.609344

        if not math.isfinite(speed) or speed <= 0:
            return self.default_speed_kph

        return speed

    def _travel_time_for_attrs(self, attrs):
        speed = self._speed_kph(attrs.get("maxspeed"))
        return attrs["length"] / (speed / 3.6)

    def edge_travel_time_s(self, u, v):
        """Return the fastest parallel-edge travel time."""
        attrs = self._best_edge(u, v, objective="time")
        return self._travel_time_for_attrs(attrs)

    def route_travel_time_s(self, path):
        """Estimated travel time along a supplied route, in seconds."""
        return math.fsum(
            self.edge_travel_time_s(u, v)
            for u, v in zip(path[:-1], path[1:])
        )

    def edge_grade(self, u, v):
        """
        Return signed rise/run using node elevations.

        Returns None when elevation information is unavailable.
        """
        start = self.graph.nodes[u]
        end = self.graph.nodes[v]

        z_start = start.get("elevation", start.get("ele"))
        z_end = end.get("elevation", end.get("ele"))

        if z_start is None or z_end is None:
            return None

        length = self.edge_distance_m(u, v)

        return (z_end - z_start) / length

    @staticmethod
    def _parse_linestring(wkt):
        """Parse a standard 2D WKT LINESTRING into lon/lat pairs."""
        match = re.fullmatch(
            r"\s*LINESTRING(?:\s+Z)?\s*\((.*)\)\s*",
            str(wkt),
            flags=re.IGNORECASE,
        )

        if not match:
            raise ValueError("Unsupported road geometry WKT.")

        points = []

        for part in match.group(1).split(","):
            values = part.strip().split()

            if len(values) < 2:
                raise ValueError("Invalid coordinate in road geometry.")

            lon, lat = float(values[0]), float(values[1])

            if not math.isfinite(lon) or not math.isfinite(lat):
                raise ValueError("Non-finite road geometry coordinate.")

            points.append((lat, lon))

        if len(points) < 2:
            raise ValueError("Road geometry needs at least two points.")

        return points

    def edge_geometry(self, u, v):
        """Return edge geometry in travel order as (latitude, longitude)."""
        attrs = self._best_edge(u, v)

        start = (
            self.graph.nodes[u]["y"],
            self.graph.nodes[u]["x"],
        )
        end = (
            self.graph.nodes[v]["y"],
            self.graph.nodes[v]["x"],
        )

        geometry = attrs.get("geometry")

        if geometry is None:
            return [start, end]

        if hasattr(geometry, "coords"):
            points = [
                (float(lat), float(lon))
                for lon, lat, *rest in geometry.coords
            ]
        else:
            points = self._parse_linestring(geometry)

        forward_error = (
            self._haversine_m(start, points[0])
            + self._haversine_m(end, points[-1])
        )

        reverse_error = (
            self._haversine_m(start, points[-1])
            + self._haversine_m(end, points[0])
        )

        if reverse_error < forward_error:
            points.reverse()

        return points

    def route_geometry(self, path):
        """Combine edge geometries into one continuous route."""
        result = []

        for u, v in zip(path[:-1], path[1:]):
            segment = self.edge_geometry(u, v)

            if result and self._haversine_m(
                result[-1], segment[0]
            ) < 0.01:
                result.extend(segment[1:])
            else:
                result.extend(segment)

        return result

    def clear_cache(self):
        self._path_cache.clear()

    @property
    def has_elevation_data(self):
        return any(
            attrs.get("elevation", attrs.get("ele")) is not None
            for _, attrs in self.graph.nodes(data=True)
        )

    def summary(self):
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "directed": self.graph.is_directed(),
            "multigraph": self.graph.is_multigraph(),
            "weakly_connected_components": (
                nx.number_weakly_connected_components(self.graph)
                if self.graph.is_directed()
                else nx.number_connected_components(self.graph)
            ),
            "has_elevation_data": self.has_elevation_data,
            "default_speed_kph": self.default_speed_kph,
        }
