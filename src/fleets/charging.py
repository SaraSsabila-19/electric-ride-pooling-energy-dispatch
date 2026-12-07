"""Common reserve screening and simple node-based charging operations.

All energy quantities are battery-side Wh unless explicitly called grid Wh.
No ranking predictor or actual plant is used by the reserve policy.
"""
from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
import math
import networkx as nx

from fleets.dispatch.insertion import InsertionCandidate, RideRequest
from fleets.network import RoadNetwork, RoadSegment
from fleets.vehicle import Vehicle


def _number(name, value, *, positive=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return float(value)


def _fraction(name, value, *, positive=False):
    value = _number(name, value, positive=positive)
    if value > 1:
        raise ValueError(f'{name} must not exceed 1')
    return value


@dataclass(frozen=True, slots=True)
class ChargingStation:
    node: Hashable
    grid_power_w: float
    efficiency: float

    def __post_init__(self):
        if self.node is None or isinstance(self.node, bool):
            raise ValueError('invalid station node')
        hash(self.node)
        _number('grid_power_w', self.grid_power_w, positive=True)
        _fraction('efficiency', self.efficiency, positive=True)


@dataclass(frozen=True, slots=True)
class ChargingPolicy:
    """Explicit provisional inputs; no scientific defaults or queue model.

    Driving rate includes all moving battery loads. Dwell auxiliary energy
    is accounted separately. The rate is not yet an empirical upper bound.
    """
    driving_wh_per_km: float
    trigger_fraction: float
    target_fraction: float

    def __post_init__(self):
        _number('driving_wh_per_km', self.driving_wh_per_km, positive=True)
        _fraction('trigger_fraction', self.trigger_fraction)
        _fraction('target_fraction', self.target_fraction, positive=True)
        if self.target_fraction <= self.trigger_fraction:
            raise ValueError('charging target must exceed trigger')


@dataclass(frozen=True, slots=True)
class StationRoute:
    station: ChargingStation
    segments: tuple[RoadSegment, ...]
    energy_wh: float
    travel_time_s: float


@dataclass(frozen=True, slots=True)
class ReserveAssessment:
    reserve_wh: float
    service_energy_wh: float
    predicted_end_soc_wh: float
    station_route: StationRoute | None
    feasible: bool


class ReserveScreen:
    """A pure common filter: service plan plus reachable charging station.

    No regeneration credit, no dependence on candidate.delta or predicted
    energy. Use the same immutable policy and ordered stations in every arm.
    With nonnegative costs, the terminal reserve bound also protects every
    estimated prefix. Actual SOC safety requires plant/runner validation.
    """
    def __init__(self, network: RoadNetwork, stations, policy: ChargingPolicy):
        if not isinstance(network, RoadNetwork) or not isinstance(policy, ChargingPolicy):
            raise TypeError('network and policy must be validated objects')
        self.network = network
        self.policy = policy
        self.stations = tuple(stations)
        if not self.stations or any(not isinstance(s, ChargingStation) for s in self.stations):
            raise ValueError('at least one valid station is required')
        if len({s.node for s in self.stations}) != len(self.stations):
            raise ValueError('duplicate station nodes')
        if any(s.node not in network.graph for s in self.stations):
            raise ValueError('station node missing from network')

    def _reserve(self, vehicle):
        vehicle.validate_soc()
        if not math.isfinite(vehicle.soc_wh):
            raise ValueError('invalid vehicle SOC')
        if self.policy.trigger_fraction < vehicle.params.reserve_fraction:
            raise ValueError('charging trigger must not be below reserve')
        return vehicle.params.battery_wh * vehicle.params.reserve_fraction

    def _drive_energy(self, segments):
        return math.fsum(s.distance_m * self.policy.driving_wh_per_km / 1000 for s in segments)

    def reachable_station(self, vehicle: Vehicle, *, node: Hashable, soc_wh: float) -> StationRoute | None:
        """Fastest feasible empty-vehicle route, stable station order on ties."""
        reserve = self._reserve(vehicle)
        soc = _number('soc_wh', soc_wh)
        if soc > vehicle.params.battery_wh or node not in self.network.graph:
            raise ValueError('invalid projected vehicle state')
        if soc < reserve:
            return None
        choices = []
        for station in self.stations:
            try:
                segments = self.network.route_segments(node, station.node)
            except nx.NetworkXNoPath:
                continue
            energy = self._drive_energy(segments)
            if soc - energy >= reserve:
                choices.append(StationRoute(station, segments, energy,
                                           math.fsum(s.travel_time_s for s in segments)))
        return min(choices, key=lambda r: r.travel_time_s, default=None)

    def assess(self, vehicle: Vehicle, candidate: InsertionCandidate) -> ReserveAssessment:
        reserve = self._reserve(vehicle)
        evaluation = candidate.evaluation
        if not evaluation.feasible or tuple(t.stop for t in evaluation.stops) != candidate.plan:
            raise ValueError('reserve assessment requires a complete service-feasible plan')
        # Recalculate from time/distance records, never from ranking predictor.
        energy = math.fsum(self._drive_energy(t.segments) + vehicle.params.aux_power_w *
                           _number('dwell_s', t.departure_s - t.arrival_s) / 3600
                           for t in evaluation.stops)
        end_soc = vehicle.soc_wh - energy
        end_node = candidate.plan[-1].node if candidate.plan else vehicle.node
        route = (self.reachable_station(vehicle, node=end_node, soc_wh=end_soc)
                 if end_soc >= reserve else None)
        return ReserveAssessment(reserve, energy, end_soc, route, route is not None)

    def __call__(self, vehicle: Vehicle, request: RideRequest, candidate: InsertionCandidate) -> bool:
        return self.assess(vehicle, candidate).feasible

    def charging_route(self, vehicle: Vehicle) -> StationRoute | None:
        """Return a route only for idle, empty, uncommitted vehicles at trigger.

        None may mean not due OR no reserve-feasible station. Runner must log
        unreachable/stranded vehicles, not silently count them as charging.
        """
        self._reserve(vehicle)
        if (vehicle.status != 'idle' or vehicle.onboard_request_ids or vehicle.planned_stops
                or vehicle.soc_wh > vehicle.params.battery_wh * self.policy.trigger_fraction):
            return None
        return self.reachable_station(vehicle, node=vehicle.node, soc_wh=vehicle.soc_wh)


@dataclass(frozen=True, slots=True)
class ChargeSession:
    vehicle_id: Hashable
    station: ChargingStation
    start_s: float
    end_s: float
    initial_soc_wh: float
    target_soc_wh: float
    battery_added_wh: float
    grid_energy_wh: float
    loss_wh: float
    battery_capacity_wh: float


def begin_charge(vehicle: Vehicle, station: ChargingStation, *, now_s: float,
                 policy: ChargingPolicy) -> ChargeSession:
    """Start constant-power charging at a station; SOC credited at completion.

    The runner owns travel, arrival events, unique sessions and availability.
    No passengers, commitments, or movement permitted during a session.
    Charging auxiliary load is not separately modeled in this checkpoint.
    """
    now = _number('now_s', now_s)
    vehicle.validate_soc()
    if (vehicle.status != 'idle' or vehicle.node != station.node
            or vehicle.onboard_request_ids or vehicle.planned_stops):
        raise ValueError('charging requires idle empty vehicle at station')
    if policy.trigger_fraction < vehicle.params.reserve_fraction:
        raise ValueError('charging trigger must not be below reserve')
    target = vehicle.params.battery_wh * policy.target_fraction
    added = target - vehicle.soc_wh
    if added <= 0:
        raise ValueError('SOC already at or above charging target')
    grid = added / station.efficiency
    end = now + grid / station.grid_power_w * 3600
    if not math.isfinite(end) or end <= now or not math.isfinite(grid):
        raise ValueError('invalid charging duration or energy')
    session = ChargeSession(vehicle.vehicle_id, station, now, end, vehicle.soc_wh,
                            target, added, grid, grid-added, vehicle.params.battery_wh)
    vehicle.status = 'charging'
    return session


def finish_charge(vehicle: Vehicle, session: ChargeSession, *, now_s: float) -> ChargeSession:
    """Apply battery energy exactly once in the runner-owned active session.

    No partial charging or cancellation; runner must schedule completion and
    must not account idle/traction energy during the charging interval.
    """
    now = _number('now_s', now_s)
    if now < session.end_s:
        raise ValueError('charging not yet complete')
    if (vehicle.vehicle_id != session.vehicle_id or vehicle.node != session.station.node
            or vehicle.status != 'charging' or vehicle.onboard_request_ids or vehicle.planned_stops
            or vehicle.soc_wh != session.initial_soc_wh
            or vehicle.params.battery_wh != session.battery_capacity_wh):
        raise ValueError('stale or inconsistent charging session')
    if not 0 <= session.initial_soc_wh < session.target_soc_wh <= vehicle.params.battery_wh:
        raise ValueError('invalid session SOC bounds')
    vehicle.soc_wh = session.target_soc_wh
    vehicle.status = 'idle'
    return session
