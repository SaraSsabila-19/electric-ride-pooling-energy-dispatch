"""Node-based, non-mutating pickup/dropoff insertion and service evaluation.

Timing conventions are provisional implementation choices (see STEP12H2).
No plant access, charging, assignment, or random draws occur here.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
import math
import networkx as nx

from fleets.config import ServiceParams
from fleets.dispatch.objectives import InsertionDelta
from fleets.network import RoadNetwork, RoadSegment
from fleets.vehicle import PassengerStop, Vehicle, stop_plan_masses


def _number(name, value, *, minimum=0.0):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < minimum):
        raise ValueError(f'{name} must be finite and >= {minimum}')
    return float(value)


@dataclass(frozen=True, slots=True)
class RideRequest:
    request_id: Hashable
    pickup_node: Hashable
    dropoff_node: Hashable
    arrival_s: float
    pooling_allowed: bool

    def __post_init__(self):
        PassengerStop(self.request_id, 'pickup', self.pickup_node)
        PassengerStop(self.request_id, 'dropoff', self.dropoff_node)
        _number('arrival_s', self.arrival_s)
        if type(self.pooling_allowed) is not bool:
            raise ValueError('pooling_allowed must be bool')


@dataclass(frozen=True, slots=True)
class TimedStop:
    stop: PassengerStop
    arrival_s: float
    departure_s: float
    segments: tuple[RoadSegment, ...]
    passengers_before: int


@dataclass(frozen=True, slots=True)
class PlanEvaluation:
    stops: tuple[TimedStop, ...]
    route_time_s: float
    passenger_ride_s: float
    predicted_energy_wh: float
    distance_m: float
    violations: tuple[str, ...]

    @property
    def feasible(self):
        return not self.violations


@dataclass(frozen=True, slots=True)
class InsertionCandidate:
    plan: tuple[PassengerStop, ...]
    evaluation: PlanEvaluation
    delta: InsertionDelta
    pickup_index: int
    dropoff_index: int


# A pure, dispatch-time edge energy estimate (Wh); negative values allowed.
EdgePredictor = Callable[[Vehicle, RoadSegment, int], float]


def physics_edge_predictor(predictor) -> EdgePredictor:
    """Adapt the existing STEP12G segment predictor without plant access."""
    def estimate(vehicle, segment, load):
        return predictor.predict_segment(vehicle, distance_m=segment.distance_m,
                                         grade=segment.grade,
                                         passenger_count=load).predicted_energy_wh
    return estimate


def evaluate_plan(vehicle: Vehicle, plan, *, network: RoadNetwork,
                  service: ServiceParams, requests: Mapping[Hashable, RideRequest],
                  onboard_pickup_s: Mapping[Hashable, float], now_s: float,
                  edge_predictor: EdgePredictor) -> PlanEvaluation:
    """Evaluate a remaining plan starting at a vehicle's current node.

    Pickup = end of boarding, dropoff = beginning of alighting. Remaining
    passenger time includes intervening dwell, excludes past onboard time.
    Full ride limits include past onboard time. Both ride limits must hold.
    A non-pooling passenger may travel alone, including on a shared vehicle
    sequentially. The predictor is required to be pure and deterministic.
    """
    now = _number('now_s', now_s)
    plan = tuple(plan)
    stop_plan_masses(vehicle, plan)  # structural errors are caller errors
    onboard = set(vehicle.onboard_request_ids)
    if set(onboard_pickup_s) != onboard:
        raise ValueError('onboard pickup times must match onboard request IDs')
    pickup_times = dict(onboard_pickup_s)
    ids = onboard | {s.request_id for s in plan}
    direct = {}
    for rid in ids:
        request = requests[rid]
        if not isinstance(request, RideRequest) or request.request_id != rid:
            raise ValueError('request registry identity mismatch')
        if request.arrival_s > now:
            raise ValueError('future requests cannot enter a current plan')
        for node in (request.pickup_node, request.dropoff_node):
            if node not in network.graph:
                raise ValueError('request node missing from network')
        try:
            direct[rid] = math.fsum(s.travel_time_s for s in network.route_segments(
                request.pickup_node, request.dropoff_node))
        except nx.NetworkXNoPath:
            direct[rid] = None
    for rid, t in pickup_times.items():
        _number('onboard pickup time', t)
        if not requests[rid].arrival_s <= t <= now:
            raise ValueError('invalid historical pickup time')
    if vehicle.node not in network.graph:
        raise ValueError('vehicle node missing from network')
    violations = []
    def check_consent():
        if len(onboard) > 1 and any(not requests[r].pooling_allowed for r in onboard):
            violations.append('pooling_consent')
    check_consent()
    elapsed = now
    node = vehicle.node
    energy, distance, passenger_time = 0.0, 0.0, 0.0
    timed = []
    for stop in plan:
        r = requests[stop.request_id]
        expected = r.pickup_node if stop.kind == 'pickup' else r.dropoff_node
        if stop.node != expected:
            raise ValueError('stop node does not match request')
        try:
            segments = network.route_segments(node, stop.node)
        except nx.NetworkXNoPath:
            return PlanEvaluation(tuple(timed), elapsed-now, passenger_time,
                                  energy, distance, tuple(violations + ['unreachable']))
        load = len(onboard)
        for segment in segments:
            wh = edge_predictor(vehicle, segment, load)
            if isinstance(wh, bool) or not isinstance(wh, (int, float)) or not math.isfinite(wh):
                raise ValueError('edge prediction must be finite Wh')
            energy += wh
            distance += segment.distance_m
            elapsed += segment.travel_time_s
            passenger_time += load * segment.travel_time_s
        arrival = elapsed
        rid = stop.request_id
        if stop.kind == 'pickup':
            dwell = service.board_dwell_s
            passenger_time += len(onboard) * dwell
            elapsed += dwell
            pickup_times[rid] = elapsed
            if elapsed - r.arrival_s > service.max_wait_s + 1e-9:
                violations.append('max_wait')
            onboard.add(rid)
            check_consent()
        else:
            ride = elapsed - pickup_times.pop(rid)
            direct_s = direct[rid]
            if direct_s is None:
                violations.append('unreachable_direct_trip')
            elif (ride > service.max_ride_factor * direct_s + 1e-9
                  or ride > direct_s + service.max_extra_ride_s + 1e-9):
                violations.append('max_ride')
            onboard.remove(rid)
            dwell = service.alight_dwell_s
            passenger_time += len(onboard) * dwell
            elapsed += dwell
        energy += vehicle.params.aux_power_w * dwell / 3600.0
        timed.append(TimedStop(stop, arrival, elapsed, segments, load))
        node = stop.node
    return PlanEvaluation(tuple(timed), elapsed-now, passenger_time, energy,
                          distance, tuple(violations))


def enumerate_insertions(vehicle: Vehicle, request: RideRequest, *,
                         network: RoadNetwork, service: ServiceParams,
                         requests: Mapping[Hashable, RideRequest],
                         onboard_pickup_s: Mapping[Hashable, float], now_s: float,
                         edge_predictor: EdgePredictor) -> tuple[InsertionCandidate, ...]:
    """Enumerate every feasible pair of insertion indices, preserving old order.

    The registry contains all existing commitments; the new request may be
    absent or identically registered. No assignment or vehicle mutation occurs.
    Battery and vehicle availability checks belong to dispatch integration.
    """
    old = tuple(vehicle.planned_stops)
    if request.request_id in vehicle.onboard_request_ids or any(
            s.request_id == request.request_id for s in old):
        raise ValueError('request already committed to vehicle')
    if request.request_id in requests and requests[request.request_id] != request:
        raise ValueError('conflicting request registry entry')
    registry = dict(requests)
    registry[request.request_id] = request
    kwargs = dict(network=network, service=service, requests=registry,
                  onboard_pickup_s=onboard_pickup_s, now_s=now_s,
                  edge_predictor=edge_predictor)
    if request.arrival_s > _number('now_s', now_s):
        raise ValueError('cannot insert a future request')
    baseline = evaluate_plan(vehicle, old, **kwargs)
    if len(baseline.stops) != len(old):
        raise ValueError('existing plan is unreachable; cannot calculate baseline')
    pickup = PassengerStop(request.request_id, 'pickup', request.pickup_node)
    dropoff = PassengerStop(request.request_id, 'dropoff', request.dropoff_node)
    result = []
    for i in range(len(old) + 1):
        with_pickup = old[:i] + (pickup,) + old[i:]
        for j in range(i+1, len(with_pickup)+1):
            plan = with_pickup[:j] + (dropoff,) + with_pickup[j:]
            try:
                stop_plan_masses(vehicle, plan)
            except ValueError:
                # Existing plan was validated above; only capacity can fail.
                continue
            evaluation = evaluate_plan(vehicle, plan, **kwargs)
            if evaluation.feasible:
                delta = InsertionDelta(evaluation.route_time_s-baseline.route_time_s,
                                       evaluation.passenger_ride_s-baseline.passenger_ride_s,
                                       evaluation.predicted_energy_wh-baseline.predicted_energy_wh)
                result.append(InsertionCandidate(plan, evaluation, delta, i, j))
    return tuple(result)
