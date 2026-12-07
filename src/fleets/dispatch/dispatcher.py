"""One node-based dispatch round; no motion, plant access or charging.

The runner must supply the complete fleet and explicitly available vehicles.
A round proposes at most one new request per vehicle; further rounds replan.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
import random
import math
import numpy as np

from fleets.config import DispatchParams, ServiceParams
from fleets.dispatch.algorithms import (assign_greedy, assign_hungarian,
    maximum_feasible_matching_size, validate_assignment_pairs)
from fleets.dispatch.insertion import (EdgePredictor, InsertionCandidate,
    RideRequest, enumerate_insertions)
from fleets.dispatch.objectives import InsertionDelta, score_insertion
from fleets.dispatch.placebo import PlaceboPolicy, PlaceboRound, choose_placebo
from fleets.network import RoadNetwork
from fleets.vehicle import Vehicle, stop_plan_masses

CandidateFilter = Callable[[Vehicle, RideRequest, InsertionCandidate], bool]


@dataclass(frozen=True, slots=True)
class Assignment:
    vehicle_id: Hashable
    request: RideRequest
    candidate: InsertionCandidate
    score: float


@dataclass(frozen=True, slots=True)
class DispatchRound:
    assignments: tuple[Assignment, ...]
    unmatched_request_ids: tuple[Hashable, ...]
    feasible_pairs: int
    feasible_insertions: int
    maximum_matches: int
    now_s: float
    # Complete fleet signatures guard against applying a stale proposal.
    fleet_signature: tuple
    placebo: PlaceboRound | None = None


def _signature(vehicles):
    return tuple((v.vehicle_id, v.node, v.home_node, v.soc_wh, v.params,
                  v.status, tuple(v.onboard_request_ids), tuple(v.planned_stops))
                 for v in vehicles)


def _fleet(vehicles):
    vehicles = tuple(vehicles)
    if any(not isinstance(v, Vehicle) for v in vehicles):
        raise TypeError('fleet must contain Vehicle objects')
    if len({v.vehicle_id for v in vehicles}) != len(vehicles):
        raise ValueError('duplicate fleet vehicle ID')
    owners = {}
    for v in vehicles:
        stop_plan_masses(v, v.planned_stops)
        for rid in set(v.onboard_request_ids) | {s.request_id for s in v.planned_stops}:
            if rid in owners:
                raise ValueError('request committed to multiple vehicles')
            owners[rid] = v.vehicle_id
    return vehicles, owners


def _time(now):
    if isinstance(now, bool) or not isinstance(now, (float, int)) or not math.isfinite(now) or now < 0:
        raise ValueError('now_s must be finite and nonnegative')
    return float(now)


def propose_round(vehicles: Sequence[Vehicle], pending: Sequence[RideRequest], *,
                  available_vehicle_ids: Sequence[Hashable],
                  requests: Mapping[Hashable, RideRequest],
                  onboard_pickup_s: Mapping[Hashable, float],
                  network: RoadNetwork, service: ServiceParams,
                  dispatch: DispatchParams, now_s: float,
                  edge_predictor: EdgePredictor, tie_seed: int,
                  common_filter: CandidateFilter | None = None,
                  placebo_policy: PlaceboPolicy | None = None,
                  placebo_seed: int | None = None) -> DispatchRound:
    """Pure proposal for a single round with explicit availability and seed.

    Pending and fleet order must be stable across paired experiments. Local
    seeded permutations resolve exact cost ties without perturbing costs.
    Hungarian maximizes cardinality then minimizes cost; greedy may match fewer.
    Optional common_filter must be deterministic and identical across arms
    (e.g. future shared battery reserve check). Without it, only service and
    route feasibility are established. No battery-safety guarantee is implied.
    """
    now = _time(now_s)
    if type(tie_seed) is not int or tie_seed < 0:
        raise ValueError('tie_seed must be a nonnegative integer')
    if placebo_policy is not None:
        if not isinstance(placebo_policy, PlaceboPolicy):
            raise TypeError('expected PlaceboPolicy')
        placebo_policy.validate_baseline(dispatch)
        if type(placebo_seed) is not int or placebo_seed < 0:
            raise ValueError('placebo requires independent seed')
    elif placebo_seed is not None:
        raise ValueError('placebo seed without policy')
    solvers = {'hungarian': assign_hungarian, 'greedy': assign_greedy}
    if dispatch.algorithm not in solvers:
        raise ValueError('unsupported dispatcher algorithm')
    # Validate objective even for empty rounds.
    score_insertion(InsertionDelta(0, 0, 0), dispatch)
    vehicles, owners = _fleet(vehicles)
    signature = _signature(vehicles)
    known = {v.vehicle_id: v for v in vehicles}
    available = tuple(available_vehicle_ids)
    if len(set(available)) != len(available) or not set(available) <= known.keys():
        raise ValueError('duplicate or unknown available vehicle ID')
    pending = tuple(pending)
    if any(not isinstance(r, RideRequest) for r in pending):
        raise TypeError('pending must contain RideRequest objects')
    if len({r.request_id for r in pending}) != len(pending):
        raise ValueError('duplicate pending request ID')
    registry = dict(requests)
    for r in pending:
        if r.request_id in owners:
            raise ValueError('pending request already committed')
        if r.arrival_s > now:
            raise ValueError('future pending request')
        if r.request_id in registry and registry[r.request_id] != r:
            raise ValueError('conflicting pending request registry entry')
        registry[r.request_id] = r
    onboard_ids = {rid for v in vehicles for rid in v.onboard_request_ids}
    if set(onboard_pickup_s) != onboard_ids:
        raise ValueError('onboard pickup times must match fleet onboard IDs')
    for rid in owners:
        if rid not in registry or not isinstance(registry[rid], RideRequest) or registry[rid].request_id != rid:
            raise ValueError('missing or inconsistent committed request registry entry')
    # Independent tie permutations, seeded once per round. No global RNG use.
    rng = random.Random(tie_seed)
    rows = [v for v in vehicles if v.vehicle_id in set(available)]
    cols = list(pending)
    rng.shuffle(rows)
    rng.shuffle(cols)
    costs = np.full((len(rows), len(cols)), np.inf)
    choices = {}
    catalog = {}
    insertion_count = 0
    for i, v in enumerate(rows):
        pickup_times = {rid: onboard_pickup_s[rid] for rid in v.onboard_request_ids}
        for j, request in enumerate(cols):
            candidates = enumerate_insertions(v, request, network=network,
                service=service, requests=registry, onboard_pickup_s=pickup_times,
                now_s=now, edge_predictor=edge_predictor)
            # A fresh, pair-local RNG makes ties independent of other pairs'
            # feasible insertion counts; the seed draw occurs for every pair.
            pair_rng = random.Random(rng.getrandbits(64))
            feasible = []
            for candidate in candidates:
                if common_filter is not None:
                    allowed = common_filter(v, request, candidate)
                    if type(allowed) is not bool:
                        raise TypeError('common_filter must return bool')
                    if not allowed:
                        continue
                feasible.append(candidate)
            insertion_count += len(feasible)
            if not feasible:
                continue
            pair_rng.shuffle(feasible)
            if placebo_policy is not None:
                catalog[i,j] = tuple(feasible)
            candidate = min(feasible, key=lambda c: score_insertion(c.delta, dispatch))
            costs[i, j] = score_insertion(candidate.delta, dispatch)
            choices[i, j] = candidate
    pairs = solvers[dispatch.algorithm](costs)
    validate_assignment_pairs(costs, pairs)
    maximum = maximum_feasible_matching_size(costs)
    if dispatch.algorithm == 'hungarian' and len(pairs) != maximum:
        raise RuntimeError('Hungarian did not achieve maximum feasible cardinality')
    selected = {ij: choices[ij] for ij in pairs}
    diagnostic = None
    if placebo_policy is not None:
        selected, diagnostic = choose_placebo(costs.shape, catalog, selected,
                                              dispatch, placebo_policy, placebo_seed)
    assignments = tuple(Assignment(rows[i].vehicle_id, cols[j], c,
                                   score_insertion(c.delta, dispatch)) for (i,j),c in selected.items())
    matched = {a.request.request_id for a in assignments}
    if _signature(vehicles) != signature:
        raise RuntimeError('candidate evaluation mutated fleet state')
    return DispatchRound(assignments, tuple(r.request_id for r in pending if r.request_id not in matched),
                         len(choices), insertion_count, maximum, now, signature, diagnostic)


def apply_round(vehicles: Sequence[Vehicle], proposal: DispatchRound, *,
                now_s: float) -> None:
    """Apply only stop plans after all checks; caller owns request lifecycle.

    Single-threaded use at the same node-based epoch. The runner must keep
    availability and request registry unchanged between proposal and commit,
    remove assigned requests from pending, and update status/events itself.
    """
    vehicles, owners = _fleet(vehicles)
    if _time(now_s) != proposal.now_s or _signature(vehicles) != proposal.fleet_signature:
        raise ValueError('stale dispatch proposal')
    known = {v.vehicle_id: v for v in vehicles}
    used_vehicles, used_requests = set(), set()
    updates = []
    for assignment in proposal.assignments:
        rid = assignment.request.request_id
        vid = assignment.vehicle_id
        if vid in used_vehicles or rid in used_requests or rid in owners:
            raise ValueError('duplicate dispatch commitment')
        v = known[vid]
        plan = assignment.candidate.plan
        if tuple(s for s in plan if s.request_id != rid) != tuple(v.planned_stops):
            raise ValueError('proposal changes existing stop order')
        new_stops = tuple((s.kind, s.node) for s in plan if s.request_id == rid)
        if new_stops != (('pickup', assignment.request.pickup_node), ('dropoff', assignment.request.dropoff_node)):
            raise ValueError('proposal has invalid new stops')
        if not assignment.candidate.evaluation.feasible:
            raise ValueError('proposal contains infeasible service plan')
        stop_plan_masses(v, plan)
        updates.append((v, list(plan)))
        used_vehicles.add(vid)
        used_requests.add(rid)
    # All validation completed before any write.
    for v, plan in updates:
        v.planned_stops = plan
