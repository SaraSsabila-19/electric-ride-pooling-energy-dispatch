"""Study 2 shadow adapter: copied frozen propose_round with two read-only hooks.
No edits to Study 1 modules. Preserve exact permutations and native solver.
"""
from __future__ import annotations
from collections.abc import Sequence, Mapping, Hashable
import random
import numpy as np
import fleets.dispatch.dispatcher as original
from fleets.dispatch.dispatcher import (_time, _fleet, _signature, CandidateFilter,
    DispatchRound, Assignment, RideRequest, RoadNetwork, ServiceParams, DispatchParams,
    EdgePredictor, PlaceboPolicy, InsertionDelta, score_insertion, assign_greedy,
    assign_hungarian, validate_assignment_pairs, maximum_feasible_matching_size, choose_placebo)

def propose_round(vehicles: Sequence[Vehicle], pending: Sequence[RideRequest], *,
                  available_vehicle_ids: Sequence[Hashable],
                  requests: Mapping[Hashable, RideRequest],
                  onboard_pickup_s: Mapping[Hashable, float],
                  network: RoadNetwork, service: ServiceParams,
                  dispatch: DispatchParams, now_s: float,
                  edge_predictor: EdgePredictor, tie_seed: int,
                  common_filter: CandidateFilter | None = None,
                  placebo_policy: PlaceboPolicy | None = None,
                  placebo_seed: int | None = None, observer=None) -> DispatchRound:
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
            candidates = original.enumerate_insertions(v, request, network=network,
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
            if observer is not None:
                observer.pair(i, j, v, request, tuple(feasible), network, service, registry, pickup_times, now)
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
    if observer is not None:
        observer.finish(costs.shape, maximum, selected)
    assignments = tuple(Assignment(rows[i].vehicle_id, cols[j], c,
                                   score_insertion(c.delta, dispatch)) for (i,j),c in selected.items())
    matched = {a.request.request_id for a in assignments}
    if _signature(vehicles) != signature:
        raise RuntimeError('candidate evaluation mutated fleet state')
    return DispatchRound(assignments, tuple(r.request_id for r in pending if r.request_id not in matched),
                         len(choices), insertion_count, maximum, now, signature, diagnostic)

