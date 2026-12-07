"""Matched round-change negative control for Hungarian dispatch.

Calibration uses shadow energy decisions at baseline-policy states only.
Application uses frozen change probability and no energy ranking scores.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import math
import random
import numpy as np
from fleets.config import DispatchParams
from fleets.dispatch.algorithms import assign_hungarian, validate_assignment_pairs
from fleets.dispatch.objectives import InsertionDelta, score_insertion


@dataclass(frozen=True, slots=True)
class PlaceboPolicy:
    mode: str
    probability: float | None = None
    calibration_id: str | None = None
    target_dispatch: DispatchParams | None = None

    def __post_init__(self):
        if self.mode == 'calibrate':
            if self.probability is not None or self.calibration_id is not None:
                raise ValueError('calibration cannot use an applied rate or ID')
            t = self.target_dispatch
            if not isinstance(t, DispatchParams) or t.algorithm != 'hungarian' or t.objective not in ('energy_weighted','energy_only'):
                raise ValueError('calibration requires Hungarian energy target')
            score_insertion(InsertionDelta(0,0,0), t)
        elif self.mode == 'apply':
            p = self.probability
            if isinstance(p, bool) or not isinstance(p,(int,float)) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError('probability must be finite in [0,1]')
            if not isinstance(self.calibration_id,str) or not self.calibration_id.strip() or self.target_dispatch is not None:
                raise ValueError('application requires calibration ID and no energy target')
        else:
            raise ValueError('unknown placebo mode')

    def validate_baseline(self, dispatch):
        if dispatch.algorithm != 'hungarian' or dispatch.objective != 'time_ride':
            raise ValueError('placebo requires Hungarian time_ride baseline')
        if self.target_dispatch is not None:
            t = self.target_dispatch
            for k in ('window_s','urgent_slack_s','max_rounds','time_ref_s','energy_ref_wh'):
                if getattr(t,k) != getattr(dispatch,k):
                    raise ValueError('shadow and baseline scheduling/normalization must match')

    def metadata(self):
        return dict(asdict(self), version='matched_eligible_round_change_v1',
                    change_unit='vehicle_request_or_ordered_stop_plan',
                    sampler='random_priorities_with_exclusion_fallback',
                    calibration_state='baseline_policy_only')


@dataclass(frozen=True, slots=True)
class PlaceboRound:
    eligible: bool
    energy_changed: bool
    placebo_changed: bool
    changed_requests: int


def calibration_probability(summaries):
    """Pool eligible-round counts from calibration-only summaries, not main runs."""
    n = k = 0
    identity = None
    for s in summaries:
        d = s['placebo_diagnostics']
        if s['placebo_policy']['mode'] != 'calibrate':
            raise ValueError('expected calibration-only run')
        current = (s['placebo_policy'], s['placebo_baseline_dispatch'], s.get('information_policy'))
        if identity is None:
            identity = current
        elif identity != current:
            raise ValueError('mixed calibration policies; calibrate separately')
        e, c = d['eligible_rounds'], d['energy_changed_rounds']
        if type(e) is not int or type(c) is not int or not 0 <= c <= e:
            raise ValueError('invalid calibration counts')
        n += e; k += c
    if n == 0:
        raise ValueError('no eligible calibration rounds')
    return k/n


def _plans(selection):
    return {j:(i,c.plan) for (i,j),c in selection.items()}


def _change_count(base, other):
    a,b = _plans(base),_plans(other)
    return sum(a.get(j) != b.get(j) for j in a.keys() | b.keys())


def _alternative(shape, catalog, baseline, rng):
    """Find a different maximum-cardinality plan if one exists.

    Random priorities are independent of energy and service costs. Excluding
    one baseline plan suffices: every distinct solution omits at least one
    baseline plan (or uses a different insertion for that pair). Not uniform
    over matchings. Candidate order is inherited from the seeded tie order.
    """
    if not baseline:
        return None
    # Generate independent random scores for every candidate, once per round.
    ranked = {ij: sorted(((rng.random(), k, c) for k,c in enumerate(cs)),
                        key=lambda t:(t[0],t[1])) for ij,cs in catalog.items()}
    def solve(exclude=None):
        costs = np.full(shape,np.inf)
        selected = {}
        for ij, choices in ranked.items():
            for weight, _, c in choices:
                if exclude is not None and ij == exclude[0] and c.plan == exclude[1]:
                    continue
                costs[ij] = weight
                selected[ij] = c
                break
        pairs = assign_hungarian(costs)
        validate_assignment_pairs(costs,pairs)
        if len(pairs) != len(baseline):
            return None
        return {ij:selected[ij] for ij in pairs}
    alt = solve()
    if alt is not None and _change_count(baseline,alt):
        return alt
    exclusions = list(baseline.items())
    rng.shuffle(exclusions)
    for ij,c in exclusions:
        alt = solve((ij,c.plan))
        if alt is not None and _change_count(baseline,alt):
            return alt
    return None


def choose_placebo(shape, catalog, baseline, dispatch, policy, seed):
    """Return selected feasible candidates and diagnostics, without state writes."""
    if type(seed) is not int or seed < 0:
        raise ValueError('placebo seed must be nonnegative integer')
    policy.validate_baseline(dispatch)
    rng = random.Random(seed)
    u = rng.random()  # separate Bernoulli gate, independent of candidate count
    alt = _alternative(shape,catalog,baseline,rng)
    eligible = alt is not None
    if policy.mode == 'calibrate':
        # Same catalog and tie ordering as baseline, so change means objective
        # effect rather than different random tie permutations or feasibility.
        costs = np.full(shape,np.inf)
        choices = {}
        t = policy.target_dispatch
        for ij,cs in catalog.items():
            c = min(cs,key=lambda c:score_insertion(c.delta,t))
            costs[ij] = score_insertion(c.delta,t); choices[ij] = c
        pairs = assign_hungarian(costs)
        validate_assignment_pairs(costs,pairs)
        shadow = {ij:choices[ij] for ij in pairs}
        if len(shadow) != len(baseline):
            raise RuntimeError('shadow changed maximum cardinality')
        changes = _change_count(baseline,shadow)
        if changes and not eligible:
            raise RuntimeError('shadow change without alternative')
        return baseline, PlaceboRound(eligible,bool(changes),False,changes)
    changed = eligible and u < policy.probability
    selected = alt if changed else baseline
    return selected, PlaceboRound(eligible,False,changed,_change_count(baseline,selected))
