"""Per-run outcome ledger. Only executed events enter energy/service totals."""
from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Hashable
import json
import math
from pathlib import Path
from fleets.vehicle import Vehicle
from fleets.energy.plant import EnergyStepResult
from fleets.charging import ChargeSession
from fleets.dispatch.insertion import RideRequest


def _num(value, name, *, signed=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (not signed and value < 0)):
        raise ValueError(f'invalid {name}')
    return float(value)


def _equal(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-7)


def _ratio(a, b):
    return a / b if b else None


def _distribution(values):
    values = sorted(values)
    if not values:
        return {'n': 0, 'mean': None, 'p95': None}
    # Nearest-rank percentile, specified explicitly for reproducibility.
    return {'n': len(values), 'mean': math.fsum(values)/len(values),
            'p95': values[math.ceil(.95*len(values))-1]}


@dataclass
class _Passenger:
    request: RideRequest
    vehicle_id: Hashable | None = None
    pickup_s: float | None = None
    dropoff_s: float | None = None
    rejected_s: float | None = None
    pooled: bool = False


@dataclass
class _VehicleLedger:
    initial: float
    soc: float
    capacity_wh: float
    seats: int
    reserve_wh: float
    last_s: float = 0.0
    onboard: set = field(default_factory=set)
    distance: float = 0.0
    empty_distance: float = 0.0
    passenger_distance: float = 0.0
    pooled_distance: float = 0.0
    passenger_seconds: float = 0.0
    moving_seconds: float = 0.0
    stationary_seconds: float = 0.0
    charge_seconds: float = 0.0
    traction: float = 0.0
    regen: float = 0.0
    auxiliary: float = 0.0
    residual: float = 0.0
    net: float = 0.0
    depletion: float = 0.0
    deficit: float = 0.0
    overflow: float = 0.0
    grid: float = 0.0
    added: float = 0.0
    losses: float = 0.0
    charge_count: int = 0
    reserve_steps: int = 0
    reserve_breach_ever: bool = False
    missing_grade_steps: int = 0
    missing_grade_distance: float = 0.0


class RunMetrics:
    """Ledger for a fresh run starting at t=0; never mutates fleet objects.

    Runner reports executed intervals, not proposals. Stop events use end of
    boarding/start of alighting as in STEP12H2. Intervals are non-overlapping
    per vehicle and must be split at occupancy changes. A terminal snapshot is
    checked against the ledger before export. IDs are opaque internal keys.
    """
    def __init__(self, vehicles, *, seed: int, config_fingerprint: str):
        if type(seed) is not int or seed < 0:
            raise ValueError('invalid seed')
        if not isinstance(config_fingerprint, str) or not config_fingerprint.strip():
            raise ValueError('missing config fingerprint')
        self.seed = seed
        self.config_fingerprint = config_fingerprint
        self._vehicles = {}
        self._passengers = {}
        self._predictions = []
        self._prediction_ids = set()
        self._rounds = []
        for v in vehicles:
            if not isinstance(v, Vehicle) or v.vehicle_id in self._vehicles:
                raise ValueError('invalid or duplicate vehicle')
            v.validate_soc()
            if v.onboard_request_ids or v.planned_stops or v.status == 'charging':
                raise ValueError('ledger requires fresh empty fleet')
            reserve = v.params.battery_wh*v.params.reserve_fraction
            self._vehicles[v.vehicle_id] = _VehicleLedger(v.soc_wh, v.soc_wh,
                v.params.battery_wh, v.params.capacity, reserve,
                reserve_breach_ever=v.soc_wh < reserve-1e-12)

    def register_request(self, request: RideRequest):
        if not isinstance(request, RideRequest) or request.request_id in self._passengers:
            raise ValueError('invalid or duplicate request')
        self._passengers[request.request_id] = _Passenger(request)

    def _clock(self, vehicle_id, time_s):
        v = self._vehicles[vehicle_id]
        t = _num(time_s, 'time_s')
        if t < v.last_s-1e-8:
            raise ValueError('overlapping or out-of-order vehicle event')
        return v, t

    def pickup(self, vehicle_id, request_id, *, time_s):
        v, t = self._clock(vehicle_id, time_s)
        p = self._passengers[request_id]
        if (p.pickup_s is not None or p.rejected_s is not None or t < p.request.arrival_s
                or len(v.onboard) >= v.seats):
            raise ValueError('invalid pickup')
        if v.onboard and (not p.request.pooling_allowed or any(
                not self._passengers[r].request.pooling_allowed for r in v.onboard)):
            raise ValueError('pooling consent violated')
        v.onboard.add(request_id)
        p.vehicle_id, p.pickup_s = vehicle_id, t
        v.last_s = t

    def dropoff(self, vehicle_id, request_id, *, time_s):
        v, t = self._clock(vehicle_id, time_s)
        p = self._passengers[request_id]
        if request_id not in v.onboard or p.dropoff_s is not None:
            raise ValueError('invalid dropoff')
        v.onboard.remove(request_id)
        p.dropoff_s = t
        v.last_s = t

    def reject(self, request_id, *, time_s):
        p = self._passengers[request_id]
        t = _num(time_s, 'rejection time')
        if p.pickup_s is not None or p.rejected_s is not None or t < p.request.arrival_s:
            raise ValueError('invalid rejection')
        p.rejected_s = t

    def _interval(self, vehicle_id, start_s, duration_s, before, after, net, deficit, overflow):
        v, start = self._clock(vehicle_id, start_s)
        duration = _num(duration_s, 'duration')
        if duration <= 0 or not math.isfinite(start+duration):
            raise ValueError('invalid interval duration')
        before, after = _num(before, 'SOC before'), _num(after, 'SOC after')
        net = _num(net, 'net demand', signed=True)
        deficit, overflow = _num(deficit, 'deficit'), _num(overflow, 'overflow')
        expected = before-net
        if (not _equal(before, v.soc) or before > v.capacity_wh or after > v.capacity_wh
                or not _equal(deficit, max(0., -expected))
                or not _equal(overflow, max(0., expected-v.capacity_wh))
                or not _equal(after, min(v.capacity_wh, max(0., expected)))):
            raise ValueError('inconsistent battery ledger')
        return v, start, duration

    def _apply(self, v, start, duration, after, net, deficit, overflow):
        v.net += net
        v.depletion += v.soc-after
        v.soc = after
        v.deficit += deficit
        v.overflow += overflow
        v.last_s = start+duration
        if after < v.reserve_wh-1e-12:
            v.reserve_steps += 1
            v.reserve_breach_ever = True
        load = len(v.onboard)
        v.passenger_seconds += load*duration
        if load >= 2:
            for r in v.onboard:
                self._passengers[r].pooled = True

    def record_motion(self, vehicle_id, result: EnergyStepResult, *, start_s):
        if not isinstance(result, EnergyStepResult):
            raise TypeError('expected EnergyStepResult')
        v, start, duration = self._interval(vehicle_id, start_s, result.duration_s,
            result.soc_before_wh, result.soc_after_wh, result.net_battery_energy_wh,
            result.energy_deficit_wh, result.battery_overflow_wh)
        d = _num(result.distance_m, 'distance')
        traction = _num(result.traction_energy_wh, 'traction')
        regen = _num(result.regenerative_energy_wh, 'regen')
        aux = _num(result.auxiliary_energy_wh, 'auxiliary')
        residual = _num(result.residual_energy_wh, 'residual', signed=True)
        if (d <= 0 or not _equal(traction-regen+aux+residual, result.net_battery_energy_wh)
                or not _equal(v.reserve_wh, result.reserve_wh)
                or result.reserve_breached != (result.soc_after_wh < v.reserve_wh-1e-12)):
            raise ValueError('inconsistent plant result')
        load = len(v.onboard)
        v.distance += d
        v.empty_distance += d if load == 0 else 0
        v.passenger_distance += d*load
        v.pooled_distance += d if load >= 2 else 0
        v.moving_seconds += duration
        v.traction += traction
        v.regen += regen
        v.auxiliary += aux
        v.residual += residual
        if result.grade_assumed_flat:
            v.missing_grade_steps += 1
            v.missing_grade_distance += d
        self._apply(v, start, duration, result.soc_after_wh, result.net_battery_energy_wh,
                    result.energy_deficit_wh, result.battery_overflow_wh)

    def record_stationary(self, vehicle_id, *, start_s, duration_s, auxiliary_wh,
                          soc_before_wh, soc_after_wh):
        """Executed idle/dwell auxiliary draw; no charge or road motion."""
        aux = _num(auxiliary_wh, 'stationary auxiliary')
        deficit = max(0., _num(aux, 'auxiliary')-_num(soc_before_wh, 'SOC before'))
        v, start, duration = self._interval(vehicle_id, start_s, duration_s,
            soc_before_wh, soc_after_wh, aux, deficit, 0.)
        v.auxiliary += aux
        v.stationary_seconds += duration
        self._apply(v, start, duration, soc_after_wh, aux, deficit, 0.)

    def record_charge(self, session: ChargeSession):
        """Record completed sessions only, after runner applies finish_charge."""
        if not isinstance(session, ChargeSession):
            raise TypeError('expected ChargeSession')
        v, start = self._clock(session.vehicle_id, session.start_s)
        end = _num(session.end_s, 'charge end')
        added = _num(session.battery_added_wh, 'battery added')
        grid = _num(session.grid_energy_wh, 'grid energy')
        losses = _num(session.loss_wh, 'charging loss')
        target = _num(session.target_soc_wh, 'target SOC')
        if (v.onboard or end <= start or added <= 0 or target > v.capacity_wh
                or not _equal(session.battery_capacity_wh, v.capacity_wh)
                or not _equal(session.initial_soc_wh, v.soc)
                or not _equal(target-v.soc, added) or not _equal(grid-added, losses)
                or not _equal(grid*session.station.efficiency, added)
                or not _equal((end-start)*session.station.grid_power_w/3600, grid)):
            raise ValueError('inconsistent charging session')
        v.soc = target
        v.added += added
        v.grid += grid
        v.losses += losses
        v.charge_seconds += end-start
        v.charge_count += 1
        v.last_s = end

    def record_prediction(self, observation_id: Hashable, *, predicted_wh, reference_wh):
        """Matched same-scope estimate/reference pair supplied by runner.

        Do not compare insertion delta against whole-route consumption. One
        ledger uses one documented sampling scope; no implicit oracle here.
        """
        if observation_id in self._prediction_ids:
            raise ValueError('duplicate prediction observation')
        p = _num(predicted_wh, 'prediction', signed=True)
        a = _num(reference_wh, 'reference', signed=True)
        self._prediction_ids.add(observation_id)
        self._predictions.append((p, a))

    def record_dispatch_round(self, *, time_s, assignments, maximum_matches, feasible_pairs):
        t = _num(time_s, 'dispatch time')
        counts = (assignments, maximum_matches, feasible_pairs)
        if (any(type(n) is not int or n < 0 for n in counts)
                or not assignments <= maximum_matches <= feasible_pairs
                or (self._rounds and t < self._rounds[-1][0])):
            raise ValueError('invalid dispatch diagnostics')
        self._rounds.append((t, *counts))

    def summary(self, *, horizon_s, final_vehicles):
        """Return a JSON-safe run record, preserving censored/unserved counts."""
        horizon = _num(horizon_s, 'horizon')
        final = tuple(final_vehicles)
        if len(final) != len(self._vehicles) or {v.vehicle_id for v in final} != self._vehicles.keys():
            raise ValueError('final fleet differs from initial fleet')
        for actual in final:
            v = self._vehicles[actual.vehicle_id]
            if (not _equal(v.soc, actual.soc_wh) or set(actual.onboard_request_ids) != v.onboard
                    or v.last_s > horizon+1e-8 or not _equal(v.initial+v.added-v.depletion, v.soc)):
                raise ValueError('terminal fleet does not match ledger')
        passengers = list(self._passengers.values())
        if any(any(t is not None and t > horizon for t in
            (p.request.arrival_s, p.pickup_s, p.dropoff_s, p.rejected_s)) for p in passengers):
            raise ValueError('passenger event beyond horizon')
        if self._rounds and self._rounds[-1][0] > horizon:
            raise ValueError('dispatch event beyond horizon')
        done = [p for p in passengers if p.dropoff_s is not None]
        picked = [p for p in passengers if p.pickup_s is not None]
        rejected = sum(p.rejected_s is not None for p in passengers)
        n = len(passengers)
        s = lambda name: math.fsum(getattr(v, name) for v in self._vehicles.values())
        net, depletion = s('net'), s('depletion')
        if not _equal(net-s('deficit')+s('overflow'), depletion):
            raise ValueError('run energy balance mismatch')
        errors = [p-a for p,a in self._predictions]
        m = len(errors)
        return {'schema_version': 1, 'seed': self.seed,
            'config_fingerprint': self.config_fingerprint, 'horizon_s': horizon,
            'vehicle_count': len(final), 'requests': n, 'picked_up': len(picked),
            'completed': len(done), 'rejected': rejected,
            'onboard_at_end': len(picked)-len(done), 'unpicked_at_end': n-len(picked)-rejected,
            'completion_rate': _ratio(len(done), n),
            'wait_s_picked': _distribution([p.pickup_s-p.request.arrival_s for p in picked]),
            'ride_s_completed': _distribution([p.dropoff_s-p.pickup_s for p in done]),
            'pooled_completed': sum(p.pooled for p in done),
            'pooling_rate_completed': _ratio(sum(p.pooled for p in done), len(done)),
            'vehicle_km': s('distance')/1000, 'empty_vehicle_km': s('empty_distance')/1000,
            'passenger_km': s('passenger_distance')/1000, 'pooled_vehicle_km': s('pooled_distance')/1000,
            'passenger_seconds': s('passenger_seconds'), 'moving_vehicle_seconds': s('moving_seconds'),
            'stationary_vehicle_seconds': s('stationary_seconds'), 'charging_vehicle_seconds': s('charge_seconds'),
            'unaccounted_vehicle_seconds': max(0., len(final)*horizon-s('moving_seconds')-s('stationary_seconds')-s('charge_seconds')),
            'traction_wh': s('traction'), 'regen_before_soc_clipping_wh': s('regen'),
            'auxiliary_wh': s('auxiliary'), 'plant_residual_wh': s('residual'),
            'plant_net_demand_wh': net, 'battery_net_depletion_wh': depletion,
            'battery_deficit_wh': s('deficit'), 'battery_overflow_wh': s('overflow'),
            'initial_battery_wh': s('initial'), 'final_battery_wh': s('soc'),
            'grid_charging_wh': s('grid'), 'battery_added_wh': s('added'), 'charging_loss_wh': s('losses'),
            'charge_sessions': int(s('charge_count')), 'reserve_breach_steps': int(s('reserve_steps')),
            'vehicles_ever_below_reserve': sum(v.reserve_breach_ever for v in self._vehicles.values()),
            'missing_grade_steps': int(s('missing_grade_steps')), 'missing_grade_km': s('missing_grade_distance')/1000,
            'battery_wh_per_completed': _ratio(depletion, len(done)),
            'battery_wh_per_passenger_km': _ratio(depletion, s('passenger_distance')/1000),
            'prediction_n': m, 'prediction_bias_wh': _ratio(math.fsum(errors), m),
            'prediction_mae_wh': _ratio(math.fsum(abs(e) for e in errors), m),
            'prediction_rmse_wh': math.sqrt(math.fsum(e*e for e in errors)/m) if m else None,
            'dispatch_rounds': len(self._rounds), 'dispatch_assignments': sum(r[1] for r in self._rounds),
            'dispatch_maximum_matches': sum(r[2] for r in self._rounds),
            'dispatch_feasible_pairs': sum(r[3] for r in self._rounds)}

    def write_summary(self, path, *, horizon_s, final_vehicles):
        """Write a new run file; refuse to overwrite an existing result."""
        payload = json.dumps(self.summary(horizon_s=horizon_s, final_vehicles=final_vehicles),
                             sort_keys=True, indent=2, allow_nan=False)+'\n'
        with Path(path).open('x', encoding='utf-8') as out:
            out.write(payload)
