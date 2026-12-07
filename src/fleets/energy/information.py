"""Engineering energy-information interventions, not empirical calibration."""
from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
import math
from functools import lru_cache

from fleets.energy.plant import EnergyPlant
from fleets.energy.predictor import build_predictor
from fleets.dispatch.insertion import physics_edge_predictor
from fleets.motion import StopToStopNetwork
from fleets.vehicle import Vehicle, PassengerStop


@dataclass(frozen=True, slots=True)
class InformationPolicy:
    """Ranking-only error in Wh/km, separate from the physical plant.

    The controlled mode is an oracle plus a reproducible edge/load error field.
    It is not a model of measured eVED errors.
    """
    mode: str = 'physics'
    sigma_wh_per_km: float = 0.0
    model_path: str | None = None
    model_sha256: str | None = None

    def __post_init__(self):
        if self.mode not in ('physics', 'oracle', 'degraded_oracle', 'learned'):
            raise ValueError('unknown information mode')
        s = self.sigma_wh_per_km
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or s < 0:
            raise ValueError('sigma_wh_per_km must be finite and nonnegative')
        if self.mode != 'degraded_oracle' and s != 0:
            raise ValueError('only degraded_oracle accepts nonzero sigma')

        if self.mode == 'learned':
            if not isinstance(self.model_path,str) or not self.model_path or not isinstance(self.model_sha256,str) or len(self.model_sha256)!=64 or any(c not in '0123456789abcdef' for c in self.model_sha256):
                raise ValueError('learned mode requires model path and SHA256')
        elif self.model_path is not None or self.model_sha256 is not None:
            raise ValueError('model artifact only allowed in learned mode')

    def metadata(self):
        fields = {'mode':self.mode,'sigma_wh_per_km':self.sigma_wh_per_km}
        if self.mode == 'learned':
            fields.update(model_sha256=self.model_sha256, model_version='eved_block_ridge_v1')
        return dict(fields, version='edge_load_information_v1',
                    reference='measured_terminal_demand' if self.mode == 'learned' else 'deterministic_net_demand_before_soc_clipping',
                    error_field='sha256_box_muller_edge_load_v1' if self.mode == 'degraded_oracle' else None)


def _typed_id(value):
    # Canonical, portable identifiers. Reject unsupported node/key types rather
    # than relying on repr() or Python's process-randomized hash().
    if value is None:
        return ['none', None]
    if type(value) is int:
        return ['int', value]
    if type(value) is str:
        return ['str', value]
    raise ValueError('controlled error requires integer/string nodes and integer/string/None edge keys')


def edge_standard_error(seed, segment, load):
    """One fixed standard-normal draw for each directed edge and load.

    Shared across policies, scales, vehicles and repeat traversals at a seed.
    This deliberately models persistent spatial errors, not independent trip noise.
    """
    if type(seed) is not int or seed < 0 or type(load) is not int or load < 0:
        raise ValueError('invalid seed or load')
    payload = json.dumps(['fleets_edge_load_error_v1', seed,
        _typed_id(segment.source), _typed_id(segment.target), _typed_id(segment.edge_key), load],
        separators=(',', ':'), ensure_ascii=True).encode('ascii')
    digest = hashlib.sha256(payload).digest()
    # Midpoints of 52-bit bins, strictly between zero and one in binary64.
    u1 = ((int.from_bytes(digest[:8], 'big') >> 12) + .5) / 2**52
    u2 = ((int.from_bytes(digest[8:16], 'big') >> 12) + .5) / 2**52
    return math.sqrt(-2*math.log(u1))*math.cos(2*math.pi*u2)


def build_information_predictor(config, network, policy):
    """Pure ranking adapter; never reads realized future actions or mutates SOC.

    Oracle uses a separate plant evaluation with hypothetical passenger load.
    Exact for modeled deterministic net demand, not clipped battery depletion.
    """
    if not isinstance(policy, InformationPolicy):
        raise TypeError('expected InformationPolicy')
    if policy.mode == 'learned':
        from fleets.energy.learned import load_model
        return load_model(policy.model_path,policy.model_sha256).edge_predictor(config.vehicle)
    if policy.mode == 'physics':
        return physics_edge_predictor(build_predictor(config.energy.predictor_model,
            reference_speed_mps=config.energy.predictor_reference_speed_mps))
    if config.energy.error_model != 'none' or config.energy.error_scale != 0:
        raise ValueError('oracle requires deterministic plant')
    plant = EnergyPlant()
    dynamic = isinstance(network, StopToStopNetwork)

    @lru_cache(maxsize=65536)
    def reference(params, segment, load):
        ids = list(range(load))
        probe = Vehicle('oracle-probe', segment.source, segment.source,
                        params.battery_wh/2, params, ids,
                        [PassengerStop(i, 'dropoff', segment.target) for i in ids])
        if dynamic:
            parts = network.profile_for(segment).slices(max_step_s=network.motion_parameters[2])
            return math.fsum(plant.calculate_segment(probe, distance_m=p.distance_m,
                duration_s=p.duration_s, speed_start_mps=p.speed_start_mps,
                speed_end_mps=p.speed_end_mps, grade=segment.grade).net_battery_energy_wh for p in parts)
        speed = segment.distance_m/segment.travel_time_s
        return plant.calculate_segment(probe, distance_m=segment.distance_m,
            duration_s=segment.travel_time_s, speed_start_mps=speed,
            speed_end_mps=speed, grade=segment.grade).net_battery_energy_wh

    def estimate(vehicle, segment, load):
        if type(load) is not int or not 0 <= load <= vehicle.params.capacity:
            raise ValueError('invalid hypothetical passenger load')
        wh = reference(vehicle.params, segment, load)
        if policy.mode == 'degraded_oracle' and policy.sigma_wh_per_km:
            wh += policy.sigma_wh_per_km * (segment.distance_m/1000) * edge_standard_error(config.seed, segment, load)
        if not math.isfinite(wh):
            raise ValueError('nonfinite prediction')
        return wh
    return estimate
