"""Opt-in, stop-to-stop motion for engineering verification (STEP14).

All edges start/end at rest. This is not a calibrated urban driving model.
"""
from dataclasses import dataclass
import math
from fleets.network import RoadNetwork, RoadSegment


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


@dataclass(frozen=True)
class MotionSlice:
    duration_s: float
    distance_m: float
    speed_start_mps: float
    speed_end_mps: float


@dataclass(frozen=True)
class MotionProfile:
    distance_m: float
    peak_speed_mps: float
    accel_s: float
    cruise_s: float
    brake_s: float

    @property
    def duration_s(self):
        return math.fsum((self.accel_s, self.cruise_s, self.brake_s))

    def slices(self, elapsed_s=None, *, max_step_s=1.0):
        """Integrate prefix of profile, with constant acceleration in each slice."""
        step = _positive(max_step_s, 'max_step_s')
        elapsed = self.duration_s if elapsed_s is None else float(elapsed_s)
        if not math.isfinite(elapsed) or elapsed < 0 or elapsed > self.duration_s + 1e-8:
            raise ValueError('elapsed outside profile')
        elapsed = min(elapsed, self.duration_s)
        remaining = elapsed
        for duration, start, end in ((self.accel_s, 0., self.peak_speed_mps),
                                    (self.cruise_s, self.peak_speed_mps, self.peak_speed_mps),
                                    (self.brake_s, self.peak_speed_mps, 0.)):
            if duration <= 0 or remaining <= 0:
                continue
            limit = min(duration, remaining)
            count = max(1, math.ceil(duration / step))
            for i in range(count):
                t0, t1 = duration*i/count, min(limit, duration*(i+1)/count)
                if t1 <= t0:
                    break
                v0 = start + (end-start)*(t0/duration)
                v1 = start + (end-start)*(t1/duration)
                yield MotionSlice(t1-t0, (v0+v1)*.5*(t1-t0), v0, v1)
            remaining = max(0., remaining-limit)


def stop_to_stop(distance_m, speed_cap_mps, accel_mps2, brake_mps2):
    d = _positive(distance_m, 'distance_m')
    cap = _positive(speed_cap_mps, 'speed_cap_mps')
    a = _positive(accel_mps2, 'accel_mps2')
    b = _positive(brake_mps2, 'brake_mps2')
    inv = 1/a + 1/b
    peak = min(cap, math.sqrt(2*d/inv))
    cruise = max(0., d - .5*peak**2*inv)/peak if peak == cap else 0.
    return MotionProfile(d, peak, peak/a, cruise, peak/b)


class StopToStopNetwork(RoadNetwork):
    """Road timing and motion share exactly the same speed-cap profile.

    Graph ownership/caching contract is inherited from RoadNetwork; do not
    mutate graph attributes during a run. No real-world stop frequency claim.
    """
    def __init__(self, graph, default_speed_kph=22., *, accel_mps2, brake_mps2, max_step_s=1.):
        self._motion_parameters = (_positive(accel_mps2,'accel_mps2'),
                                   _positive(brake_mps2,'brake_mps2'),
                                   _positive(max_step_s,'max_step_s'))
        super().__init__(graph, default_speed_kph)

    @property
    def motion_parameters(self):
        return self._motion_parameters

    def _profile(self, attrs):
        a,b,_ = self.motion_parameters
        return stop_to_stop(attrs['length'], self._speed_kph(attrs.get('maxspeed'))/3.6, a,b)

    def _travel_time_for_attrs(self, attrs):
        return self._profile(attrs).duration_s

    def profile_for(self, segment: RoadSegment):
        attrs = (self.graph[segment.source][segment.target][segment.edge_key]
                 if self.graph.is_multigraph() else self.graph[segment.source][segment.target])
        p = self._profile(attrs)
        if not math.isclose(p.distance_m, segment.distance_m, rel_tol=1e-12) or not math.isclose(p.duration_s, segment.travel_time_s, rel_tol=1e-12):
            raise ValueError('motion profile differs from selected route edge')
        return p
