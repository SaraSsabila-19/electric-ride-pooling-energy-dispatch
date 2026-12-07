"""Pure candidate scoring, independent of the energy plant and assignment.

All increments compare the candidate plan with the same vehicle's existing
remaining plan. Feasibility is assessed upstream and is identical across arms.
No scientific weights are fixed here; these must be supplied by configuration.
"""
from dataclasses import dataclass
import math

from fleets.config import DispatchParams


@dataclass(frozen=True, slots=True)
class InsertionDelta:
    route_time_s: float
    passenger_ride_s: float
    predicted_energy_wh: float

    def __post_init__(self):
        for name in ("route_time_s", "passenger_ride_s", "predicted_energy_wh"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")


def score_insertion(delta: InsertionDelta, params: DispatchParams) -> float:
    """Score one feasible insertion; lower is better.

    The passenger term is the increment in aggregate remaining onboard time
    over all affected passengers (including the new passenger). Signed
    increments are intentional, e.g. when the route's net energy decreases.
    The two ride-time variants use the same formula and different beta_ride.
    The random placebo needs a separate matched-change policy and is not
    implemented as an arbitrary random score.
    """
    if not isinstance(delta, InsertionDelta) or not isinstance(params, DispatchParams):
        raise TypeError("expected InsertionDelta and DispatchParams")
    if params.gamma != 0:
        raise ValueError("SOC ranking penalty is not defined for these objectives; use gamma=0")
    t = params.beta * delta.route_time_s / params.time_ref_s
    r = params.beta_ride * delta.passenger_ride_s / params.time_ref_s
    e = params.alpha * delta.predicted_energy_wh / params.energy_ref_wh
    name = params.objective
    if name == "time_only":
        if params.beta <= 0 or params.alpha != 0 or params.beta_ride != 0:
            raise ValueError("time_only requires beta>0, alpha=beta_ride=0")
        score = t
    elif name == "time_ride":
        if params.beta <= 0 or params.beta_ride <= 0 or params.alpha != 0:
            raise ValueError("time_ride requires beta,beta_ride>0 and alpha=0")
        score = t + r
    elif name == "energy_weighted":
        if params.alpha <= 0 or params.beta <= 0:
            raise ValueError("energy_weighted requires alpha,beta>0")
        score = t + r + e
    elif name == "energy_only":
        if params.alpha <= 0 or params.beta != 0 or params.beta_ride != 0:
            raise ValueError("energy_only requires alpha>0, beta=beta_ride=0")
        score = e
    else:
        raise ValueError(f"unsupported dispatch objective: {name}")
    if not math.isfinite(score):
        raise ValueError("objective score is not finite")
    return score
