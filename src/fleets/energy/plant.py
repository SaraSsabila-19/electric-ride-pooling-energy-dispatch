"""Physical battery-energy accounting for Fleets vehicle movement."""

from __future__ import annotations

from dataclasses import dataclass
import math

from fleets.vehicle import Vehicle


STANDARD_GRAVITY_M_S2 = 9.80665


def _finite_number(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number")

    return float(value)


def _positive(name: str, value: object) -> float:
    result = _finite_number(name, value)

    if result <= 0:
        raise ValueError(f"{name} must be greater than zero")

    return result


def _nonnegative(name: str, value: object) -> float:
    result = _finite_number(name, value)

    if result < 0:
        raise ValueError(f"{name} must be non-negative")

    return result


@dataclass(frozen=True, slots=True)
class EnergyStepResult:
    """Detailed energy accounting for one road segment."""

    distance_m: float
    duration_s: float
    mass_kg: float

    speed_start_mps: float
    speed_end_mps: float

    grade_fraction: float
    grade_assumed_flat: bool

    rolling_work_j: float
    aerodynamic_work_j: float
    grade_work_j: float
    translational_kinetic_work_j: float
    rotational_kinetic_work_j: float
    kinetic_work_j: float
    rotational_mass_factor: float
    wheel_work_j: float

    traction_energy_wh: float
    regenerative_energy_available_wh: float
    regenerative_energy_wh: float
    regenerative_power_limited_wh: float
    auxiliary_energy_wh: float

    modelled_net_battery_energy_wh: float
    residual_energy_wh: float
    net_battery_energy_wh: float

    soc_before_wh: float
    soc_after_wh: float

    energy_deficit_wh: float
    battery_overflow_wh: float

    reserve_wh: float
    reserve_breached: bool


class EnergyPlant:
    """Calculate actual battery energy consumption.

    The calculation is independent of the dispatch-time predictor.

    Inputs represent one coherent road segment. Distance, duration,
    gradient and endpoint speeds must refer to the same segment.

    Missing elevation is treated as flat and explicitly recorded.

    Aerodynamic work uses the endpoint-speed approximation for
    constant acceleration within a segment.

    Rotational inertia is represented by the vehicle's configurable
    rotational_mass_factor. The default is 1.0 (no rotational increment);
    frozen-engine comparisons may explicitly use 1.20.

    An optional signed battery-side residual can be added to the baseline
    modelled battery energy. Residual sampling and provenance belong to the
    runner/residual model, not to this deterministic plant.

    regenerative_power_max_w is interpreted as a battery-side
    maximum charging power.
    """

    model_id = "segment_work_v2"

    def __init__(
        self,
        gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    ) -> None:

        self.gravity_m_s2 = _positive(
            "gravity_m_s2",
            gravity_m_s2,
        )

    def calculate_segment(
        self,
        vehicle: Vehicle,
        *,
        distance_m: float,
        duration_s: float,
        speed_start_mps: float,
        speed_end_mps: float,
        grade: float | None = None,
        residual_wh: float = 0.0,
    ) -> EnergyStepResult:
        """Calculate segment energy without mutating vehicle state.

        ``residual_wh`` is a signed battery-side plant residual: positive
        values increase consumption and negative values reduce it. Residuals
        should be sampled from a documented empirical source by the runner;
        the plant does not sample random values.
        """

        if not isinstance(vehicle, Vehicle):
            raise TypeError("vehicle must be a Vehicle instance")

        distance = _positive("distance_m", distance_m)
        duration = _positive("duration_s", duration_s)

        v0 = _nonnegative(
            "speed_start_mps",
            speed_start_mps,
        )

        v1 = _nonnegative(
            "speed_end_mps",
            speed_end_mps,
        )

        grade_assumed_flat = grade is None

        grade_value = (
            0.0
            if grade is None
            else _finite_number("grade", grade)
        )
        residual_value = _finite_number("residual_wh", residual_wh)

        params = vehicle.params
        mass = vehicle.mass_kg
        gravity = self.gravity_m_s2

        # Convert signed rise/run into sine and cosine of road angle.
        denominator = math.hypot(1.0, grade_value)

        sin_theta = grade_value / denominator
        cos_theta = 1.0 / denominator

        # 1. Rolling resistance.
        rolling_force_n = (
            mass
            * gravity
            * params.c_rr
            * cos_theta
        )

        rolling_work_j = rolling_force_n * distance

        # 2. Aerodynamic drag.
        # Endpoint-speed approximation for constant acceleration.
        mean_speed_squared = 0.5 * (v0**2 + v1**2)

        aerodynamic_force_n = (
            0.5
            * params.rho_air
            * params.c_d
            * params.frontal_area_m2
            * mean_speed_squared
        )

        aerodynamic_work_j = (
            aerodynamic_force_n * distance
        )

        # 3. Gravitational work.
        grade_force_n = mass * gravity * sin_theta

        grade_work_j = grade_force_n * distance

        # 4. Translational and rotational kinetic-energy changes.
        delta_speed_squared = v1**2 - v0**2
        translational_kinetic_work_j = (
            0.5 * mass * delta_speed_squared
        )
        rotational_kinetic_work_j = (
            0.5
            * mass
            * (params.rotational_mass_factor - 1.0)
            * delta_speed_squared
        )
        kinetic_work_j = math.fsum([
            translational_kinetic_work_j,
            rotational_kinetic_work_j,
        ])

        # Total mechanical work delivered at the wheels.
        wheel_work_j = math.fsum([
            rolling_work_j,
            aerodynamic_work_j,
            grade_work_j,
            kinetic_work_j,
        ])

        # 5. Positive wheel work requires battery energy.
        traction_energy_wh = (
            max(0.0, wheel_work_j)
            / (3600.0 * params.eta_drive)
        )

        # 6. Negative wheel work provides regenerative energy.
        regenerative_available_wh = (
            max(0.0, -wheel_work_j)
            * params.eta_regen
            / 3600.0
        )

        regenerative_power_limit_wh = (
            params.regen_power_max_w
            * duration
            / 3600.0
        )

        regenerative_energy_wh = min(
            regenerative_available_wh,
            regenerative_power_limit_wh,
        )

        regenerative_power_limited_wh = max(
            0.0,
            regenerative_available_wh
            - regenerative_energy_wh,
        )

        # 7. Auxiliary electrical consumption.
        auxiliary_energy_wh = (
            params.aux_power_w * duration / 3600.0
        )

        # Positive means battery discharge.
        modelled_net_battery_energy_wh = (
            traction_energy_wh
            + auxiliary_energy_wh
            - regenerative_energy_wh
        )
        # Positive residual means measured battery energy exceeds the
        # baseline plant estimate; negative residual means it is lower.
        net_battery_energy_wh = (
            modelled_net_battery_energy_wh + residual_value
        )

        # 8. Battery state accounting.
        soc_before = vehicle.soc_wh

        unconstrained_soc = (
            soc_before - net_battery_energy_wh
        )

        energy_deficit_wh = max(
            0.0,
            -unconstrained_soc,
        )

        battery_overflow_wh = max(
            0.0,
            unconstrained_soc - params.battery_wh,
        )

        soc_after = min(
            params.battery_wh,
            max(0.0, unconstrained_soc),
        )

        reserve_wh = (
            params.battery_wh * params.reserve_fraction
        )

        reserve_breached = (
            soc_after < reserve_wh - 1e-12
        )

        return EnergyStepResult(
            distance_m=distance,
            duration_s=duration,
            mass_kg=mass,
            speed_start_mps=v0,
            speed_end_mps=v1,
            grade_fraction=grade_value,
            grade_assumed_flat=grade_assumed_flat,
            rolling_work_j=rolling_work_j,
            aerodynamic_work_j=aerodynamic_work_j,
            grade_work_j=grade_work_j,
            translational_kinetic_work_j=(
                translational_kinetic_work_j
            ),
            rotational_kinetic_work_j=rotational_kinetic_work_j,
            kinetic_work_j=kinetic_work_j,
            rotational_mass_factor=params.rotational_mass_factor,
            wheel_work_j=wheel_work_j,
            traction_energy_wh=traction_energy_wh,
            regenerative_energy_available_wh=(
                regenerative_available_wh
            ),
            regenerative_energy_wh=regenerative_energy_wh,
            regenerative_power_limited_wh=(
                regenerative_power_limited_wh
            ),
            auxiliary_energy_wh=auxiliary_energy_wh,
            modelled_net_battery_energy_wh=(
                modelled_net_battery_energy_wh
            ),
            residual_energy_wh=residual_value,
            net_battery_energy_wh=net_battery_energy_wh,
            soc_before_wh=soc_before,
            soc_after_wh=soc_after,
            energy_deficit_wh=energy_deficit_wh,
            battery_overflow_wh=battery_overflow_wh,
            reserve_wh=reserve_wh,
            reserve_breached=reserve_breached,
        )

    def step(
        self,
        vehicle: Vehicle,
        *,
        distance_m: float,
        duration_s: float,
        speed_start_mps: float,
        speed_end_mps: float,
        grade: float | None = None,
        residual_wh: float = 0.0,
    ) -> EnergyStepResult:
        """Calculate one segment and apply its resulting SOC."""

        result = self.calculate_segment(
            vehicle,
            distance_m=distance_m,
            duration_s=duration_s,
            speed_start_mps=speed_start_mps,
            speed_end_mps=speed_end_mps,
            grade=grade,
            residual_wh=residual_wh,
        )

        vehicle.soc_wh = result.soc_after_wh
        vehicle.validate_soc()

        return result


__all__ = [
    "EnergyPlant",
    "EnergyStepResult",
    "STANDARD_GRAVITY_M_S2",
]
