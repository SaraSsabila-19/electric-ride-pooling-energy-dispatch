"""Dispatch-time energy prediction and reproducible plant residual sampling.

The predictor intentionally uses a simple distance-plus-grade approximation.
It is not the physical EnergyPlant and does not model acceleration, stops,
regenerative braking, or battery-state changes.  The plant may receive a
battery-side residual sampled from a calibrated external residual file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import csv
import hashlib
import math
import random
import re

from fleets.energy.plant import STANDARD_GRAVITY_M_S2
from fleets.vehicle import Vehicle


def _finite(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _positive(name: str, value: Any) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be greater than zero")
    return result


def _nonnegative(name: str, value: Any) -> float:
    result = _finite(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _nonempty(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True, slots=True)
class EnergyPrediction:
    """Battery-side energy estimate for one constant-speed road leg."""

    model_id: str
    distance_m: float
    grade_fraction: float
    grade_assumed_flat: bool
    passenger_count: int
    mass_kg: float
    reference_speed_mps: float
    estimated_duration_s: float
    rolling_work_j: float
    aerodynamic_work_j: float
    grade_work_j: float
    wheel_work_j: float
    traction_energy_wh: float
    auxiliary_energy_wh: float
    predicted_energy_wh: float


class DistanceGradePredictor:
    """Simple dispatch-time predictor using distance, grade and load.

    A fixed reference speed converts distance to an estimated duration and
    aerodynamic work.  The predictor assumes constant speed, excludes kinetic
    transients and regenerative braking, and never mutates vehicle SOC.
    """

    model_id = "distance_grade_v1"

    def __init__(
        self,
        *,
        reference_speed_mps: float,
        gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
    ) -> None:
        self.reference_speed_mps = _positive(
            "reference_speed_mps", reference_speed_mps
        )
        self.gravity_m_s2 = _positive("gravity_m_s2", gravity_m_s2)

    def predict_segment(
        self,
        vehicle: Vehicle,
        *,
        distance_m: float,
        grade: float | None,
        passenger_count: int | None = None,
    ) -> EnergyPrediction:
        if not isinstance(vehicle, Vehicle):
            raise TypeError("vehicle must be a Vehicle instance")

        distance = _positive("distance_m", distance_m)
        assumed_flat = grade is None
        grade_value = 0.0 if grade is None else _finite("grade", grade)

        if passenger_count is None:
            passengers = vehicle.passenger_count
        else:
            if (
                isinstance(passenger_count, bool)
                or not isinstance(passenger_count, int)
                or not 0 <= passenger_count <= vehicle.params.capacity
            ):
                raise ValueError(
                    "passenger_count must be an integer within vehicle capacity"
                )
            passengers = passenger_count

        params = vehicle.params
        mass = (
            params.mass_empty_kg
            + params.passenger_mass_kg * passengers
        )
        speed = self.reference_speed_mps
        duration = distance / speed

        # Convert signed rise/run to road-angle sine and cosine.
        denominator = math.hypot(1.0, grade_value)
        sin_theta = grade_value / denominator
        cos_theta = 1.0 / denominator

        rolling_work = (
            mass * self.gravity_m_s2 * params.c_rr
            * cos_theta * distance
        )
        aerodynamic_work = (
            0.5 * params.rho_air * params.c_d
            * params.frontal_area_m2 * speed**2 * distance
        )
        grade_work = (
            mass * self.gravity_m_s2 * sin_theta * distance
        )
        wheel_work = math.fsum(
            (rolling_work, aerodynamic_work, grade_work)
        )

        # The dispatch predictor does not predict regeneration.
        traction_wh = max(0.0, wheel_work) / (
            3600.0 * params.eta_drive
        )
        auxiliary_wh = params.aux_power_w * duration / 3600.0
        predicted_wh = traction_wh + auxiliary_wh

        return EnergyPrediction(
            model_id=self.model_id,
            distance_m=distance,
            grade_fraction=grade_value,
            grade_assumed_flat=assumed_flat,
            passenger_count=passengers,
            mass_kg=mass,
            reference_speed_mps=speed,
            estimated_duration_s=duration,
            rolling_work_j=rolling_work,
            aerodynamic_work_j=aerodynamic_work,
            grade_work_j=grade_work,
            wheel_work_j=wheel_work,
            traction_energy_wh=traction_wh,
            auxiliary_energy_wh=auxiliary_wh,
            predicted_energy_wh=predicted_wh,
        )


def build_predictor(
    model_id: str,
    *,
    reference_speed_mps: float,
    gravity_m_s2: float = STANDARD_GRAVITY_M_S2,
) -> DistanceGradePredictor:
    """Construct the supported distance-plus-grade predictor.

    ``physics`` is accepted as a compatibility alias for configurations
    created before the explicit predictor model identifier was introduced.
    """
    identifier = _nonempty("model_id", model_id)
    if identifier not in (DistanceGradePredictor.model_id, "physics"):
        raise ValueError(f"Unsupported predictor model: {identifier}")
    return DistanceGradePredictor(
        reference_speed_mps=reference_speed_mps,
        gravity_m_s2=gravity_m_s2,
    )


@dataclass(frozen=True, slots=True)
class ResidualSource:
    """Immutable provenance for an empirical residual sample file."""

    source_id: str
    source_sha256: str
    value_column: str
    row_count: int
    group_column: str | None = None
    group_value: str | None = None


class ZeroResidualModel:
    """No-error model; useful for perfect-information control arms."""

    model_id = "none"

    def sample(self, rng: random.Random | None = None, *, scale: float = 0.0) -> float:
        _nonnegative("scale", scale)
        return 0.0


class EmpiricalResidualSampler:
    """Sample battery-side residuals with replacement from a measured CSV.

    Residual convention: residual_wh = measured battery energy - baseline
    plant battery energy. Positive residuals increase plant consumption;
    negative residuals reduce it. The supplied CSV must contain residuals
    produced by a documented eVED fitting/validation pipeline. This class
    does not fit a model or claim that arbitrary/synthetic data are eVED data.
    """

    model_id = "empirical_eved_residual_v1"

    def __init__(self, residuals_wh, *, source: ResidualSource) -> None:
        values = tuple(_finite("residual_wh", value) for value in residuals_wh)
        if not values:
            raise ValueError("At least one empirical residual is required")
        if not isinstance(source, ResidualSource):
            raise TypeError("source must be a ResidualSource")
        _nonempty("source_id", source.source_id)
        _nonempty("value_column", source.value_column)
        if (source.group_column is None) != (source.group_value is None):
            raise ValueError("group_column and group_value must be supplied together")
        if source.group_column is not None:
            _nonempty("group_column", source.group_column)
            _nonempty("group_value", source.group_value)
        if (
            isinstance(source.row_count, bool)
            or not isinstance(source.row_count, int)
            or source.row_count <= 0
        ):
            raise ValueError("source.row_count must be a positive integer")
        if source.row_count != len(values):
            raise ValueError("Residual source row_count does not match samples")
        if not re.fullmatch(r"[0-9a-f]{64}", source.source_sha256):
            raise ValueError("source_sha256 must be a lowercase SHA-256 digest")
        self._residuals_wh = values
        self.source = source

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        value_column: str,
        source_id: str,
        group_column: str | None = None,
        group_value: str | None = None,
    ) -> "EmpiricalResidualSampler":
        source_path = Path(path)
        raw = source_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        values: list[float] = []

        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError("Residual CSV must have a header")
            if value_column not in reader.fieldnames:
                raise ValueError(f"Missing residual column: {value_column}")
            if group_column is not None and group_column not in reader.fieldnames:
                raise ValueError(f"Missing group column: {group_column}")

            for line_number, row in enumerate(reader, start=2):
                if group_column is not None and row.get(group_column) != group_value:
                    continue
                raw_value = row.get(value_column)
                if raw_value is None or not raw_value.strip():
                    raise ValueError(
                        f"Missing residual at CSV line {line_number}"
                    )
                try:
                    values.append(_finite("residual_wh", float(raw_value)))
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid residual at CSV line {line_number}: {exc}"
                    ) from exc

        if not values:
            raise ValueError("No residual observations matched the selection")

        source = ResidualSource(
            source_id=_nonempty("source_id", source_id),
            source_sha256=digest,
            value_column=_nonempty("value_column", value_column),
            row_count=len(values),
            group_column=group_column,
            group_value=group_value,
        )
        return cls(values, source=source)

    def sample(self, rng: random.Random, *, scale: float = 1.0) -> float:
        if not isinstance(rng, random.Random):
            raise TypeError("rng must be random.Random from a named run stream")
        multiplier = _nonnegative("scale", scale)
        return self._residuals_wh[rng.randrange(len(self._residuals_wh))] * multiplier

    def manifest(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "source_id": self.source.source_id,
            "source_sha256": self.source.source_sha256,
            "value_column": self.source.value_column,
            "row_count": self.source.row_count,
            "group_column": self.source.group_column,
            "group_value": self.source.group_value,
            "sampling": "uniform_with_replacement",
        }


def build_residual_model(
    model_id: str,
    *,
    residual_csv: str | Path | None = None,
    value_column: str = "residual_wh",
    source_id: str | None = None,
    group_column: str | None = None,
    group_value: str | None = None,
):
    """Construct a supported plant-residual model from explicit inputs."""
    identifier = _nonempty("model_id", model_id)
    if identifier == ZeroResidualModel.model_id:
        if residual_csv is not None:
            raise ValueError("residual_csv is not used by the 'none' model")
        return ZeroResidualModel()
    if identifier == EmpiricalResidualSampler.model_id:
        if residual_csv is None or source_id is None:
            raise ValueError(
                "empirical_eved_residual_v1 requires residual_csv and source_id"
            )
        return EmpiricalResidualSampler.from_csv(
            residual_csv,
            value_column=value_column,
            source_id=source_id,
            group_column=group_column,
            group_value=group_value,
        )
    raise ValueError(f"Unsupported residual model: {identifier}")


__all__ = [
    "DistanceGradePredictor",
    "EnergyPrediction",
    "build_predictor",
    "ResidualSource",
    "ZeroResidualModel",
    "EmpiricalResidualSampler",
    "build_residual_model",
]
