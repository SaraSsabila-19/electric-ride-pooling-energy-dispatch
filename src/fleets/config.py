"""Typed and validated configuration for Fleets simulations."""

from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal
import hashlib
import json
import math


SEED_DERIVATION_VERSION = 1


def _finite(name: str, value: Any) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number")


def _positive(name: str, value: Any) -> None:
    _finite(name, value)
    if value <= 0:
        raise ValueError(f"{name} must be greater than zero")


def _nonnegative(name: str, value: Any) -> None:
    _finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _positive_int(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _nonempty_string(name: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class VehicleParams:
    mass_empty_kg: float
    passenger_mass_kg: float
    capacity: int
    c_rr: float
    rho_air: float
    c_d: float
    frontal_area_m2: float
    eta_drive: float
    eta_regen: float
    regen_power_max_w: float
    aux_power_w: float
    accel_max: float
    brake_max: float
    battery_wh: float
    reserve_fraction: float
    rotational_mass_factor: float = 1.0

    def __post_init__(self):
        for name in (
            "mass_empty_kg", "passenger_mass_kg",
            "rho_air", "c_d", "frontal_area_m2",
            "battery_wh", "accel_max", "brake_max"
        ):
            _positive(name, getattr(self, name))

        _positive_int("capacity", self.capacity)
        _nonnegative("c_rr", self.c_rr)
        _nonnegative("regen_power_max_w", self.regen_power_max_w)
        _nonnegative("aux_power_w", self.aux_power_w)
        _finite("rotational_mass_factor", self.rotational_mass_factor)
        if self.rotational_mass_factor < 1.0:
            raise ValueError("rotational_mass_factor must be at least 1.0")

        if not 0 < self.eta_drive <= 1:
            raise ValueError("eta_drive must be in (0, 1]")

        if not 0 <= self.eta_regen <= 1:
            raise ValueError("eta_regen must be in [0, 1]")

        if not 0 <= self.reserve_fraction < 1:
            raise ValueError("reserve_fraction must be in [0, 1)")


@dataclass(frozen=True)
class ServiceParams:
    max_wait_s: float
    max_ride_factor: float
    max_extra_ride_s: float
    board_dwell_s: float
    alight_dwell_s: float
    idle_policy: Literal["stay", "return_home"]

    def __post_init__(self):
        _positive("max_wait_s", self.max_wait_s)
        _positive("max_ride_factor", self.max_ride_factor)

        for name in ("max_extra_ride_s", "board_dwell_s", "alight_dwell_s"):
            _nonnegative(name, getattr(self, name))

        if self.idle_policy not in ("stay", "return_home"):
            raise ValueError("idle_policy must be stay or return_home")


@dataclass(frozen=True)
class DispatchParams:
    window_s: float
    urgent_slack_s: float
    algorithm: str
    objective: str
    alpha: float
    beta: float
    beta_ride: float
    gamma: float
    energy_ref_wh: float
    time_ref_s: float
    max_rounds: int

    def __post_init__(self):
        _positive("window_s", self.window_s)
        _nonnegative("urgent_slack_s", self.urgent_slack_s)

        _nonempty_string("algorithm", self.algorithm)
        _nonempty_string("objective", self.objective)

        for name in ("alpha", "beta", "beta_ride", "gamma"):
            _nonnegative(name, getattr(self, name))

        _positive("energy_ref_wh", self.energy_ref_wh)
        _positive("time_ref_s", self.time_ref_s)
        _positive_int("max_rounds", self.max_rounds)


@dataclass(frozen=True)
class EnergyParams:
    plant_model: str
    predictor_model: str
    error_model: str
    error_scale: float
    predictor_reference_speed_mps: float = 10.0

    def __post_init__(self):
        for name in ("plant_model", "predictor_model", "error_model"):
            _nonempty_string(name, getattr(self, name))

        _nonnegative("error_scale", self.error_scale)
        _positive(
            "predictor_reference_speed_mps",
            self.predictor_reference_speed_mps,
        )


def _canonical_dumps(value: Any) -> str:
    """Serialize JSON deterministically with 17-digit float precision."""

    if value is None:
        return "null"

    if isinstance(value, bool):
        return "true" if value else "false"

    if isinstance(value, int):
        return str(value)

    if isinstance(value, float):
        _finite("canonical float", value)
        return format(value, ".17g")

    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)

    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical_dumps(x) for x in value) + "]"

    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("Canonical JSON requires string dictionary keys")

        items = sorted(value.items())
        return "{" + ",".join(
            json.dumps(k, ensure_ascii=False) + ":" + _canonical_dumps(v)
            for k, v in items
        ) + "}"

    raise TypeError(f"Unsupported canonical JSON value: {type(value).__name__}")


def _build_nested(cls, data: Any, name: str):
    if not isinstance(data, dict):
        raise ValueError(f"{name} must be a JSON object")

    definitions = {f.name: f for f in fields(cls)}
    expected = set(definitions)
    missing = expected - data.keys()
    unknown = data.keys() - expected

    # A newly added dataclass field with a default remains optional when
    # loading older configuration files. Required fields stay strict.
    required_missing = {
        field_name
        for field_name in missing
        if definitions[field_name].default is MISSING
        and definitions[field_name].default_factory is MISSING
    }

    if required_missing:
        raise ValueError(
            f"{name} missing fields: {sorted(required_missing)}"
        )

    if unknown:
        raise ValueError(f"{name} unknown fields: {sorted(unknown)}")

    return cls(**data)


@dataclass(frozen=True)
class RunConfig:
    seed: int
    vehicle: VehicleParams
    service: ServiceParams
    dispatch: DispatchParams
    energy: EnergyParams
    network_path: str
    demand_spec: dict
    clock: Literal["event", "fixed"] = "event"
    dt_s: float = 0.30

    def __post_init__(self):
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

        for name, cls in (
            ("vehicle", VehicleParams),
            ("service", ServiceParams),
            ("dispatch", DispatchParams),
            ("energy", EnergyParams),
        ):
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"{name} must be a {cls.__name__} instance")

        _nonempty_string("network_path", self.network_path)

        if not isinstance(self.demand_spec, dict):
            raise ValueError("demand_spec must be a dictionary")

        if self.clock not in ("event", "fixed"):
            raise ValueError("clock must be event or fixed")

        _positive("dt_s", self.dt_s)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_canonical_json(self) -> str:
        config_data = self.to_dict()

        # Preserve the pre-rotational-field fingerprint for legacy/default
        # configurations. A non-default factor is fingerprinted explicitly.
        if self.vehicle.rotational_mass_factor == 1.0:
            config_data["vehicle"].pop("rotational_mass_factor", None)
        if self.energy.predictor_reference_speed_mps == 10.0:
            config_data["energy"].pop(
                "predictor_reference_speed_mps", None
            )

        payload = {
            "seed_derivation_version": SEED_DERIVATION_VERSION,
            "config": config_data,
        }
        return _canonical_dumps(payload)

    def fingerprint(self) -> str:
        return hashlib.sha256(
            self.to_canonical_json().encode("utf-8")
        ).hexdigest()

    @classmethod
    def from_dict(cls, data: dict) -> "RunConfig":
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a JSON object")

        required = {
            "seed", "vehicle", "service", "dispatch",
            "energy", "network_path", "demand_spec"
        }
        optional = {"clock", "dt_s"}

        missing = required - data.keys()
        unknown = data.keys() - required - optional

        if missing:
            raise ValueError(f"Configuration missing fields: {sorted(missing)}")

        if unknown:
            raise ValueError(f"Configuration unknown fields: {sorted(unknown)}")

        return cls(
            seed=data["seed"],
            vehicle=_build_nested(VehicleParams, data["vehicle"], "vehicle"),
            service=_build_nested(ServiceParams, data["service"], "service"),
            dispatch=_build_nested(DispatchParams, data["dispatch"], "dispatch"),
            energy=_build_nested(EnergyParams, data["energy"], "energy"),
            network_path=data["network_path"],
            demand_spec=data["demand_spec"],
            clock=data.get("clock", "event"),
            dt_s=data.get("dt_s", 0.30),
        )


def save_config(config: RunConfig, path: str | Path) -> None:
    """Save a validated configuration as JSON."""

    if not isinstance(config, RunConfig):
        raise TypeError("config must be a RunConfig")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    content = json.dumps(
        config.to_dict(),
        sort_keys=True,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    target.write_text(content + "\n", encoding="utf-8")


def load_config(path: str | Path) -> RunConfig:
    """Load and validate a JSON or YAML configuration."""

    source = Path(path)

    if source.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "YAML loading requires PyYAML. JSON loading is available without it."
            ) from exc

        data = yaml.safe_load(source.read_text(encoding="utf-8"))

    else:
        data = json.loads(source.read_text(encoding="utf-8"))

    return RunConfig.from_dict(data)
