"""Electric vehicle state, passenger capacity and stop-plan validation."""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
import math
from typing import Literal

from fleets.config import VehicleParams


StopKind = Literal["pickup", "dropoff"]


def _require_hashable(name: str, value: object) -> None:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{name} must be a valid identifier")

    if isinstance(value, str) and not value.strip():
        raise ValueError(f"{name} cannot be empty")

    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be hashable") from exc


def _finite_number(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be finite")

    return float(value)


@dataclass(frozen=True, slots=True)
class PassengerStop:
    """A passenger pickup or drop-off at a network node."""

    request_id: Hashable
    kind: StopKind
    node: Hashable

    def __post_init__(self):
        _require_hashable("request_id", self.request_id)
        _require_hashable("node", self.node)

        if self.kind not in ("pickup", "dropoff"):
            raise ValueError("kind must be pickup or dropoff")


@dataclass
class Vehicle:
    """Mutable operating state of one electric vehicle."""

    vehicle_id: Hashable
    node: Hashable
    home_node: Hashable
    soc_wh: float
    params: VehicleParams

    onboard_request_ids: list[Hashable] = field(
        default_factory=list
    )

    planned_stops: list[PassengerStop] = field(
        default_factory=list
    )

    status: str = "idle"

    def __post_init__(self):
        _require_hashable("vehicle_id", self.vehicle_id)
        _require_hashable("node", self.node)
        _require_hashable("home_node", self.home_node)

        if not isinstance(self.params, VehicleParams):
            raise TypeError("params must be VehicleParams")

        if not isinstance(self.status, str) or not self.status.strip():
            raise ValueError("status must be a non-empty string")

        self.soc_wh = _finite_number("soc_wh", self.soc_wh)

        self.validate_soc()

        self.onboard_request_ids = list(
            self.onboard_request_ids
        )

        for request_id in self.onboard_request_ids:
            _require_hashable("onboard request_id", request_id)

        if len(set(self.onboard_request_ids)) != len(
            self.onboard_request_ids
        ):
            raise ValueError("Duplicate onboard passengers")

        if len(self.onboard_request_ids) > self.params.capacity:
            raise ValueError("Vehicle exceeds passenger capacity")

        self.planned_stops = list(self.planned_stops)

        # Validate the initial plan before accepting vehicle state.
        stop_plan_masses(self, self.planned_stops)

    @property
    def passenger_count(self) -> int:
        return len(self.onboard_request_ids)

    @property
    def available_seats(self) -> int:
        return self.params.capacity - self.passenger_count

    @property
    def mass_kg(self) -> float:
        return (
            self.params.mass_empty_kg
            + self.params.passenger_mass_kg * self.passenger_count
        )

    def validate_soc(self) -> None:
        if not 0.0 <= self.soc_wh <= self.params.battery_wh:
            raise ValueError(
                "SOC must remain within battery capacity"
            )

    def set_stop_plan(self, stops) -> tuple[float, ...]:
        """Validate first; replace the existing plan only on success."""

        candidate = list(stops)
        masses = stop_plan_masses(self, candidate)

        self.planned_stops = candidate

        return masses

    def board_passenger(self, request_id: Hashable) -> None:
        """Add one passenger if capacity and identity checks pass."""

        _require_hashable("request_id", request_id)

        if request_id in self.onboard_request_ids:
            raise ValueError("Passenger is already onboard")

        if self.passenger_count >= self.params.capacity:
            raise ValueError("Vehicle passenger capacity exceeded")

        self.onboard_request_ids.append(request_id)

    def dropoff_passenger(self, request_id: Hashable) -> None:
        """Remove a passenger who is currently onboard."""

        if request_id not in self.onboard_request_ids:
            raise ValueError("Passenger is not onboard")

        self.onboard_request_ids.remove(request_id)


def stop_plan_masses(
    vehicle: Vehicle,
    stops,
) -> tuple[float, ...]:
    """Validate passenger sequence and calculate mass for each leg.

    The first value represents current vehicle mass.
    Each subsequent value represents mass after the corresponding stop.

    All existing and newly picked-up passengers must have
    corresponding drop-off stops.
    """

    if not isinstance(vehicle, Vehicle):
        raise TypeError("vehicle must be a Vehicle instance")

    try:
        candidate = list(stops)
    except TypeError as exc:
        raise TypeError("stops must be iterable") from exc

    onboard = set(vehicle.onboard_request_ids)

    if len(onboard) != vehicle.passenger_count:
        raise ValueError("Duplicate onboard request identifiers")

    if len(onboard) > vehicle.params.capacity:
        raise ValueError("Vehicle exceeds passenger capacity")

    seen_pickups = set(onboard)

    masses = [
        vehicle.params.mass_empty_kg
        + vehicle.params.passenger_mass_kg * len(onboard)
    ]

    for stop in candidate:

        if not isinstance(stop, PassengerStop):
            raise TypeError(
                "Every planned stop must be a PassengerStop"
            )

        request_id = stop.request_id

        if stop.kind == "pickup":

            if request_id in seen_pickups:
                raise ValueError(
                    f"Repeated pickup for request {request_id}"
                )

            if len(onboard) >= vehicle.params.capacity:
                raise ValueError(
                    f"Pickup {request_id} exceeds vehicle capacity"
                )

            seen_pickups.add(request_id)
            onboard.add(request_id)

        else:

            if request_id not in onboard:
                raise ValueError(
                    f"Request {request_id} cannot be dropped "
                    "off before pickup or more than once"
                )

            onboard.remove(request_id)

        masses.append(
            vehicle.params.mass_empty_kg
            + vehicle.params.passenger_mass_kg * len(onboard)
        )

    if onboard:
        raise ValueError(
            f"Missing drop-off stops: {sorted(map(str, onboard))}"
        )

    return tuple(masses)


def set_vehicle_stop_plan(
    vehicle: Vehicle,
    stops,
) -> tuple[float, ...]:
    """Compatibility helper for assigning a validated stop plan."""

    return vehicle.set_stop_plan(stops)
