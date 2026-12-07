"""Per-run fleet registry, deterministic RNG streams and snapshots."""

from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
import hashlib
import random

from fleets.config import SEED_DERIVATION_VERSION
from fleets.vehicle import PassengerStop, Vehicle, VehicleParams


def _validate_seed(seed: int) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")


def _validate_stream_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("stream name must be a non-empty string")
    return name.strip()


def derive_stream_seed(master_seed: int, stream_name: str) -> int:
    """Derive a stable, independent seed for a named random stream."""

    _validate_seed(master_seed)
    name = _validate_stream_name(stream_name)

    payload = (
        f"fleets-rng-v{SEED_DERIVATION_VERSION}"
        f"\0{master_seed}\0{name}"
    ).encode("utf-8")

    return int.from_bytes(
        hashlib.sha256(payload).digest(),
        byteorder="big",
    )


@dataclass(frozen=True, slots=True)
class VehicleSnapshot:
    """Immutable record of one vehicle's simulation state."""

    vehicle_id: Hashable
    node: Hashable
    home_node: Hashable
    soc_wh: float
    params: VehicleParams
    onboard_request_ids: tuple[Hashable, ...]
    planned_stops: tuple[PassengerStop, ...]
    status: str


@dataclass(frozen=True, slots=True)
class FleetSnapshot:
    """Immutable snapshot of a fleet and its random-generator states."""

    seed: int
    seed_derivation_version: int
    vehicles: tuple[VehicleSnapshot, ...]
    round_robin_cursor: int
    rng_states: tuple[tuple[str, object], ...]


class FleetState:
    """Own the mutable state of one independent simulation run."""

    def __init__(
        self,
        seed: int,
        vehicles: Iterable[Vehicle] = (),
    ) -> None:

        _validate_seed(seed)

        self._seed = seed
        self._vehicles: dict[Hashable, Vehicle] = {}
        self._rngs: dict[str, random.Random] = {}
        self._round_robin_cursor = 0

        for vehicle in vehicles:
            self.add_vehicle(vehicle)

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def vehicles(self) -> Mapping[Hashable, Vehicle]:
        """Read-only view of the vehicle registry."""

        return MappingProxyType(self._vehicles)

    @property
    def vehicle_ids(self) -> tuple[Hashable, ...]:
        return tuple(self._vehicles.keys())

    @property
    def round_robin_cursor(self) -> int:
        return self._round_robin_cursor

    def set_round_robin_cursor(self, cursor: int) -> None:
        if (
            isinstance(cursor, bool)
            or not isinstance(cursor, int)
            or cursor < 0
        ):
            raise ValueError(
                "round-robin cursor must be a non-negative integer"
            )

        self._round_robin_cursor = cursor

    def add_vehicle(self, vehicle: Vehicle) -> None:
        if not isinstance(vehicle, Vehicle):
            raise TypeError("vehicle must be a Vehicle instance")

        vehicle_id = vehicle.vehicle_id

        if vehicle_id in self._vehicles:
            raise ValueError(f"Duplicate vehicle ID: {vehicle_id!r}")

        self._vehicles[vehicle_id] = vehicle

    def get_vehicle(self, vehicle_id: Hashable) -> Vehicle:
        try:
            return self._vehicles[vehicle_id]
        except KeyError:
            raise KeyError(
                f"Unknown vehicle ID: {vehicle_id!r}"
            ) from None

    def seed_for(self, stream_name: str) -> int:
        return derive_stream_seed(self._seed, stream_name)

    def rng(self, stream_name: str) -> random.Random:
        """Return a persistent RNG belonging to this simulation run."""

        name = _validate_stream_name(stream_name)

        if name not in self._rngs:
            self._rngs[name] = random.Random(
                self.seed_for(name)
            )

        return self._rngs[name]

    def snapshot(self) -> FleetSnapshot:
        """Capture an immutable copy of current fleet and RNG state."""

        vehicle_records = tuple(
            VehicleSnapshot(
                vehicle_id=v.vehicle_id,
                node=v.node,
                home_node=v.home_node,
                soc_wh=v.soc_wh,
                params=v.params,
                onboard_request_ids=tuple(v.onboard_request_ids),
                planned_stops=tuple(v.planned_stops),
                status=v.status,
            )
            for v in self._vehicles.values()
        )

        random_states = tuple(
            (name, generator.getstate())
            for name, generator in sorted(self._rngs.items())
        )

        return FleetSnapshot(
            seed=self._seed,
            seed_derivation_version=SEED_DERIVATION_VERSION,
            vehicles=vehicle_records,
            round_robin_cursor=self._round_robin_cursor,
            rng_states=random_states,
        )


__all__ = [
    "FleetState",
    "FleetSnapshot",
    "VehicleSnapshot",
    "derive_stream_seed",
]
