"""Unit tests for independent Fleets simulation state."""

import unittest
from dataclasses import FrozenInstanceError

from fleets.config import VehicleParams
from fleets.vehicle import Vehicle, PassengerStop
from fleets.state import (
    FleetState,
    derive_stream_seed,
)


def make_params():
    return VehicleParams(
        mass_empty_kg=1500.0,
        passenger_mass_kg=75.0,
        capacity=4,
        c_rr=0.01,
        rho_air=1.225,
        c_d=0.29,
        frontal_area_m2=2.2,
        eta_drive=0.90,
        eta_regen=0.70,
        regen_power_max_w=30000.0,
        aux_power_w=500.0,
        accel_max=1.5,
        brake_max=2.0,
        battery_wh=60000.0,
        reserve_fraction=0.20,
    )


def make_vehicle(vehicle_id="V1"):
    return Vehicle(
        vehicle_id=vehicle_id,
        node=100,
        home_node=100,
        soc_wh=50000.0,
        params=make_params(),
    )


class FleetStateTests(unittest.TestCase):

    def test_empty_fleet(self):
        state = FleetState(seed=123)

        self.assertEqual(state.seed, 123)
        self.assertEqual(state.vehicle_ids, ())
        self.assertEqual(len(state.vehicles), 0)

    def test_add_and_get_vehicle(self):
        state = FleetState(seed=123)
        vehicle = make_vehicle()

        state.add_vehicle(vehicle)

        self.assertIs(state.get_vehicle("V1"), vehicle)
        self.assertEqual(state.vehicle_ids, ("V1",))

    def test_duplicate_vehicle_id_rejected(self):
        state = FleetState(seed=123)

        state.add_vehicle(make_vehicle("V1"))

        with self.assertRaises(ValueError):
            state.add_vehicle(make_vehicle("V1"))

    def test_invalid_vehicle_type_rejected(self):
        state = FleetState(seed=123)

        with self.assertRaises(TypeError):
            state.add_vehicle(object())

    def test_unknown_vehicle_rejected(self):
        state = FleetState(seed=123)

        with self.assertRaises(KeyError):
            state.get_vehicle("UNKNOWN")

    def test_constructor_accepts_vehicle_collection(self):
        state = FleetState(
            seed=123,
            vehicles=[
                make_vehicle("V1"),
                make_vehicle("V2"),
            ],
        )

        self.assertEqual(state.vehicle_ids, ("V1", "V2"))

    def test_vehicle_registry_is_read_only(self):
        state = FleetState(seed=123)
        state.add_vehicle(make_vehicle())

        with self.assertRaises(TypeError):
            state.vehicles["V2"] = make_vehicle("V2")

    def test_seed_validation(self):
        for seed in (-1, True, 1.5, "123"):
            with self.subTest(seed=seed):
                with self.assertRaises(ValueError):
                    FleetState(seed=seed)

    def test_stream_seed_is_repeatable(self):
        a = derive_stream_seed(123, "demand")
        b = derive_stream_seed(123, "demand")

        self.assertEqual(a, b)

    def test_different_streams_have_different_seeds(self):
        a = derive_stream_seed(123, "demand")
        b = derive_stream_seed(123, "dispatch")

        self.assertNotEqual(a, b)

    def test_invalid_stream_name(self):
        state = FleetState(seed=123)

        for name in ("", "  ", None):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    state.rng(name)

    def test_rng_stream_is_persistent(self):
        state = FleetState(seed=123)

        first = state.rng("demand")
        second = state.rng("demand")

        self.assertIs(first, second)

    def test_rng_streams_are_reproducible(self):
        a = FleetState(seed=123)
        b = FleetState(seed=123)

        self.assertEqual(
            [a.rng("demand").random() for _ in range(5)],
            [b.rng("demand").random() for _ in range(5)],
        )

    def test_rng_streams_are_independent(self):
        a = FleetState(seed=123)
        b = FleetState(seed=123)

        a.rng("dispatch").random()

        self.assertEqual(
            a.rng("demand").random(),
            b.rng("demand").random(),
        )

    def test_different_master_seeds_change_stream(self):
        a = FleetState(seed=123)
        b = FleetState(seed=456)

        self.assertNotEqual(
            a.seed_for("demand"),
            b.seed_for("demand"),
        )

    def test_round_robin_cursor(self):
        state = FleetState(seed=123)

        state.set_round_robin_cursor(4)

        self.assertEqual(state.round_robin_cursor, 4)

    def test_invalid_round_robin_cursor(self):
        state = FleetState(seed=123)

        for value in (-1, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    state.set_round_robin_cursor(value)

    def test_snapshot_does_not_share_mutable_vehicle_lists(self):
        vehicle = make_vehicle()

        vehicle.set_stop_plan([
            PassengerStop("R1", "pickup", 101),
            PassengerStop("R1", "dropoff", 102),
        ])

        state = FleetState(seed=123, vehicles=[vehicle])

        snapshot = state.snapshot()

        vehicle.soc_wh = 40000.0
        vehicle.planned_stops.clear()
        vehicle.onboard_request_ids.append("R99")

        saved = snapshot.vehicles[0]

        self.assertEqual(saved.soc_wh, 50000.0)
        self.assertEqual(len(saved.planned_stops), 2)
        self.assertEqual(saved.onboard_request_ids, ())

    def test_snapshot_is_immutable(self):
        state = FleetState(
            seed=123,
            vehicles=[make_vehicle()],
        )

        snapshot = state.snapshot()

        with self.assertRaises(FrozenInstanceError):
            snapshot.seed = 999

        with self.assertRaises(FrozenInstanceError):
            snapshot.vehicles[0].soc_wh = 100.0

    def test_snapshot_contains_rng_state(self):
        state = FleetState(seed=123)

        state.rng("demand").random()
        state.rng("dispatch").random()

        snapshot = state.snapshot()

        names = [name for name, _ in snapshot.rng_states]

        self.assertEqual(names, ["demand", "dispatch"])

    def test_snapshot_records_seed_version(self):
        state = FleetState(seed=123)

        snapshot = state.snapshot()

        self.assertEqual(snapshot.seed, 123)
        self.assertGreaterEqual(
            snapshot.seed_derivation_version, 1
        )


if __name__ == "__main__":
    unittest.main()
