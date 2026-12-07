"""Unit tests for Fleets vehicle state and passenger validation."""

import unittest
from dataclasses import replace

from fleets.config import VehicleParams
from fleets.vehicle import (
    Vehicle,
    PassengerStop,
    stop_plan_masses,
    set_vehicle_stop_plan,
)


def make_params(capacity=4):
    return VehicleParams(
        mass_empty_kg=1500.0,
        passenger_mass_kg=75.0,
        capacity=capacity,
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


def make_vehicle(**kwargs):
    values = dict(
        vehicle_id="V1",
        node=100,
        home_node=100,
        soc_wh=50000.0,
        params=make_params(),
    )
    values.update(kwargs)
    return Vehicle(**values)


class VehicleTests(unittest.TestCase):

    def test_initial_vehicle_state(self):
        vehicle = make_vehicle()

        self.assertEqual(vehicle.passenger_count, 0)
        self.assertEqual(vehicle.available_seats, 4)
        self.assertEqual(vehicle.mass_kg, 1500.0)

    def test_valid_pickup_and_dropoff_plan(self):
        vehicle = make_vehicle()

        stops = [
            PassengerStop("R1", "pickup", 101),
            PassengerStop("R1", "dropoff", 102),
        ]

        masses = stop_plan_masses(vehicle, stops)

        self.assertEqual(masses, (1500.0, 1575.0, 1500.0))

    def test_multiple_passengers_mass(self):
        vehicle = make_vehicle()

        stops = [
            PassengerStop("R1", "pickup", 101),
            PassengerStop("R2", "pickup", 102),
            PassengerStop("R1", "dropoff", 103),
            PassengerStop("R2", "dropoff", 104),
        ]

        masses = stop_plan_masses(vehicle, stops)

        self.assertEqual(
            masses,
            (1500.0, 1575.0, 1650.0, 1575.0, 1500.0),
        )

    def test_existing_passenger_dropoff(self):
        vehicle = make_vehicle(
            onboard_request_ids=["R1"],
            planned_stops=[
                PassengerStop("R1", "dropoff", 105)
            ],
        )

        self.assertEqual(vehicle.passenger_count, 1)
        self.assertEqual(vehicle.mass_kg, 1575.0)

    def test_duplicate_pickup_rejected(self):
        vehicle = make_vehicle()

        stops = [
            PassengerStop("R1", "pickup", 101),
            PassengerStop("R1", "pickup", 102),
            PassengerStop("R1", "dropoff", 103),
        ]

        with self.assertRaises(ValueError):
            stop_plan_masses(vehicle, stops)

    def test_dropoff_before_pickup_rejected(self):
        vehicle = make_vehicle()

        stops = [
            PassengerStop("R1", "dropoff", 101)
        ]

        with self.assertRaises(ValueError):
            stop_plan_masses(vehicle, stops)

    def test_missing_dropoff_rejected(self):
        vehicle = make_vehicle()

        stops = [
            PassengerStop("R1", "pickup", 101)
        ]

        with self.assertRaises(ValueError):
            stop_plan_masses(vehicle, stops)

    def test_capacity_limit(self):
        vehicle = make_vehicle(
            params=make_params(capacity=1)
        )

        stops = [
            PassengerStop("R1", "pickup", 101),
            PassengerStop("R2", "pickup", 102),
            PassengerStop("R1", "dropoff", 103),
            PassengerStop("R2", "dropoff", 104),
        ]

        with self.assertRaises(ValueError):
            stop_plan_masses(vehicle, stops)

    def test_invalid_stop_type(self):
        with self.assertRaises(ValueError):
            PassengerStop("R1", "waiting", 101)

    def test_non_stop_object_rejected(self):
        vehicle = make_vehicle()

        with self.assertRaises(TypeError):
            stop_plan_masses(vehicle, [object()])

    def test_plan_replacement_is_atomic(self):
        vehicle = make_vehicle()

        original = [
            PassengerStop("R1", "pickup", 101),
            PassengerStop("R1", "dropoff", 102),
        ]

        vehicle.set_stop_plan(original)

        invalid = [
            PassengerStop("R2", "pickup", 103),
            PassengerStop("R2", "pickup", 104),
        ]

        with self.assertRaises(ValueError):
            vehicle.set_stop_plan(invalid)

        self.assertEqual(vehicle.planned_stops, original)

    def test_board_and_dropoff(self):
        vehicle = make_vehicle()

        vehicle.board_passenger("R1")

        self.assertEqual(vehicle.passenger_count, 1)
        self.assertEqual(vehicle.mass_kg, 1575.0)

        vehicle.dropoff_passenger("R1")

        self.assertEqual(vehicle.passenger_count, 0)
        self.assertEqual(vehicle.mass_kg, 1500.0)

    def test_duplicate_boarding_rejected(self):
        vehicle = make_vehicle()
        vehicle.board_passenger("R1")

        with self.assertRaises(ValueError):
            vehicle.board_passenger("R1")

    def test_unknown_dropoff_rejected(self):
        vehicle = make_vehicle()

        with self.assertRaises(ValueError):
            vehicle.dropoff_passenger("R99")

    def test_full_vehicle_rejects_boarding(self):
        vehicle = make_vehicle(
            params=make_params(capacity=1)
        )

        vehicle.board_passenger("R1")

        with self.assertRaises(ValueError):
            vehicle.board_passenger("R2")

    def test_duplicate_initial_passengers_rejected(self):
        with self.assertRaises(ValueError):
            make_vehicle(
                onboard_request_ids=["R1", "R1"]
            )

    def test_soc_bounds(self):
        for soc in (-1.0, 60001.0, float("nan"),
                    float("inf"), True):
            with self.subTest(soc=soc):
                with self.assertRaises(ValueError):
                    make_vehicle(soc_wh=soc)

    def test_invalid_initial_passenger_capacity(self):
        with self.assertRaises(ValueError):
            make_vehicle(
                params=make_params(capacity=1),
                onboard_request_ids=["R1", "R2"],
                planned_stops=[
                    PassengerStop("R1", "dropoff", 101),
                    PassengerStop("R2", "dropoff", 102),
                ],
            )

    def test_compatibility_assignment_helper(self):
        vehicle = make_vehicle()

        masses = set_vehicle_stop_plan(
            vehicle,
            [
                PassengerStop("R1", "pickup", 101),
                PassengerStop("R1", "dropoff", 102),
            ],
        )

        self.assertEqual(len(vehicle.planned_stops), 2)
        self.assertEqual(masses[-1], 1500.0)


if __name__ == "__main__":
    unittest.main()
