import unittest

from fleets.config import VehicleParams
from fleets.energy.predictor import DistanceGradePredictor, build_predictor
from fleets.vehicle import Vehicle


def make_vehicle(*, passengers=0, aux_power_w=0.0):
    params = VehicleParams(
        mass_empty_kg=1800.0,
        passenger_mass_kg=75.0,
        capacity=4,
        c_rr=0.01,
        rho_air=1.225,
        c_d=0.29,
        frontal_area_m2=2.2,
        eta_drive=0.90,
        eta_regen=0.70,
        regen_power_max_w=30000.0,
        aux_power_w=aux_power_w,
        accel_max=0.8,
        brake_max=1.5,
        battery_wh=60000.0,
        reserve_fraction=0.20,
        rotational_mass_factor=1.0,
    )
    onboard = [f"P-{i}" for i in range(passengers)]
    return Vehicle(
        vehicle_id="EV-PRED-001",
        node="A",
        home_node="A",
        soc_wh=30000.0,
        params=params,
        onboard_request_ids=onboard,
    )


class DistanceGradePredictorTests(unittest.TestCase):
    def setUp(self):
        self.vehicle = make_vehicle(aux_power_w=500.0)
        self.predictor = DistanceGradePredictor(
            reference_speed_mps=10.0
        )

    def test_prediction_uses_distance_grade_and_reference_speed(self):
        result = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.0
        )
        self.assertEqual(result.model_id, "distance_grade_v1")
        self.assertAlmostEqual(result.estimated_duration_s, 100.0)
        self.assertAlmostEqual(
            result.predicted_energy_wh,
            result.traction_energy_wh + result.auxiliary_energy_wh,
        )
        self.assertGreater(result.predicted_energy_wh, 0.0)

    def test_distance_scaling_is_linear_at_fixed_grade(self):
        one = self.predictor.predict_segment(
            self.vehicle, distance_m=500.0, grade=0.04
        )
        two = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.04
        )
        self.assertAlmostEqual(two.predicted_energy_wh, 2.0 * one.predicted_energy_wh)

    def test_uphill_increases_and_downhill_reduces_prediction(self):
        flat = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.0
        )
        uphill = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.08
        )
        downhill = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=-0.08
        )
        self.assertGreater(uphill.predicted_energy_wh, flat.predicted_energy_wh)
        self.assertLess(downhill.predicted_energy_wh, flat.predicted_energy_wh)

    def test_passenger_count_changes_predicted_mass(self):
        empty = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.03,
            passenger_count=0,
        )
        loaded = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.03,
            passenger_count=3,
        )
        self.assertAlmostEqual(loaded.mass_kg - empty.mass_kg, 225.0)
        self.assertGreater(loaded.predicted_energy_wh, empty.predicted_energy_wh)

    def test_default_passenger_count_uses_current_vehicle_load(self):
        vehicle = make_vehicle()
        vehicle.board_passenger("P-1")
        vehicle.board_passenger("P-2")
        result = self.predictor.predict_segment(
            vehicle, distance_m=1000.0, grade=0.02
        )
        self.assertEqual(result.passenger_count, 2)
        self.assertAlmostEqual(result.mass_kg, vehicle.mass_kg)

    def test_missing_grade_is_explicitly_assumed_flat(self):
        missing = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=None
        )
        flat = self.predictor.predict_segment(
            self.vehicle, distance_m=1000.0, grade=0.0
        )
        self.assertTrue(missing.grade_assumed_flat)
        self.assertFalse(flat.grade_assumed_flat)
        self.assertAlmostEqual(missing.predicted_energy_wh, flat.predicted_energy_wh)

    def test_predictor_does_not_mutate_vehicle(self):
        before = self.vehicle.soc_wh
        self.predictor.predict_segment(
            self.vehicle, distance_m=1200.0, grade=0.05
        )
        self.assertEqual(self.vehicle.soc_wh, before)

    def test_invalid_inputs_rejected(self):
        for distance in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(distance=distance):
                with self.assertRaises(ValueError):
                    self.predictor.predict_segment(
                        self.vehicle, distance_m=distance, grade=0.0
                    )
        for grade in (float("nan"), float("inf"), True):
            with self.subTest(grade=grade):
                with self.assertRaises(ValueError):
                    self.predictor.predict_segment(
                        self.vehicle, distance_m=100.0, grade=grade
                    )
        for count in (-1, 5, 1.5, True):
            with self.subTest(passenger_count=count):
                with self.assertRaises(ValueError):
                    self.predictor.predict_segment(
                        self.vehicle, distance_m=100.0, grade=0.0,
                        passenger_count=count,
                    )

    def test_factory_accepts_explicit_identifier_and_legacy_alias(self):
        explicit = build_predictor(
            "distance_grade_v1", reference_speed_mps=9.0
        )
        legacy = build_predictor("physics", reference_speed_mps=9.0)
        self.assertEqual(explicit.model_id, "distance_grade_v1")
        self.assertEqual(legacy.model_id, "distance_grade_v1")
        with self.assertRaises(ValueError):
            build_predictor("unknown", reference_speed_mps=9.0)

    def test_invalid_predictor_speed_rejected(self):
        for speed in (0.0, -1.0, float("nan"), True):
            with self.subTest(speed=speed):
                with self.assertRaises(ValueError):
                    DistanceGradePredictor(reference_speed_mps=speed)


if __name__ == "__main__":
    unittest.main()
