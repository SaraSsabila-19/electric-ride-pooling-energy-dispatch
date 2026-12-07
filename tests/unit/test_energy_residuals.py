import csv
import hashlib
import random
import tempfile
import unittest
from pathlib import Path

from fleets.config import VehicleParams
from fleets.energy.plant import EnergyPlant
from fleets.energy.predictor import (
    EmpiricalResidualSampler,
    ResidualSource,
    ZeroResidualModel,
    build_residual_model,
)
from fleets.vehicle import Vehicle


def make_vehicle(*, soc_wh=30000.0):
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
        aux_power_w=500.0,
        accel_max=0.8,
        brake_max=1.5,
        battery_wh=60000.0,
        reserve_fraction=0.20,
        rotational_mass_factor=1.0,
    )
    return Vehicle(
        vehicle_id="EV-RES-001", node="A", home_node="A",
        soc_wh=soc_wh, params=params,
    )


class ResidualModelTests(unittest.TestCase):
    def test_zero_residual_model_returns_zero(self):
        model = ZeroResidualModel()
        self.assertEqual(model.sample(scale=0.0), 0.0)
        self.assertEqual(model.sample(scale=2.0), 0.0)

    def test_empirical_sampling_is_reproducible_for_same_seed(self):
        source = ResidualSource(
            source_id="synthetic-unit-test-fixture",
            source_sha256=hashlib.sha256(b"synthetic fixture").hexdigest(),
            value_column="residual_wh",
            row_count=4,
        )
        model = EmpiricalResidualSampler(
            [-2.0, -0.5, 0.5, 2.0], source=source
        )
        rng_a = random.Random(8123)
        rng_b = random.Random(8123)
        draws_a = [model.sample(rng_a) for _ in range(20)]
        draws_b = [model.sample(rng_b) for _ in range(20)]
        self.assertEqual(draws_a, draws_b)

    def test_sampler_requires_named_random_generator_and_valid_scale(self):
        source = ResidualSource(
            source_id="synthetic-unit-test-fixture",
            source_sha256=hashlib.sha256(b"one").hexdigest(),
            value_column="residual_wh",
            row_count=1,
        )
        model = EmpiricalResidualSampler([1.0], source=source)
        with self.assertRaises(TypeError):
            model.sample(None)
        with self.assertRaises(ValueError):
            model.sample(random.Random(1), scale=-1.0)

    def test_scale_factors_apply_linearly(self):
        source = ResidualSource(
            source_id="synthetic-unit-test-fixture",
            source_sha256=hashlib.sha256(b"fixed").hexdigest(),
            value_column="residual_wh",
            row_count=1,
        )
        model = EmpiricalResidualSampler([4.0], source=source)
        for scale, expected in ((0.0, 0.0), (0.5, 2.0), (1.0, 4.0), (2.0, 8.0)):
            with self.subTest(scale=scale):
                self.assertEqual(
                    model.sample(random.Random(1), scale=scale), expected
                )

    def test_csv_loader_records_hash_and_filters_group(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "residuals.csv"
            path.write_text(
                "trip_type,residual_wh\nurban,1.25\nhighway,-0.5\nurban,2.0\n",
                encoding="utf-8",
            )
            expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            model = EmpiricalResidualSampler.from_csv(
                path,
                value_column="residual_wh",
                source_id="synthetic-unit-test-fixture",
                group_column="trip_type",
                group_value="urban",
            )
            manifest = model.manifest()
            self.assertEqual(manifest["source_sha256"], expected_hash)
            self.assertEqual(manifest["row_count"], 2)
            self.assertEqual(manifest["group_value"], "urban")

    def test_csv_loader_rejects_missing_column_and_empty_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "residuals.csv"
            path.write_text("kind,value\na,1.0\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing residual column"):
                EmpiricalResidualSampler.from_csv(
                    path, value_column="residual_wh", source_id="test"
                )
            with self.assertRaisesRegex(ValueError, "No residual observations"):
                EmpiricalResidualSampler.from_csv(
                    path, value_column="value", source_id="test",
                    group_column="kind", group_value="missing",
                )

    def test_empirical_model_requires_source_file_and_identifier(self):
        with self.assertRaises(ValueError):
            build_residual_model("empirical_eved_residual_v1")

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            build_residual_model("made_up_model")


class PlantResidualIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.plant = EnergyPlant()
        self.vehicle = make_vehicle()
        self.segment = dict(
            distance_m=1000.0,
            duration_s=100.0,
            speed_start_mps=10.0,
            speed_end_mps=10.0,
            grade=0.0,
        )

    def test_zero_residual_preserves_baseline_plant_result(self):
        baseline = self.plant.calculate_segment(self.vehicle, **self.segment)
        zero = self.plant.calculate_segment(
            self.vehicle, residual_wh=0.0, **self.segment
        )
        self.assertAlmostEqual(
            zero.net_battery_energy_wh, baseline.net_battery_energy_wh
        )
        self.assertEqual(zero.residual_energy_wh, 0.0)

    def test_positive_residual_increases_battery_consumption(self):
        baseline = self.plant.calculate_segment(self.vehicle, **self.segment)
        adjusted = self.plant.calculate_segment(
            self.vehicle, residual_wh=1.25, **self.segment
        )
        self.assertAlmostEqual(adjusted.modelled_net_battery_energy_wh,
                               baseline.net_battery_energy_wh)
        self.assertAlmostEqual(adjusted.net_battery_energy_wh,
                               baseline.net_battery_energy_wh + 1.25)
        self.assertEqual(adjusted.residual_energy_wh, 1.25)
        self.assertEqual(self.vehicle.soc_wh, 30000.0)

    def test_negative_residual_reduces_battery_consumption(self):
        baseline = self.plant.calculate_segment(self.vehicle, **self.segment)
        adjusted = self.plant.calculate_segment(
            self.vehicle, residual_wh=-0.75, **self.segment
        )
        self.assertAlmostEqual(adjusted.net_battery_energy_wh,
                               baseline.net_battery_energy_wh - 0.75)

    def test_step_applies_residual_to_soc(self):
        before = self.vehicle.soc_wh
        result = self.plant.step(
            self.vehicle, residual_wh=2.0, **self.segment
        )
        self.assertAlmostEqual(
            self.vehicle.soc_wh,
            before - result.net_battery_energy_wh,
        )

    def test_residual_must_be_finite(self):
        for value in (float("nan"), float("inf"), True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.plant.calculate_segment(
                        self.vehicle, residual_wh=value, **self.segment
                    )

    def test_residual_can_be_battery_side_negative_but_soc_is_capped(self):
        vehicle = make_vehicle(soc_wh=60000.0)
        result = self.plant.calculate_segment(
            vehicle, residual_wh=-1000.0, **self.segment
        )
        self.assertEqual(result.soc_after_wh, 60000.0)
        self.assertGreater(result.battery_overflow_wh, 0.0)


if __name__ == "__main__":
    unittest.main()
