"""Tests for reproducible Fleets configuration."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fleets.config import (
    VehicleParams,
    ServiceParams,
    DispatchParams,
    EnergyParams,
    RunConfig,
    load_config,
    save_config,
)


def make_config():
    """Test-only values; not proposed experimental parameters."""

    return RunConfig(
        seed=123,
        vehicle=VehicleParams(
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
        ),
        service=ServiceParams(
            max_wait_s=600.0,
            max_ride_factor=2.0,
            max_extra_ride_s=300.0,
            board_dwell_s=10.0,
            alight_dwell_s=5.0,
            idle_policy="stay",
        ),
        dispatch=DispatchParams(
            window_s=30.0,
            urgent_slack_s=60.0,
            algorithm="greedy",
            objective="time_only",
            alpha=0.0,
            beta=1.0,
            beta_ride=0.0,
            gamma=0.0,
            energy_ref_wh=100.0,
            time_ref_s=600.0,
            max_rounds=6,
        ),
        energy=EnergyParams(
            plant_model="physics",
            predictor_model="physics",
            error_model="none",
            error_scale=0.0,
        ),
        network_path="data/networks/test.graphml",
        demand_spec={"source": "list", "requests": []},
    )


class ConfigurationTests(unittest.TestCase):

    def test_identical_configs_have_identical_fingerprints(self):
        self.assertEqual(
            make_config().fingerprint(),
            make_config().fingerprint(),
        )

    def test_parameter_change_changes_fingerprint(self):
        original = make_config()
        modified = replace(
            original,
            vehicle=replace(original.vehicle, battery_wh=65000.0),
        )
        self.assertNotEqual(original.fingerprint(), modified.fingerprint())

    def test_json_round_trip(self):
        original = make_config()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            save_config(original, path)
            loaded = load_config(path)

        self.assertEqual(original, loaded)
        self.assertEqual(original.fingerprint(), loaded.fingerprint())

    def test_legacy_config_without_rotational_factor_loads(self):
        data = make_config().to_dict()
        data["vehicle"].pop("rotational_mass_factor")

        loaded = RunConfig.from_dict(data)

        self.assertEqual(
            loaded.vehicle.rotational_mass_factor,
            1.0,
        )
        # The default factor preserves the exact pre-field fingerprint.
        self.assertEqual(
            loaded.fingerprint(),
            "3a03b27ce6b5d6eb1dcdb708963fba64a610db5b5e8c6811f2d8f38b63ffa2a7",
        )

    def test_rotational_factor_changes_fingerprint(self):
        original = make_config()
        modified = replace(
            original,
            vehicle=replace(
                original.vehicle,
                rotational_mass_factor=1.20,
            ),
        )
        self.assertNotEqual(
            original.fingerprint(),
            modified.fingerprint(),
        )

    def test_invalid_rotational_mass_factor(self):
        with self.assertRaises(ValueError):
            replace(
                make_config().vehicle,
                rotational_mass_factor=0.99,
            )

    def test_default_clock(self):
        config = make_config()
        self.assertEqual(config.clock, "event")
        self.assertEqual(config.dt_s, 0.30)

    def test_invalid_vehicle_capacity(self):
        with self.assertRaises(ValueError):
            replace(make_config().vehicle, capacity=0)

    def test_invalid_idle_policy(self):
        with self.assertRaises(ValueError):
            replace(make_config().service, idle_policy="unknown")

    def test_invalid_reserve_fraction(self):
        with self.assertRaises(ValueError):
            replace(make_config().vehicle, reserve_fraction=1.0)

    def test_unknown_configuration_field_rejected(self):
        import json

        data = make_config().to_dict()
        data["unexpected_parameter"] = 10

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(data), encoding="utf-8")

            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
