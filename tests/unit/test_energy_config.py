import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fleets.config import EnergyParams, RunConfig, load_config, save_config
from fleets.energy.predictor import build_predictor
from test_config import make_config


class EnergyConfigurationTests(unittest.TestCase):
    def test_reference_speed_default_is_explicit_and_positive(self):
        params = EnergyParams(
            plant_model="segment_work_v2",
            predictor_model="distance_grade_v1",
            error_model="none",
            error_scale=0.0,
        )
        self.assertEqual(params.predictor_reference_speed_mps, 10.0)

    def test_reference_speed_is_validated(self):
        for value in (0.0, -1.0, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    EnergyParams(
                        plant_model="segment_work_v2",
                        predictor_model="distance_grade_v1",
                        error_model="none",
                        error_scale=0.0,
                        predictor_reference_speed_mps=value,
                    )

    def test_predictor_speed_change_changes_run_fingerprint(self):
        original = make_config()
        changed_energy = replace(
            original.energy,
            predictor_reference_speed_mps=12.0,
        )
        changed = replace(original, energy=changed_energy)
        self.assertNotEqual(original.fingerprint(), changed.fingerprint())

    def test_legacy_config_without_predictor_speed_loads_and_keeps_fingerprint(self):
        data = make_config().to_dict()
        data["vehicle"].pop("rotational_mass_factor", None)
        data["energy"].pop("predictor_reference_speed_mps", None)
        loaded = RunConfig.from_dict(data)
        self.assertEqual(loaded.energy.predictor_reference_speed_mps, 10.0)
        self.assertEqual(
            loaded.fingerprint(),
            "3a03b27ce6b5d6eb1dcdb708963fba64a610db5b5e8c6811f2d8f38b63ffa2a7",
        )

    def test_json_round_trip_preserves_predictor_reference_speed(self):
        original = make_config()
        original = replace(
            original,
            energy=replace(
                original.energy,
                predictor_reference_speed_mps=11.5,
            ),
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "energy-config.json"
            save_config(original, path)
            loaded = load_config(path)
        self.assertEqual(loaded.energy.predictor_reference_speed_mps, 11.5)
        self.assertEqual(loaded.fingerprint(), original.fingerprint())

    def test_predictor_factory_uses_configured_speed(self):
        config = make_config()
        predictor = build_predictor(
            config.energy.predictor_model,
            reference_speed_mps=config.energy.predictor_reference_speed_mps,
        )
        self.assertEqual(predictor.reference_speed_mps, 10.0)


if __name__ == "__main__":
    unittest.main()
