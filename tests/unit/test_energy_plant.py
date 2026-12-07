import unittest

from fleets.config import VehicleParams
from fleets.energy.plant import EnergyPlant
from fleets.vehicle import Vehicle


def make_vehicle(
    *,
    soc_wh=30000.0,
    eta_regen=0.70,
    regen_power_max_w=30000.0,
    aux_power_w=500.0,
    reserve_fraction=0.20,
    rotational_mass_factor=1.0,
):
    params = VehicleParams(
        mass_empty_kg=1800.0,
        passenger_mass_kg=75.0,
        capacity=4,
        c_rr=0.01,
        rho_air=1.225,
        c_d=0.29,
        frontal_area_m2=2.2,
        eta_drive=0.90,
        eta_regen=eta_regen,
        regen_power_max_w=regen_power_max_w,
        aux_power_w=aux_power_w,
        accel_max=0.8,
        brake_max=1.5,
        battery_wh=60000.0,
        reserve_fraction=reserve_fraction,
        rotational_mass_factor=rotational_mass_factor,
    )

    return Vehicle(
        vehicle_id="EV-001",
        node="A",
        home_node="A",
        soc_wh=soc_wh,
        params=params,
    )


class EnergyPlantTests(unittest.TestCase):

    def setUp(self):
        self.plant = EnergyPlant()
        self.vehicle = make_vehicle()

    def calculate(self, **changes):
        arguments = {
            "distance_m": 1000.0,
            "duration_s": 100.0,
            "speed_start_mps": 10.0,
            "speed_end_mps": 10.0,
            "grade": 0.0,
        }
        arguments.update(changes)

        return self.plant.calculate_segment(
            self.vehicle,
            **arguments,
        )

    def test_flat_constant_speed_reference_equation(self):
        result = self.calculate()

        mass = self.vehicle.mass_kg
        params = self.vehicle.params

        rolling_force = (
            mass * 9.80665 * params.c_rr
        )

        drag_force = (
            0.5
            * params.rho_air
            * params.c_d
            * params.frontal_area_m2
            * 10.0**2
        )

        expected_traction = (
            (rolling_force + drag_force)
            * 1000.0
            / (3600.0 * params.eta_drive)
        )

        expected_auxiliary = (
            params.aux_power_w * 100.0 / 3600.0
        )

        self.assertAlmostEqual(
            result.traction_energy_wh,
            expected_traction,
        )

        self.assertAlmostEqual(
            result.auxiliary_energy_wh,
            expected_auxiliary,
        )

        self.assertAlmostEqual(
            result.net_battery_energy_wh,
            expected_traction + expected_auxiliary,
        )

        self.assertEqual(
            result.regenerative_energy_wh,
            0.0,
        )

    def test_rotational_inertia_increases_acceleration_work(self):
        vehicle = make_vehicle(rotational_mass_factor=1.20)
        v0, v1 = 5.0, 5.15
        result = self.plant.calculate_segment(
            vehicle,
            distance_m=1.5225,
            duration_s=0.30,
            speed_start_mps=v0,
            speed_end_mps=v1,
            grade=0.0,
        )

        translational = (
            0.5 * vehicle.mass_kg * (v1**2 - v0**2)
        )
        rotational = 0.20 * translational

        self.assertAlmostEqual(
            result.translational_kinetic_work_j,
            translational,
        )
        self.assertAlmostEqual(
            result.rotational_kinetic_work_j,
            rotational,
        )
        self.assertAlmostEqual(
            result.kinetic_work_j,
            1.20 * translational,
        )

    def test_rotational_inertia_increases_braking_recovery_potential(self):
        vehicle = make_vehicle(rotational_mass_factor=1.20)
        v0, v1 = 5.0, 4.55
        result = self.plant.calculate_segment(
            vehicle,
            distance_m=1.4325,
            duration_s=0.30,
            speed_start_mps=v0,
            speed_end_mps=v1,
            grade=0.0,
        )

        translational = (
            0.5 * vehicle.mass_kg * (v1**2 - v0**2)
        )
        rotational = 0.20 * translational

        self.assertLess(translational, 0.0)
        self.assertLess(rotational, 0.0)
        self.assertAlmostEqual(
            result.kinetic_work_j,
            1.20 * translational,
        )

    def test_uphill_grade_increases_energy(self):
        flat = self.calculate(grade=0.0)
        uphill = self.calculate(grade=0.10)

        self.assertGreater(
            uphill.net_battery_energy_wh,
            flat.net_battery_energy_wh,
        )

        self.assertGreater(uphill.grade_work_j, 0.0)

    def test_downhill_regeneration_can_increase_soc(self):
        result = self.calculate(grade=-0.10)

        self.assertGreater(
            result.regenerative_energy_wh,
            0.0,
        )

        self.assertLess(
            result.net_battery_energy_wh,
            0.0,
        )

        self.assertGreater(
            result.soc_after_wh,
            result.soc_before_wh,
        )

    def test_regeneration_power_limit(self):
        vehicle = make_vehicle(
            regen_power_max_w=100.0
        )

        result = self.plant.calculate_segment(
            vehicle,
            distance_m=1000.0,
            duration_s=100.0,
            speed_start_mps=10.0,
            speed_end_mps=10.0,
            grade=-0.10,
        )

        limit = 100.0 * 100.0 / 3600.0

        self.assertLessEqual(
            result.regenerative_energy_wh,
            limit + 1e-12,
        )

        self.assertGreater(
            result.regenerative_power_limited_wh,
            0.0,
        )

    def test_zero_regen_efficiency_disables_recovery(self):
        vehicle = make_vehicle(eta_regen=0.0)

        result = self.plant.calculate_segment(
            vehicle,
            distance_m=1000.0,
            duration_s=100.0,
            speed_start_mps=10.0,
            speed_end_mps=10.0,
            grade=-0.10,
        )

        self.assertEqual(
            result.regenerative_energy_wh,
            0.0,
        )

    def test_missing_grade_is_explicitly_assumed_flat(self):
        missing = self.calculate(grade=None)
        flat = self.calculate(grade=0.0)

        self.assertTrue(missing.grade_assumed_flat)
        self.assertFalse(flat.grade_assumed_flat)

        self.assertAlmostEqual(
            missing.net_battery_energy_wh,
            flat.net_battery_energy_wh,
        )

    def test_passenger_load_increases_flat_road_energy(self):
        empty_result = self.calculate()

        self.vehicle.board_passenger("P-001")

        loaded_result = self.calculate()

        self.assertGreater(
            loaded_result.mass_kg,
            empty_result.mass_kg,
        )

        self.assertGreater(
            loaded_result.net_battery_energy_wh,
            empty_result.net_battery_energy_wh,
        )

    def test_calculation_does_not_mutate_vehicle(self):
        original_soc = self.vehicle.soc_wh

        self.calculate(grade=-0.10)

        self.assertEqual(
            self.vehicle.soc_wh,
            original_soc,
        )

    def test_step_updates_vehicle_soc(self):
        original_soc = self.vehicle.soc_wh

        result = self.plant.step(
            self.vehicle,
            distance_m=1000.0,
            duration_s=100.0,
            speed_start_mps=10.0,
            speed_end_mps=10.0,
            grade=0.0,
        )

        self.assertAlmostEqual(
            self.vehicle.soc_wh,
            result.soc_after_wh,
        )

        self.assertNotEqual(
            self.vehicle.soc_wh,
            original_soc,
        )

    def test_energy_deficit_and_reserve_breach_are_recorded(self):
        vehicle = make_vehicle(soc_wh=1.0)

        result = self.plant.calculate_segment(
            vehicle,
            distance_m=1000.0,
            duration_s=100.0,
            speed_start_mps=20.0,
            speed_end_mps=20.0,
            grade=0.0,
        )

        self.assertGreater(result.energy_deficit_wh, 0.0)
        self.assertEqual(result.soc_after_wh, 0.0)
        self.assertTrue(result.reserve_breached)

    def test_full_battery_reports_regeneration_overflow(self):
        vehicle = make_vehicle(soc_wh=60000.0)

        result = self.plant.calculate_segment(
            vehicle,
            distance_m=1000.0,
            duration_s=100.0,
            speed_start_mps=10.0,
            speed_end_mps=10.0,
            grade=-0.10,
        )

        self.assertEqual(result.soc_after_wh, 60000.0)

        self.assertGreater(
            result.battery_overflow_wh,
            0.0,
        )

    def test_invalid_segment_inputs_rejected(self):
        invalid_cases = [
            {"distance_m": -1.0},
            {"distance_m": 0.0},
            {"distance_m": True},
            {"duration_s": 0.0},
            {"duration_s": -1.0},
            {"speed_start_mps": -1.0},
            {"speed_end_mps": float("inf")},
        ]

        for changes in invalid_cases:
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    self.calculate(**changes)

    def test_invalid_grade_rejected(self):
        for grade in (float("nan"), float("inf"), True):
            with self.subTest(grade=grade):
                with self.assertRaises(ValueError):
                    self.calculate(grade=grade)

    def test_wrong_vehicle_type_rejected(self):
        with self.assertRaises(TypeError):
            self.plant.calculate_segment(
                object(),
                distance_m=100.0,
                duration_s=10.0,
                speed_start_mps=5.0,
                speed_end_mps=5.0,
            )


if __name__ == "__main__":
    unittest.main()
