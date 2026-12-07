import unittest

from fleets.config import VehicleParams
from fleets.energy.plant import EnergyPlant
from fleets.vehicle import Vehicle


class EnergyDecompositionTests(unittest.TestCase):

    def setUp(self):

        self.params = VehicleParams(
            mass_empty_kg=825.0,
            passenger_mass_kg=80.0,
            capacity=6,
            c_rr=0.012,
            rho_air=1.23,
            c_d=0.50,
            frontal_area_m2=2.0,
            eta_drive=0.90,
            eta_regen=0.0,
            regen_power_max_w=0.0,
            aux_power_w=50.0,
            accel_max=0.8,
            brake_max=1.5,
            battery_wh=9000.0,
            reserve_fraction=0.20,
            rotational_mass_factor=1.20,
        )

        self.vehicle = Vehicle(
            vehicle_id="DECOMPOSITION-001",
            node="A",
            home_node="A",
            soc_wh=9000.0,
            params=self.params,
        )

        self.plant = EnergyPlant(
            gravity_m_s2=9.81
        )

    def test_acceleration_difference_decomposition(self):

        v0 = 5.0
        acceleration = 0.5
        duration = 0.30

        factor = 1.20
        mass = self.vehicle.mass_kg

        v1 = v0 + acceleration * duration

        distance = (
            0.5 * (v0 + v1) * duration
        )

        # Calculate using the current EnergyPlant.
        result = self.plant.calculate_segment(
            self.vehicle,
            distance_m=distance,
            duration_s=duration,
            speed_start_mps=v0,
            speed_end_mps=v1,
            grade=0.0,
        )

        # 1. Rolling resistance.
        rolling_force = (
            mass * 9.81 * 0.012
        )

        rolling_work = rolling_force * distance

        # 2. Aerodynamic work.
        aero_coefficient = (
            0.5 * 1.23 * 0.50 * 2.0
        )

        aero_start_force = (
            aero_coefficient * v0**2
        )

        aero_mean_force = (
            aero_coefficient
            * 0.5 * (v0**2 + v1**2)
        )

        aero_start_work = (
            aero_start_force * distance
        )

        aero_mean_work = (
            aero_mean_force * distance
        )

        aero_sampling_difference = (
            aero_mean_work - aero_start_work
        )

        # 3. Translational and rotational kinetic-energy contributions.
        delta_kinetic = (
            0.5 * mass * (v1**2 - v0**2)
        )

        rotational_extra = (
            0.5 * mass * (factor - 1.0) * (v1**2 - v0**2)
        )

        # 5. Frozen-engine wheel work uses starting-speed drag.
        frozen_force = (
            rolling_force
            + aero_start_force
            + factor * mass * acceleration
        )

        frozen_work = frozen_force * distance

        # 6. EnergyPlant includes the same rotational factor but uses
        # the documented mean endpoint-speed aerodynamic approximation.
        new_work = result.wheel_work_j

        # The remaining difference is aerodynamic sampling only.
        expected_difference = -aero_sampling_difference
        observed_difference = frozen_work - new_work

        # Verify the kinetic-energy decomposition.
        self.assertAlmostEqual(
            result.translational_kinetic_work_j,
            delta_kinetic,
            places=9,
        )
        self.assertAlmostEqual(
            result.rotational_kinetic_work_j,
            rotational_extra,
            places=9,
        )
        self.assertAlmostEqual(
            result.kinetic_work_j,
            factor * delta_kinetic,
            places=9,
        )
        self.assertAlmostEqual(
            result.rotational_mass_factor,
            factor,
            places=12,
        )

        self.assertAlmostEqual(
            result.rolling_work_j,
            rolling_work,
            places=9,
        )

        self.assertAlmostEqual(
            result.aerodynamic_work_j,
            aero_mean_work,
            places=9,
        )

        self.assertAlmostEqual(
            observed_difference,
            expected_difference,
            places=8,
        )

        # The plant's rotational contribution is now explicitly included.
        self.assertGreater(result.rotational_kinetic_work_j, 0.0)

        # Convert the decomposition into battery Wh.
        conversion = (
            self.params.eta_drive * 3600.0
        )

        print("\nENERGY DECOMPOSITION")
        print("------------------------------")

        print(
            "Rolling work:",
            rolling_work, "J"
        )

        print(
            "Aerodynamic start work:",
            aero_start_work, "J"
        )

        print(
            "Aerodynamic mean work:",
            aero_mean_work, "J"
        )

        print(
            "Aerodynamic sampling difference:",
            aero_sampling_difference, "J"
        )

        print(
            "Translational kinetic energy:",
            delta_kinetic, "J"
        )

        print(
            "Additional rotational energy:",
            result.rotational_kinetic_work_j, "J"
        )

        print(
            "Frozen wheel work:",
            frozen_work, "J"
        )

        print(
            "New wheel work:",
            new_work, "J"
        )

        print(
            "Observed difference:",
            observed_difference, "J"
        )

        print(
            "Expected difference:",
            expected_difference, "J"
        )

        print("\nBATTERY ENERGY DECOMPOSITION")

        print(
            "Rotational contribution:",
            rotational_extra / conversion, "Wh"
        )

        print(
            "Aerodynamic sampling contribution:",
            aero_sampling_difference / conversion,
            "Wh"
        )

        print(
            "Net difference:",
            observed_difference / conversion, "Wh"
        )

        print(
            "SOC unchanged:",
            self.vehicle.soc_wh == 9000.0
        )

        self.assertEqual(
            self.vehicle.soc_wh,
            9000.0,
        )


if __name__ == "__main__":
    unittest.main()
