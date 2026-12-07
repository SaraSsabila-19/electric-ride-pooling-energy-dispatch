import unittest

from fleets.config import VehicleParams
from fleets.energy.plant import EnergyPlant
from fleets.vehicle import Vehicle


class FrozenEngineReferenceTests(unittest.TestCase):

    def setUp(self):

        # Frozen UGV physical parameters.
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
        )

        self.vehicle = Vehicle(
            vehicle_id="REFERENCE-001",
            node="A",
            home_node="A",
            soc_wh=9000.0,
            params=self.params,
        )

        # Match frozen engine gravity exactly.
        self.plant = EnergyPlant(
            gravity_m_s2=9.81
        )

    def test_flat_constant_speed_matches_frozen_reference(self):

        distance_m = 1000.0
        duration_s = 100.0
        speed_mps = 10.0

        mass = self.vehicle.mass_kg

        # Frozen engine's flat-road resistance.
        rolling_force = (
            mass * 9.81 * 0.012
        )

        aerodynamic_force = (
            0.5 * 1.23 * 0.50 * 2.0
            * speed_mps**2
        )

        frozen_force = (
            rolling_force + aerodynamic_force
        )

        # Frozen calculate_driving_energy_Wh equation.
        frozen_traction_wh = (
            max(0.0, frozen_force)
            * distance_m
            / (0.90 * 3600.0)
        )

        frozen_auxiliary_wh = (
            50.0 * duration_s / 3600.0
        )

        frozen_total_wh = (
            frozen_traction_wh
            + frozen_auxiliary_wh
        )

        # New independent Energy Plant calculation.
        result = self.plant.calculate_segment(
            self.vehicle,
            distance_m=distance_m,
            duration_s=duration_s,
            speed_start_mps=speed_mps,
            speed_end_mps=speed_mps,
            grade=0.0,
        )

        # Compare individual energy components.
        self.assertAlmostEqual(
            result.traction_energy_wh,
            frozen_traction_wh,
            places=10,
        )

        self.assertAlmostEqual(
            result.auxiliary_energy_wh,
            frozen_auxiliary_wh,
            places=10,
        )

        self.assertAlmostEqual(
            result.net_battery_energy_wh,
            frozen_total_wh,
            places=10,
        )

        # No regenerative braking in reference case.
        self.assertEqual(
            result.regenerative_energy_wh,
            0.0,
        )

        # Calculation must not modify vehicle SOC.
        self.assertEqual(
            self.vehicle.soc_wh,
            9000.0,
        )

        print("\nFROZEN REFERENCE RESULTS")
        print("Rolling force:", rolling_force, "N")
        print("Aerodynamic force:", aerodynamic_force, "N")
        print("Total resistance:", frozen_force, "N")
        print("Frozen traction:", frozen_traction_wh, "Wh")
        print("New traction:", result.traction_energy_wh, "Wh")
        print("Frozen auxiliary:", frozen_auxiliary_wh, "Wh")
        print("New auxiliary:", result.auxiliary_energy_wh, "Wh")
        print("Frozen total:", frozen_total_wh, "Wh")
        print("New total:", result.net_battery_energy_wh, "Wh")
        print(
            "Absolute difference:",
            abs(frozen_total_wh - result.net_battery_energy_wh),
            "Wh",
        )


if __name__ == "__main__":
    unittest.main()
