import unittest

from fleets.config import VehicleParams
from fleets.energy.plant import EnergyPlant
from fleets.vehicle import Vehicle


class MotionReferenceTests(unittest.TestCase):

    G = 9.81
    C_RR = 0.012
    RHO = 1.23
    C_D = 0.50
    AREA = 2.0
    ETA = 0.90
    ROTATIONAL_FACTOR = 1.20
    AUX_POWER_W = 50.0

    def setUp(self):

        params = VehicleParams(
            mass_empty_kg=825.0,
            passenger_mass_kg=80.0,
            capacity=6,
            c_rr=self.C_RR,
            rho_air=self.RHO,
            c_d=self.C_D,
            frontal_area_m2=self.AREA,
            eta_drive=self.ETA,
            eta_regen=0.0,
            regen_power_max_w=0.0,
            aux_power_w=self.AUX_POWER_W,
            accel_max=0.8,
            brake_max=1.5,
            battery_wh=9000.0,
            reserve_fraction=0.20,
            rotational_mass_factor=self.ROTATIONAL_FACTOR,
        )

        self.vehicle = Vehicle(
            vehicle_id="MOTION-REFERENCE-001",
            node="A",
            home_node="A",
            soc_wh=9000.0,
            params=params,
        )

        self.plant = EnergyPlant(
            gravity_m_s2=self.G
        )

    def frozen_reference(
        self,
        speed_start,
        acceleration,
        distance,
        duration,
    ):

        mass = self.vehicle.mass_kg

        # Frozen engine resistance at starting speed.
        rolling_force = (
            mass * self.G * self.C_RR
        )

        aerodynamic_force = (
            0.5 * self.RHO
            * self.C_D * self.AREA
            * speed_start**2
        )

        resistance = (
            rolling_force + aerodynamic_force
        )

        # Frozen engine includes rotational inertia.
        effective_mass = (
            self.ROTATIONAL_FACTOR * mass
        )

        wheel_force = (
            resistance
            + effective_mass * acceleration
        )

        traction_wh = (
            max(0.0, wheel_force)
            * distance
            / (self.ETA * 3600.0)
        )

        auxiliary_wh = (
            self.AUX_POWER_W
            * duration / 3600.0
        )

        return {
            "rolling_force_n": rolling_force,
            "aerodynamic_force_n": aerodynamic_force,
            "resistance_n": resistance,
            "wheel_force_n": wheel_force,
            "traction_wh": traction_wh,
            "auxiliary_wh": auxiliary_wh,
            "total_wh": traction_wh + auxiliary_wh,
        }

    def test_acceleration_energy_difference(self):

        print("\nACCELERATION REFERENCE")

        v0 = 5.0
        acceleration = 0.5
        duration = 0.30

        v1 = v0 + acceleration * duration

        distance = (
            0.5 * (v0 + v1) * duration
        )

        frozen = self.frozen_reference(
            speed_start=v0,
            acceleration=acceleration,
            distance=distance,
            duration=duration,
        )

        new = self.plant.calculate_segment(
            self.vehicle,
            distance_m=distance,
            duration_s=duration,
            speed_start_mps=v0,
            speed_end_mps=v1,
            grade=0.0,
        )

        self.assertGreater(
            frozen["wheel_force_n"],
            0.0,
        )

        self.assertGreater(
            new.wheel_work_j,
            0.0,
        )

        # Both models now include the same rotational mass factor.
        translational_kinetic = (
            0.5
            * self.vehicle.mass_kg
            * (v1**2 - v0**2)
        )
        rotational_kinetic = (
            (self.ROTATIONAL_FACTOR - 1.0)
            * translational_kinetic
        )

        self.assertAlmostEqual(
            new.translational_kinetic_work_j,
            translational_kinetic,
            places=10,
        )
        self.assertAlmostEqual(
            new.rotational_kinetic_work_j,
            rotational_kinetic,
            places=10,
        )
        self.assertAlmostEqual(
            new.kinetic_work_j,
            self.ROTATIONAL_FACTOR * translational_kinetic,
            places=10,
        )

        # The remaining difference is the frozen model's starting-speed
        # drag versus EnergyPlant's mean endpoint-speed approximation.
        aero_coefficient = (
            0.5 * self.RHO * self.C_D * self.AREA
        )
        start_aero_work = aero_coefficient * v0**2 * distance
        mean_aero_work = (
            aero_coefficient
            * 0.5 * (v0**2 + v1**2)
            * distance
        )
        expected_difference = (
            start_aero_work - mean_aero_work
        ) / (self.ETA * 3600.0)

        self.assertLess(
            frozen["traction_wh"],
            new.traction_energy_wh,
        )
        self.assertAlmostEqual(
            frozen["traction_wh"] - new.traction_energy_wh,
            expected_difference,
            places=10,
        )

        self.assertEqual(
            self.vehicle.soc_wh,
            9000.0,
        )

        print("Starting speed:", v0, "m/s")
        print("Final speed:", v1, "m/s")
        print("Acceleration:", acceleration, "m/s2")
        print("Distance:", distance, "m")
        print(
            "Frozen traction:",
            frozen["traction_wh"], "Wh"
        )
        print(
            "New traction:",
            new.traction_energy_wh, "Wh"
        )
        print(
            "Frozen total:",
            frozen["total_wh"], "Wh"
        )
        print(
            "New total:",
            new.net_battery_energy_wh, "Wh"
        )
        print(
            "Traction difference:",
            expected_difference, "Wh"
        )

    def test_strong_braking_energy_accounting(self):

        print("\nBRAKING REFERENCE")

        v0 = 5.0
        deceleration = -1.5
        duration = 0.30

        v1 = v0 + deceleration * duration

        distance = (
            0.5 * (v0 + v1) * duration
        )

        frozen = self.frozen_reference(
            speed_start=v0,
            acceleration=deceleration,
            distance=distance,
            duration=duration,
        )

        new = self.plant.calculate_segment(
            self.vehicle,
            distance_m=distance,
            duration_s=duration,
            speed_start_mps=v0,
            speed_end_mps=v1,
            grade=0.0,
        )

        # Both approaches should produce zero traction
        # energy for this strong-braking segment.
        self.assertLess(
            frozen["wheel_force_n"],
            0.0,
        )

        self.assertLess(
            new.wheel_work_j,
            0.0,
        )

        self.assertEqual(
            frozen["traction_wh"],
            0.0,
        )

        self.assertEqual(
            new.traction_energy_wh,
            0.0,
        )

        # Regeneration is disabled in this reference.
        self.assertEqual(
            new.regenerative_energy_wh,
            0.0,
        )

        self.assertAlmostEqual(
            new.net_battery_energy_wh,
            frozen["auxiliary_wh"],
            places=10,
        )

        self.assertEqual(
            self.vehicle.soc_wh,
            9000.0,
        )

        print("Starting speed:", v0, "m/s")
        print("Final speed:", v1, "m/s")
        print("Deceleration:", deceleration, "m/s2")
        print("Distance:", distance, "m")
        print(
            "Frozen wheel force:",
            frozen["wheel_force_n"], "N"
        )
        print(
            "New wheel work:",
            new.wheel_work_j, "J"
        )
        print(
            "Frozen total:",
            frozen["total_wh"], "Wh"
        )
        print(
            "New total:",
            new.net_battery_energy_wh, "Wh"
        )
        print(
            "Regenerative energy:",
            new.regenerative_energy_wh, "Wh"
        )


if __name__ == "__main__":
    unittest.main()
