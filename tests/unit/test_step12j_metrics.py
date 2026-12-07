import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from fleets.metrics import RunMetrics
from fleets.dispatch.insertion import RideRequest
from fleets.energy.plant import EnergyPlant
from fleets.charging import ChargingStation, ChargingPolicy, begin_charge, finish_charge
from test_vehicle import make_vehicle


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.v = make_vehicle(node=0)
        self.m = RunMetrics([self.v], seed=7, config_fingerprint='test')
        self.id = self.v.vehicle_id

    def request(self, rid='r', consent=True, arrival=0):
        self.m.register_request(RideRequest(rid, 0, 1, arrival, consent))

    def pick(self, rid='r', t=0):
        self.m.pickup(self.id, rid, time_s=t)
        self.v.onboard_request_ids.append(rid)

    def drop(self, rid='r', t=100):
        self.m.dropoff(self.id, rid, time_s=t)
        self.v.onboard_request_ids.remove(rid)

    def motion(self, start=0, grade=0, residual=0):
        r = EnergyPlant().step(self.v, distance_m=1000, duration_s=100,
            speed_start_mps=10, speed_end_mps=10, grade=grade, residual_wh=residual)
        self.m.record_motion(self.id, r, start_s=start)
        return r

    def summary(self, t=100):
        return self.m.summary(horizon_s=t, final_vehicles=[self.v])

    def test_empty_denominators(self):
        s=self.summary(0)
        self.assertIsNone(s['completion_rate'])
        self.assertIsNone(s['prediction_rmse_wh'])
        self.assertIsNone(s['battery_wh_per_completed'])

    def test_passenger_service(self):
        self.request(); self.pick(t=10); self.motion(start=10); self.drop(t=110)
        s=self.summary(110)
        self.assertEqual((s['completed'],s['requests'],s['completion_rate']), (1,1,1))
        self.assertEqual(s['wait_s_picked']['mean'],10)
        self.assertEqual(s['ride_s_completed']['mean'],100)
        self.assertEqual(s['passenger_km'],1)

    def test_pooled_motion(self):
        self.request(); self.request('s'); self.pick(); self.pick('s'); self.motion(); self.drop(); self.drop('s')
        s=self.summary()
        self.assertEqual(s['pooled_completed'],2)
        self.assertEqual(s['passenger_km'],2)
        self.assertEqual(s['pooled_vehicle_km'],1)
        self.assertEqual(s['passenger_seconds'],200)

    def test_no_pooling_without_exposure(self):
        self.request(); self.request('s'); self.pick(); self.pick('s'); self.drop(t=0); self.drop('s',t=0)
        self.assertEqual(self.summary(0)['pooled_completed'],0)

    def test_censored_and_rejected(self):
        for r in ('a','b','c'): self.request(r)
        self.pick('a'); self.m.reject('b', time_s=5)
        s=self.summary()
        self.assertEqual((s['onboard_at_end'],s['rejected'],s['unpicked_at_end']), (1,1,1))
        self.assertEqual(s['completion_rate'],0)

    def test_duplicate_request(self):
        self.request()
        with self.assertRaises(ValueError): self.request()

    def test_pickup_before_arrival(self):
        self.request(arrival=5)
        with self.assertRaises(ValueError): self.pick()

    def test_consent(self):
        self.request(consent=False); self.request('s'); self.pick()
        with self.assertRaises(ValueError): self.pick('s')

    def test_dropoff_before_pickup(self):
        self.request()
        with self.assertRaises(ValueError): self.drop()

    def test_motion_energy_balance(self):
        r=self.motion(residual=2)
        s=self.summary()
        self.assertAlmostEqual(s['battery_net_depletion_wh'],r.soc_before_wh-r.soc_after_wh)
        self.assertAlmostEqual(s['plant_net_demand_wh'],r.net_battery_energy_wh)
        self.assertEqual(s['empty_vehicle_km'],1)
        self.assertEqual(s['plant_residual_wh'],2)

    def test_deficit(self):
        self.v.soc_wh=1
        self.m=RunMetrics([self.v],seed=7,config_fingerprint='test')
        r=self.motion()
        s=self.summary()
        self.assertGreater(s['battery_deficit_wh'],0)
        self.assertEqual(s['battery_net_depletion_wh'],1)
        self.assertEqual(s['vehicles_ever_below_reserve'],1)
        self.assertAlmostEqual(r.net_battery_energy_wh-s['battery_deficit_wh'],1)

    def test_overflow(self):
        self.v.soc_wh=self.v.params.battery_wh
        self.m=RunMetrics([self.v],seed=7,config_fingerprint='test')
        self.motion(grade=-.15)
        s=self.summary()
        self.assertGreater(s['battery_overflow_wh'],0)
        self.assertEqual(s['battery_net_depletion_wh'],0)

    def test_stationary(self):
        before=self.v.soc_wh; self.v.soc_wh-=5
        self.m.record_stationary(self.id,start_s=0,duration_s=36,auxiliary_wh=5,soc_before_wh=before,soc_after_wh=self.v.soc_wh)
        s=self.summary(36)
        self.assertEqual(s['auxiliary_wh'],5)
        self.assertEqual(s['stationary_vehicle_seconds'],36)
        self.assertEqual(s['unaccounted_vehicle_seconds'],0)

    def test_charge(self):
        self.v.soc_wh=13000
        self.m=RunMetrics([self.v],seed=7,config_fingerprint='test')
        c=begin_charge(self.v,ChargingStation(0,10000,.8),now_s=0,policy=ChargingPolicy(200,.3,.8))
        finish_charge(self.v,c,now_s=c.end_s)
        self.m.record_charge(c)
        s=self.summary(c.end_s)
        self.assertEqual(s['battery_added_wh'],c.battery_added_wh)
        self.assertEqual(s['grid_charging_wh'],c.grid_energy_wh)
        self.assertEqual(s['battery_net_depletion_wh'],0)
        with self.assertRaises(ValueError): self.m.record_charge(c)

    def test_duplicate_motion(self):
        r=self.motion()
        with self.assertRaises(ValueError): self.m.record_motion(self.id,r,start_s=0)

    def test_missing_grade(self):
        self.motion(grade=None)
        self.assertEqual(self.summary()['missing_grade_km'],1)

    def test_terminal_soc_mismatch(self):
        self.v.soc_wh-=1
        with self.assertRaises(ValueError): self.summary()

    def test_future_request(self):
        self.request(arrival=101)
        with self.assertRaises(ValueError): self.summary()

    def test_prediction_errors(self):
        self.m.record_prediction('a',predicted_wh=10,reference_wh=12)
        self.m.record_prediction('b',predicted_wh=-1,reference_wh=-3)
        s=self.summary()
        self.assertEqual((s['prediction_bias_wh'],s['prediction_mae_wh'],s['prediction_rmse_wh']), (0,2,2))
        with self.assertRaises(ValueError): self.m.record_prediction('a',predicted_wh=1,reference_wh=1)

    def test_dispatch_diagnostics(self):
        self.m.record_dispatch_round(time_s=0,assignments=1,maximum_matches=2,feasible_pairs=3)
        s=self.summary()
        self.assertEqual(s['dispatch_assignments'],1)
        self.assertEqual(s['dispatch_maximum_matches'],2)
        with self.assertRaises(ValueError): self.m.record_dispatch_round(time_s=1,assignments=3,maximum_matches=2,feasible_pairs=3)

    def test_export_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.json'
            self.m.write_summary(p,horizon_s=100,final_vehicles=[self.v])
            self.assertEqual(json.loads(p.read_text()),self.summary())
            with self.assertRaises(FileExistsError): self.m.write_summary(p,horizon_s=100,final_vehicles=[self.v])

    def test_invalid_plant_result_no_mutation(self):
        r=EnergyPlant().calculate_segment(self.v,distance_m=1000,duration_s=100,speed_start_mps=10,speed_end_mps=10)
        with self.assertRaises(ValueError): self.m.record_motion(self.id,replace(r,traction_energy_wh=-1),start_s=0)
        self.assertEqual(self.summary()['vehicle_km'],0)
