import random
import unittest
from dataclasses import replace
from types import SimpleNamespace
from fleets.dispatch.placebo import PlaceboPolicy, calibration_probability, _alternative, _change_count
from fleets.dispatch.dispatcher import propose_round, apply_round
from fleets.energy.information import InformationPolicy
from fleets.runner import run_simulation
from fleets.state import FleetState
from fleets.vehicle import Vehicle
from fleets.dispatch.insertion import RideRequest
from fleets.charging import ChargingStation, ChargingPolicy
from test_step15_information import setup


def fixture(*, hill=True, seed=123, policy=None, information=InformationPolicy('oracle'), trace=True):
    c,n=setup(False,hill,'time_ride',seed)
    fleet=FleetState(c.seed,[Vehicle(k,k,k,50000,c.vehicle) for k in ('A','B')])
    return run_simulation(c,fleet,n,[RideRequest('r','P','D',0,True)],horizon_s=150,
        stations=[ChargingStation('P',36000,.9)],charging_policy=ChargingPolicy(250,.25,.8),
        trace=trace,information_policy=information,placebo_policy=policy)


def selected(r):
    return [e['vehicle_id'] for e in r.events if e['kind']=='assignment']


def target():
    c,_=setup(False,True,'energy_weighted')
    return c.dispatch


def apply_policy(p):
    return PlaceboPolicy('apply',p,'synthetic-test-only')


class PlaceboTests(unittest.TestCase):
    def test_invalid_policy(self):
        for args in [('invalid',),('apply',),('apply',True,'id'),('apply',-1,'id'),('apply',1.1,'id'),('apply',float('nan'),'id'),('apply',0,' '),('apply',0,'id',target()),('calibrate',0),('calibrate',)]:
            with self.subTest(args=args),self.assertRaises(ValueError): PlaceboPolicy(*args)
        with self.assertRaises(ValueError): PlaceboPolicy('calibrate',target_dispatch=replace(target(),algorithm='greedy'))

    def test_calibration_does_not_change_baseline(self):
        base=fixture(); shadow=fixture(policy=PlaceboPolicy('calibrate',target_dispatch=target()))
        self.assertEqual(base.events,tuple(e for e in shadow.events if e['kind']!='placebo_round'))
        self.assertEqual(base.summary,{k:v for k,v in shadow.summary.items() if not k.startswith('placebo_')})
        self.assertEqual(shadow.summary['placebo_diagnostics']['energy_changed_rounds'],1)
        self.assertEqual(shadow.summary['placebo_diagnostics']['eligible_rounds'],1)
        self.assertEqual(selected(shadow),['A'])

    def test_flat_calibration(self):
        r=fixture(hill=False,policy=PlaceboPolicy('calibrate',target_dispatch=target()))
        self.assertEqual(r.summary['placebo_diagnostics']['energy_changed_rounds'],0)
        self.assertEqual(r.summary['placebo_diagnostics']['eligible_rounds'],1)

    def test_pool_calibration_counts(self):
        p=PlaceboPolicy('calibrate',target_dispatch=target())
        self.assertEqual(calibration_probability([fixture(policy=p).summary,fixture(hill=False,policy=p).summary]),.5)
        with self.assertRaises(ValueError): calibration_probability([])
        with self.assertRaises(ValueError): calibration_probability([fixture(policy=apply_policy(.5)).summary])

    def test_mixed_calibration_rejected(self):
        p=PlaceboPolicy('calibrate',target_dispatch=target())
        a=fixture(policy=p).summary
        b=fixture(policy=p,information=InformationPolicy('physics')).summary
        with self.assertRaisesRegex(ValueError,'mixed calibration'):calibration_probability([a,b])

    def test_zero_probability_is_baseline(self):
        a,b=fixture(),fixture(policy=apply_policy(0))
        self.assertEqual(a.events,tuple(e for e in b.events if e['kind']!='placebo_round'))
        self.assertEqual(a.summary,{k:v for k,v in b.summary.items() if not k.startswith('placebo_')})
        self.assertEqual(b.summary['placebo_diagnostics']['eligible_change_rate'],0)

    def test_one_probability_always_changes_eligible(self):
        a=fixture(policy=apply_policy(1))
        self.assertEqual(selected(a),['B'])
        self.assertEqual(a.summary['placebo_diagnostics']['eligible_change_rate'],1)
        self.assertEqual(a.summary['completed'],1)
        self.assertEqual(a.summary['dispatch_feasible_pairs'],fixture().summary['dispatch_feasible_pairs'])

    def test_apply_independent_of_energy_scores(self):
        a=fixture(policy=apply_policy(1)); b=fixture(policy=apply_policy(1),information=InformationPolicy('degraded_oracle',10000))
        self.assertEqual(a.events,b.events)
        self.assertEqual(a.summary['battery_net_depletion_wh'],b.summary['battery_net_depletion_wh'])
        self.assertNotEqual(a.summary['prediction_mae_wh'],b.summary['prediction_mae_wh'])

    def test_replay_and_no_global_random(self):
        before=random.getstate(); a=fixture(policy=apply_policy(.5)); b=fixture(policy=apply_policy(.5))
        self.assertEqual(before,random.getstate()); self.assertEqual(a,b)
        self.assertNotEqual(a.summary['placebo_fingerprint'],fixture(policy=apply_policy(.6)).summary['placebo_fingerprint'])

    def test_seeded_gate_frequency(self):
        n=200; changes=sum(fixture(seed=i,policy=apply_policy(.35),trace=False).summary['placebo_diagnostics']['placebo_changed_rounds'] for i in range(n))
        self.assertTrue(45 <= changes <= 95,changes)

    def proposal(self, *, filt=None, policy=None, pending=True, vehicles=('A','B'), dispatch=None):
        c,n=setup(False,True,'time_ride')
        vs=[Vehicle(k,k,k,50000,c.vehicle) for k in vehicles]
        r=RideRequest('r','P','D',0,True)
        p=propose_round(vs,[r] if pending else [],available_vehicle_ids=vehicles,requests={},onboard_pickup_s={},network=n,service=c.service,dispatch=dispatch or c.dispatch,now_s=0,
            edge_predictor=lambda v,s,n:s.distance_m, tie_seed=42,common_filter=filt,placebo_policy=policy,placebo_seed=43 if policy else None)
        return p,vs

    def test_unique_feasible_no_change(self):
        p,_=self.proposal(vehicles=('A',),policy=apply_policy(1))
        self.assertFalse(p.placebo.eligible);self.assertFalse(p.placebo.placebo_changed)
        self.assertEqual(p.assignments[0].vehicle_id,'A')

    def test_common_filter_preserved(self):
        p,_=self.proposal(filt=lambda v,r,c:v.vehicle_id=='A',policy=apply_policy(1))
        self.assertFalse(p.placebo.eligible);self.assertEqual(p.feasible_pairs,1)
        self.assertEqual(p.assignments[0].vehicle_id,'A')

    def test_empty_round(self):
        p,_=self.proposal(pending=False,policy=apply_policy(1))
        self.assertFalse(p.placebo.eligible);self.assertEqual(p.assignments,())

    def test_no_feasible_round(self):
        p,_=self.proposal(filt=lambda *a:False,policy=apply_policy(1))
        self.assertFalse(p.placebo.eligible);self.assertEqual(p.assignments,())

    def test_commit_preserves_state_until_apply(self):
        p,vs=self.proposal(policy=apply_policy(1))
        self.assertTrue(all(not v.planned_stops for v in vs));apply_round(vs,p,now_s=0)
        self.assertEqual(len(vs[1].planned_stops),2)
        self.assertEqual(vs[1].soc_wh,50000)

    def test_greedy_explicitly_unsupported(self):
        c,_=setup(False,True,'time_ride')
        with self.assertRaises(ValueError):self.proposal(policy=apply_policy(1),dispatch=replace(c.dispatch,algorithm='greedy'))
        with self.assertRaises(ValueError):self.proposal(policy=PlaceboPolicy('calibrate',target_dispatch=replace(target(),window_s=999)))

    def test_alternative_insertion_same_pair(self):
        a,b=SimpleNamespace(plan=('a',)),SimpleNamespace(plan=('b',))
        alt=_alternative((1,1),{(0,0):(a,b)},{(0,0):a},random.Random(2))
        self.assertEqual(alt,{(0,0):b}); self.assertEqual(_change_count({(0,0):a},alt),1)

    def test_alternative_perfect_matching_cycle(self):
        a=SimpleNamespace(plan=('a',)); b=SimpleNamespace(plan=('b',))
        base={(0,0):a,(1,1):a,(2,2):a}
        catalog={k:(v,) for k,v in base.items()};catalog.update({(0,1):(b,),(1,2):(b,),(2,0):(b,)})
        for seed in range(10):
            alt=_alternative((3,3),catalog,base,random.Random(seed))
            self.assertEqual(set(alt),{(0,1),(1,2),(2,0)})

    def test_unique_perfect_matching_not_eligible(self):
        a=SimpleNamespace(plan=('a',));base={(0,0):a,(1,1):a}
        self.assertIsNone(_alternative((2,2),{(0,0):(a,),(1,1):(a,),(0,1):(a,)},base,random.Random(3)))

    def test_cardinality_preserved_with_unmatched_requests(self):
        a=SimpleNamespace(plan=('a',));base={(0,0):a}
        alt=_alternative((1,2),{(0,0):(a,),(0,1):(a,)},base,random.Random(1))
        self.assertEqual(set(alt),{(0,1)});self.assertEqual(_change_count(base,alt),2)
