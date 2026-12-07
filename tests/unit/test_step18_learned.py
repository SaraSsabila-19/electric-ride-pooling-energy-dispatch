import unittest, tempfile, json, hashlib, sys
from pathlib import Path
from dataclasses import replace
import numpy as np
from fleets.energy.learned import features, design, LearnedModel, load_model, PHYS_FIELDS
from fleets.energy.information import InformationPolicy, build_information_predictor
from fleets.energy.predictor import DistanceGradePredictor
from fleets.vehicle import Vehicle
from fleets.state import FleetState
from fleets.runner import run_simulation
from fleets.dispatch.insertion import RideRequest
from fleets.charging import ChargingPolicy, ChargingStation
from test_step15_information import setup
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from step18_train import fit_model, infer, choose, evaluate, block_data, BASE


def fixture(params=BASE):
    return LearnedModel(1,.1,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,360.,(0.,)*6,tuple(getattr(params,k) for k in PHYS_FIELDS))

def write_model(directory,model):
    path=Path(directory)/'model.json'; path.write_text(json.dumps(model.artifact())); return str(path),hashlib.sha256(path.read_bytes()).hexdigest()


def dataset():
    rng=np.random.default_rng(7); n=100; dt=rng.uniform(5,30,n); d=dt*rng.uniform(1,20,n); g=rng.uniform(-.1,.1,n); f=np.array([features(*x) for x in zip(d,dt,g)]); base=d*.1; y=base+(200+40*f[:,0])*dt/3600
    return dict(features=f,dt=dt,d=d,grade=g,base=base,y=y,plant=base,trip=np.arange(n)//5,keys=[(10,i) for i in range(n//5)],expected_trips=n//5)

class LearnedTests(unittest.TestCase):
    def test_features(self):
        np.testing.assert_allclose(features(100,10,-.05),[10,100,1000,0,-.5,np.log1p(10)])
        self.assertEqual(design(np.ones(6),2).shape,(27,))
        for args in [(1,0,0),(-1,1,0),(1,1,float('nan'))]:
            with self.assertRaises(ValueError): features(*args)
    def test_power_to_energy(self): self.assertAlmostEqual(fixture().correction(100,10,0)[0],1.)
    def test_outside_support(self): self.assertEqual(replace(fixture(),upper=(0.,)*6).correction(100,10,0),(0.,False))
    def test_bad_scale(self):
        with self.assertRaises(ValueError): replace(fixture(),scale=(0.,)*6)
    def test_artifact_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p,h=write_model(d,fixture()); self.assertEqual(load_model(p,h),fixture())
            with self.assertRaises(ValueError): load_model(p,'0'*64)
    def test_policy_metadata_legacy(self):
        self.assertEqual(InformationPolicy('physics').metadata()['mode'],'physics'); self.assertNotIn('model_path',InformationPolicy().metadata())
        with self.assertRaises(ValueError): InformationPolicy('learned')
        with self.assertRaises(ValueError): InformationPolicy('oracle',model_path='x',model_sha256='a'*64)
    def test_adapter_and_load(self):
        c,n=setup(); m=fixture(c.vehicle); v=Vehicle('a','A','A',50000,c.vehicle); s=n.route_segments('A','P')[0]; p=m.edge_predictor(c.vehicle); base=DistanceGradePredictor(reference_speed_mps=10)
        for load in (0,2): self.assertAlmostEqual(p(v,s,load),base.predict_segment(v,distance_m=s.distance_m,grade=s.grade,passenger_count=load).predicted_energy_wh+s.travel_time_s/10)
        self.assertEqual(v.soc_wh,50000)
        self.assertAlmostEqual(p(v,replace(s,grade=None),0),base.predict_segment(v,distance_m=s.distance_m,grade=None,passenger_count=0).predicted_energy_wh)
    def test_reject_transfer(self):
        with self.assertRaises(ValueError): fixture().edge_predictor(replace(BASE,eta_regen=0))
    def test_fit(self):
        d=dataset(); m=fit_model(d,1,.001); pred,valid=infer(m,d)
        self.assertTrue(valid.all()); self.assertLess(np.mean(abs(pred-d['y'])),.05)
        for i in range(0,len(pred),10): self.assertAlmostEqual(pred[i],d['base'][i]+m.correction(d['d'][i],d['dt'][i],d['grade'][i])[0])
    def test_selection(self):
        d=dataset(); m,choices,i=choose(d,d); self.assertEqual(len(choices),10); self.assertEqual(choices[i]['degree'],m.degree); self.assertLess(evaluate(m,d)['learned']['retained_trip']['rmse_wh'],evaluate(m,d)['distance_grade']['retained_trip']['rmse_wh'])
    def test_blocks_aggregate(self):
        from collections import Counter
        key=(10,1); a=(2.,20.,10.,10.,.05,3.); g={key:[(0,2000,*a),(2000,4000,*a),(5000,7000,*a)]}; q={key:Counter(source_s=6,accepted_s=6,accepted_m=60)}
        d=block_data(g,q,{key:'train'},'train'); self.assertEqual(d['y'].tolist(),[6.,3.]); np.testing.assert_allclose(d['grade'],.05)
    def test_integration(self):
        for dynamic in (False,True):
            c,n=setup(dynamic,objective='time_only'); c=replace(c,dispatch=replace(c.dispatch,beta_ride=0)); m=fixture(c.vehicle)
            with tempfile.TemporaryDirectory() as d:
                p,h=write_model(d,m)
                policy=InformationPolicy('learned',model_path=p,model_sha256=h)
                def run(pol): return run_simulation(c,FleetState(c.seed,[Vehicle(k,k,k,50000,c.vehicle) for k in ('A','B')]),n,[RideRequest('r','P','D',0,True)],horizon_s=150,stations=[ChargingStation('P',36000,.9)],charging_policy=ChargingPolicy(250,.25,.8),trace=True,information_policy=pol)
                a=run(policy); b=run(InformationPolicy('physics'))
                self.assertEqual(a.summary['completed'],1); self.assertEqual(a.summary['information_policy']['model_sha256'],h)
                self.assertEqual(a.summary['plant_net_demand_wh'],b.summary['plant_net_demand_wh'])
                self.assertNotEqual(a.summary['information_fingerprint'],b.summary['information_fingerprint'])

    def test_load_heldout_isolated(self):
        import csv,gzip
        from step18_train import load_partition
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp); c=parent/'step17c';c.mkdir()
            with gzip.open(c/'bev_samples.csv.gz','wt',newline='') as f:
                w=csv.writer(f);w.writerow(['VehId','Trip','Timestamp(ms)','Elevation Smoothed[m]']);w.writerows([[10,1,0,100],[10,1,2000,101],[541,2,'unparsed','unparsed']])
            with gzip.open(c/'intervals.csv.gz','wt',newline='') as f:
                w=csv.writer(f);w.writerow(['vehicle_id','trip_id','t0_ms','t1_ms','dt_s','distance_m','speed0_kmh','speed1_kmh','signed_IV_Wh']);w.writerows([[10,1,0,2000,2,20,36,36,-3],[541,2,'unparsed','','','','','','']])
            groups,q=load_partition(parent,{(10,1):'train',(541,2):'external_vehicle'},('train',))
            self.assertEqual(list(groups),[(10,1)]);self.assertEqual(groups[(10,1)][0][-1],3)

    def test_heldout_predictions_do_not_refit(self):
        d=dataset();m,_,_=choose(d,d); before=json.dumps(m.artifact(),sort_keys=True)
        held={**d,'y':d['y']+500}; evaluate(m,held)
        self.assertEqual(before,json.dumps(m.artifact(),sort_keys=True))
