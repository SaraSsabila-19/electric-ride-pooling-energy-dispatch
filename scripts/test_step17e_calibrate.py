import unittest, math
import numpy as np
from step17e_calibrate import *

class CalibrationTests(unittest.TestCase):
    def row(self,**kw):
        r=dict(dt_s=2,distance_m=20,speed0_kmh=36,speed1_kmh=36,signed_IV_Wh=-3); r.update(kw); return r
    def test_sign_and_grade(self):
        a,reason=interval(self.row(),100,101)
        self.assertEqual(reason,'accepted'); self.assertEqual(a[-1],3); self.assertAlmostEqual(a[4],.05/math.sqrt(1-.05**2))
    def test_stationary(self):
        a,_=interval(self.row(distance_m=0,speed0_kmh=0,speed1_kmh=0),100,105)
        self.assertEqual(a[4],0); self.assertAlmostEqual(predict(np.array([a]),X0)[0],500*2/3600)
    def test_grade_reject(self): self.assertEqual(interval(self.row(),100,120)[1],'grade_outlier')
    def test_gap(self): self.assertEqual(interval(self.row(dt_s=11),100,100)[1],'invalid_or_gap')
    def test_bad_distance(self):
        with self.assertRaises(ValueError): interval(self.row(distance_m=2),100,100)
    def test_parity(self):
        a=np.array([[2,20,10,10,.05,0],[2,10,10,0,-.05,0],[2,0,0,0,0,0],[2,10,0,10,0,0]])
        self.assertEqual(parity(a,X0),BASE)
    def test_recover(self):
        rng=np.random.default_rng(81); v0=rng.uniform(0,25,400); v1=np.clip(v0+rng.uniform(-5,5,400),0,30); dt=np.full(400,2.); d=(v0+v1)*dt/2
        a=np.column_stack((dt,d,v0,v1,rng.uniform(-.08,.08,400),np.zeros(400))); true=np.array([.013,.84,.55,900.]); a[:,-1]=predict(a,true)
        np.testing.assert_allclose(fit(a,np.arange(len(a))).x,true,rtol=1e-5,atol=1e-5)
    def test_blocks_gap(self):
        a=(2.,20.,10.,10.,0.,3.); k=(10,1); z,b,t=prepare({k:[(0,2000,*a),(2000,4000,*a),(5000,7000,*a)]},[k]); self.assertEqual(b.tolist(),[0,0,1]); self.assertEqual(t.tolist(),[0,0,0])

    def test_load_development_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp); c=parent/'step17c'; c.mkdir()
            with gzip.open(c/'bev_samples.csv.gz','wt',newline='') as f:
                w=csv.writer(f); w.writerow(['VehId','Trip','Timestamp(ms)','Elevation Smoothed[m]'])
                w.writerows([[10,1,0,100],[10,1,2000,101],[541,2,'heldout','heldout']])
            with gzip.open(c/'intervals.csv.gz','wt',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['vehicle_id','trip_id','t0_ms','t1_ms','dt_s','distance_m','speed0_kmh','speed1_kmh','signed_IV_Wh','gradient0_raw']); w.writeheader()
                w.writerow(dict(vehicle_id=10,trip_id=1,t0_ms=0,t1_ms=2000,gradient0_raw=.05,**self.row()))
                w.writerow(dict(vehicle_id=541,trip_id=2,signed_IV_Wh='heldout'))
            groups,q,g=load(parent,{(10,1):'train',(541,2):'external_vehicle'})
            self.assertEqual(list(groups),[(10,1)]); self.assertEqual(len(g),1)

if __name__=='__main__': unittest.main()
