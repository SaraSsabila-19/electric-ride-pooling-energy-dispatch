import unittest
import numpy as np
from step17f_residuals import *

class ResidualTests(unittest.TestCase):
    def scores(self,a,b): return {'validation':{k:{'retained_trip':{'rmse_wh':v}} for k,v in [('baseline',a),('calibrated',b)]}}
    def fixture(self):
        a=(2.,20.,10.,10.,0.,3.); k=(10,1)
        return {k:[(0,2000,*a),(2000,4000,*a),(5000,7000,*a)],(455,2):[(0,2000,*a)]},[k,(455,2)]
    def test_baseline_selection(self): self.assertEqual(select_reference(self.scores(179,260)),'baseline')
    def test_calibrated_selection(self): self.assertEqual(select_reference(self.scores(260,179)),'calibrated')
    def test_tie(self): self.assertEqual(select_reference(self.scores(1,1)),'baseline')
    def test_invalid_score(self):
        with self.assertRaises(ValueError): select_reference(self.scores(float('nan'),1))
    def test_block_gap_and_trip(self):
        r=blocks(*self.fixture(),X0); self.assertEqual([x['interval_count'] for x in r],[2,1,1]); self.assertEqual([x['duration_s'] for x in r],[4,2,2]); self.assertEqual([x['vehicle_id'] for x in r],[10,10,455])
    def test_residual_sign_and_power(self):
        r=blocks(*self.fixture(),X0)
        for x in r:
            self.assertAlmostEqual(x['residual_wh'],x['measured_wh']-x['plant_wh']); self.assertAlmostEqual(x['residual_power_w']*x['duration_s']/3600,x['residual_wh'])
    def test_conservation(self):
        g,k=self.fixture(); a,b,t=prepare(g,k); r=blocks(g,k,X0); self.assertAlmostEqual(sum(x['residual_wh'] for x in r),sum(a[:,-1]-predict(a,X0)))
    def test_summary(self): self.assertEqual(summarize([-2,2])['mean'],0); self.assertEqual(summarize([-2,2])['rmse'],2)
    def test_diagnostics(self):
        r=blocks(*self.fixture(),X0); d=diagnostic(r); self.assertEqual(d['all']['contiguous_lag1_pairs'],0); self.assertEqual(d['10']['residual_wh']['n'],2); self.assertEqual(d['455']['residual_wh']['n'],1)
    def test_coverage(self):
        r=[{'residual_power_w':x} for x in range(101)]; v=[{'residual_power_w':x} for x in [0,50,100]]; self.assertAlmostEqual(coverage(r,v)['validation_fraction_inside'],1/3)
    def test_score_reproduction(self):
        g,k=self.fixture(); s=assess(*prepare(g,k),X0); reproduce_scores(s,s)
        with self.assertRaises(ValueError): reproduce_scores(s,assess(*prepare(g,k),np.array([.01,.9,.7,2000])))

if __name__=='__main__': unittest.main()
