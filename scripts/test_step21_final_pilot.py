import unittest, tempfile, json, hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import step21_final_pilot as f
from test_step21_scale import graph,case
from fleets.energy.learned import LearnedModel,PHYS_FIELDS
from fleets.dispatch.placebo import calibration_probability

class Tests(unittest.TestCase):
    def setUp(self):
        g=graph(n=16)
        for u,v,k,a in g.edges(keys=True,data=True):a['length']*=5
        self.net=f.scale.TreeNetwork(g); self.source=case(n=80)
        self.case=f.case_for(self.net,self.source,22101,fleet=4)
    def test_demand(self):
        self.assertEqual(self.case,f.case_for(self.net,self.source,22101,fleet=4))
        self.assertEqual(len(self.case['requests']),16)
        self.assertTrue(all(r['pooling_allowed'] for r in self.case['requests']))
        self.assertNotEqual(self.case,f.case_for(self.net,self.source,22102,fleet=4))
    def test_plan(self):
        self.assertFalse(set(f.SEEDS)&set(f.CAL));self.assertFalse(set(f.SEEDS)&set(f.HIST));self.assertEqual(len(f.SEEDS),30)
        self.assertEqual(len(f.SEEDS)*(2*(len(f.ON)+len(f.OFF))+len(f.FLAT))+len(f.CAL)+2*len(f.HIST)*len(f.OFF),738)
    def test_all_arms_and_plant(self):
        p=f.pilot.BASE; model=LearnedModel(1,.1,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,360.,(0.,)*6,tuple(getattr(p,k) for k in PHYS_FIELDS))
        with tempfile.TemporaryDirectory() as d:
            mp=Path(d)/'model.json';mp.write_text(json.dumps(model.artifact()));mh=hashlib.sha256(mp.read_bytes()).hexdigest()
            on={a:f.run(self.net,self.case,'fixture',a,mp,mh,p.eta_regen) for a in f.ON}
            self.assertTrue(f.completed(list(on.values())))
            self.assertEqual(on['energy_oracle']['result']['summary']['prediction_mae_wh'],0.)
            self.assertGreater(on['time_ride']['result']['summary']['pooled_completed'],0)
            for a in f.OFF:
                off=f.run(self.net,self.case,'fixture',a,mp,mh,0.);self.assertEqual(off['status'],'completed')
            with self.assertRaises(ValueError):f.execute(self.net,self.case,'fixture','energy_learned',mp,mh,0.)
            cal=f.run(self.net,self.case,'fixture','calibrate_oracle',mp,mh,0.);prob=calibration_probability([cal['result']['summary']]);self.assertTrue(0<=prob<=1)
            for a in f.FLAT:
                r=f.run(self.net,self.case,'fixture',a,mp,mh,0.,prob if a=='placebo' else None,'a'*64 if a=='placebo' else None)
                self.assertEqual(r['status'],'completed')
    def test_incomplete(self):
        r={'status':'runtime_cap'}; self.assertIsNone(f.comparison([r],[r])['power_n']);self.assertIsNone(f.effects([r],[r]))
    def test_effect_power(self):
        def row(seed,x):return dict(status='completed',result={'summary':{'seed':seed,'battery_wh_per_completed':x}})
        b=[row(i,100) for i in range(4)];a=[row(i,100-i) for i in range(4)]
        self.assertTrue(np.allclose(f.effects(b,a),[0,1,2,3]));self.assertGreater(f.power_summary(f.effects(b,a))['power_n'],0)
        self.assertIsNone(f.power_summary(np.zeros(4))['power_n'])
        self.assertIsNone(f.effects(b,[row(i,None) for i in range(4)]))
    def test_primary(self):
        def rows(n):return [dict(status='completed',result={'summary':{'seed':i,'battery_wh_per_completed':100+n*i}}) for i in range(1,5)]
        cells={k:{a:rows(0 if a=='time_ride' else j+1) for a in arms} for j,(k,arms) in enumerate([('chicago_on',f.ON),('ann_arbor_on',f.ON),('chicago_off',f.OFF),('ann_arbor_off',f.OFF),('chicago_flat_off',f.FLAT)])}
        out=f.primary(cells);self.assertEqual(len(out),6);self.assertLess(out['flat_oracle_vs_standard']['mean'],0)
    def test_runtime_gate(self):
        self.assertTrue(f.runtime_gate([{"status":"runtime_cap"}]*2))
        self.assertFalse(f.runtime_gate([{"status":"runtime_cap"}]*3))
    def test_timeout(self):
        from unittest.mock import patch
        import time
        with patch.object(f,'execute',side_effect=lambda *a:time.sleep(.1)):
            r=f.run(self.net,self.case,'fixture','time_ride',Path('unused'),'a'*64,.7,cap=.01)
        self.assertEqual(r['status'],'runtime_cap');self.assertNotIn('result',r)

if __name__=='__main__':unittest.main()
