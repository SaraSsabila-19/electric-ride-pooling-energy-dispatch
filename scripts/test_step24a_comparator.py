import unittest, tempfile, math
from pathlib import Path
import step24a_comparator as x
import test_step22_main as fixtures

class AmendmentTests(unittest.TestCase):
    def test_derivation(self):
        d=x.derive();self.assertAlmostEqual(d['beta_ride'],.28701222967676576,places=12);self.assertAlmostEqual(d['time_coefficient'],3.7741787395849213)
    def test_arm_isolated(self):
        old=x.m.f.arm
        with x.added_arm():
            d,i,p=x.m.f.arm(x.ARM,None,None);self.assertEqual(d.alpha,0);self.assertAlmostEqual(d.beta_ride,x.derive()['beta_ride']);self.assertEqual(i.mode,'physics');self.assertIsNone(p)
            self.assertEqual(x.m.f.arm('time_ride','model.json','a'*64),old('time_ride','model.json','a'*64))
        self.assertIs(x.m.f.arm,old)
    def test_nonaux(self):
        a=dict(plant_net_demand_wh=30000,auxiliary_wh=15000,battery_net_depletion_wh=30000,battery_deficit_wh=0,battery_overflow_wh=0,battery_added_wh=0,completed=80)
        b=dict(a,plant_net_demand_wh=28500,battery_net_depletion_wh=28500)
        self.assertAlmostEqual(x.nonaux_effect(a,b,True),10);self.assertIsNone(x.nonaux_effect(a,dict(b,battery_added_wh=1),False))
    def test_real_runner_fixture(self):
        fixtures.MainTests.setUpClass()
        try:
            f=fixtures.MainTests;spec=x.m.job_spec(f.plan,x.CELL,310001,x.ARM,f.c)
            with tempfile.TemporaryDirectory() as tmp,x.added_arm():
                d=Path(tmp);r=x.m.execute_job(d/'run.json',d/'fail.json',spec,f.c,f.mp,f.net);self.assertEqual(r['status'],'completed');self.assertEqual(x.m.load(d/'run.json',spec,f.c,f.mp),r)
        finally:fixtures.MainTests.tearDownClass()
if __name__=='__main__':unittest.main()
