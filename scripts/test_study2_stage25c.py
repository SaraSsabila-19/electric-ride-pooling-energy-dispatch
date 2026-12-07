import unittest,math,tempfile
from pathlib import Path
from unittest.mock import patch
import study2_stage25c as c
import study2_confirm_analysis as a
class Tests(unittest.TestCase):
    def test_grid(self):self.assertEqual(len(c.keys()),7200);self.assertEqual(c.SEEDS[0],330001);self.assertEqual(c.SEEDS[-1],330360);self.assertFalse(set(c.SEEDS)&set(c.b.a.DEV))
    def test_reject_approval(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/c.PROPOSAL;p.parent.mkdir();p.write_text('{}')
            with self.assertRaises(ValueError):c.freeze(root,'wrong')
            self.assertFalse((root/c.FREEZE).exists())
    def test_freeze_no_run(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=root/c.PROPOSAL;p.parent.mkdir();p.write_text('{"largest_development_checkpoint_bytes":1,"jobs":7200}');h=c.digest(p)
            with patch.object(c,'inspect') as ins,patch.object(c.shutil,'disk_usage',return_value=type('D',(),{'free':10*c.GIB})()):
                c.freeze(root,h);ins.assert_called_once();self.assertEqual(c.frozen(root,h)[0],c.read(p));self.assertFalse((root/c.OUT).exists())
                with self.assertRaises(ValueError):c.freeze(root,h)
            with self.assertRaises(ValueError):c.frozen(root,'wrong')
    def cells(self,constant=False,missing=False):
        cells={}
        for city in c.b.a.CITIES:
            cells[city]={}
            for arm in c.b.ARMS:
                v=[]
                for i in range(30):
                    s=dict(seed=i,completion_rate=1.,completed=10,battery_wh_per_completed=100. if arm=='T0' else (98. if constant else 98.+(i%3)*.1),battery_net_depletion_wh=1000.,auxiliary_wh=200.,wait_s_picked={'mean':10.,'p95':20.},ride_s_completed={'mean':50.,'p95':80.});
                    if missing and arm=='E-oracle' and i==0:s['battery_wh_per_completed']=None
                    v.append(dict(summary=s,completed_ids=list(range(10)),assignment_sha256=arm))
                cells[city][arm]=v
        return cells
    def test_primary(self):
        r=a.primary(self.cells());self.assertEqual(len(r),8);self.assertTrue(r['chicago:P1']['favorable_energy_service']);self.assertTrue(r['chicago:P3']['favorable_energy_service']);self.assertFalse(r['chicago:P4']['valid_test']);self.assertEqual(r['chicago:P4']['holm_p'],1)
    def test_missing_constant(self):
        r=a.primary(self.cells(missing=True));self.assertFalse(r['chicago:P1']['valid_test']);self.assertEqual(r['chicago:P1']['holm_p'],1);self.assertIsNone(r['chicago:P1']['bonferroni_ci'])
        r=a.primary(self.cells(constant=True));self.assertTrue(all(not x['valid_test'] for x in r.values()))
if __name__=='__main__':unittest.main(verbosity=2)
