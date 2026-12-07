import unittest, tempfile
from pathlib import Path
import step21_freeze as z

class FreezeTests(unittest.TestCase):
    def test_grid(self):
        k=z.grid(z.SEEDS);self.assertEqual(len(k),8640);self.assertEqual(len(set(k)),8640);self.assertEqual(len(z.SEEDS),360)
        self.assertFalse(set(z.SEEDS)&set(z.f.SEEDS+z.f.CAL+z.f.HIST))
    def test_power(self):
        p={k:dict(n=30,sd=s,mean=1.,ci95=[0.,2.]) for k,s in zip(z.PRIMARY,[2.864776833424524,2.242526223718951,2.717000408201977,4.924930116915112,1.2466392155934725,2.3594753933099435])}
        self.assertEqual([v['required_seeds_1pp'] for v in z.size_power(p).values()],[103,65,93,298,23,71]);p[z.PRIMARY[0]]['n']=29
        with self.assertRaises(ValueError):z.size_power(p)
    def test_merge(self):
        a={'status':'completed','a':1};b={'status':'completed','a':2};self.assertIs(z.select(a,b),a);self.assertIs(z.select({'status':'runtime_cap'},b),b)
        with self.assertRaises(ValueError):z.select(None,None)
    def test_storage(self):
        x=z.storage_budget(10000,4096,4*z.GIB);self.assertTrue(x['launch_storage_ok']);self.assertFalse(z.storage_budget(10000,4096,2*z.GIB)['launch_storage_ok']);self.assertGreaterEqual(x['allocated_bytes_per_run'],20000)
    def test_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'c.json';r={'status':'completed'};z.f.pilot.atomic(p,dict(result=r,result_sha256=z.f.pilot.object_hash(r)));self.assertEqual(z.load_checkpoint(p),r)
            z.f.pilot.atomic(p,dict(result=r,result_sha256='bad'))
            with self.assertRaises(ValueError):z.load_checkpoint(p)
if __name__=='__main__':unittest.main()
