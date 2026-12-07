import time, unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import step21_workload as w
import step21_scale as s
from test_step21_scale import graph,case

class Tests(unittest.TestCase):
    def test_profile_completed(self):
        r=w.profile_job(lambda:sum(range(100)),1)
        self.assertEqual(r['status'],'completed');self.assertTrue(r['top_self']);self.assertNotIn('result',r)
    def test_profile_cap(self):
        r=w.profile_job(lambda:time.sleep(.1),.01)
        self.assertEqual(r['status'],'runtime_cap');self.assertNotIn('result',r)
    def test_gate(self):
        yes={'status':'completed','wall_s':30};no={'status':'runtime_cap','wall_s':60}
        self.assertTrue(w.expansion_allowed([yes,yes]));self.assertFalse(w.expansion_allowed([yes,no]));self.assertFalse(w.expansion_allowed([yes]));self.assertFalse(w.expansion_allowed([yes,dict(yes,wall_s=30.1)]))
    def test_outcome_not_gate(self):
        r={'status':'completed','wall_s':1,'completed':0,'battery_net_depletion_wh':99}
        self.assertTrue(w.expansion_allowed([r,r]))
    def test_measured_run(self):
        net=s.TreeNetwork(graph());c=case();p=Path('unused');h='a'*64
        expected=s.execute(net,c,'test','energy_oracle',p,h)['summary']
        r=w.measured_run(net,c,'test','energy_oracle',p,h,10)
        self.assertEqual(r['status'],'completed');self.assertEqual(r['summary_sha256'],w.pilot.object_hash(expected));self.assertEqual(r['completed'],expected['completed'])
    def test_capped_run(self):
        net=s.TreeNetwork(graph());c=case()
        with patch.object(s,'execute',side_effect=lambda *a:time.sleep(.1)):
            r=w.measured_run(net,c,'test','time_ride',Path('unused'),'a'*64,.01)
        self.assertEqual(r['status'],'runtime_cap');self.assertIsNone(r['completed']);self.assertIsNone(r['battery_net_depletion_wh'])
    def test_grid_gate(self):
        net=s.TreeNetwork(graph());c=case()
        def fake(net,case,nid,arm,mp,mh):return {'status':'runtime_cap','wall_s':60} if arm=='energy_oracle' else {'status':'completed','wall_s':1}
        with patch.object(w,'LOADS',((4,8,4,12,6),)),patch.object(w,'measured_run',side_effect=fake),patch.object(w.shutil,'disk_usage',return_value=type('Disk',(),{'free':3*1024**3})()):
            r=w.run_grid(net,c,'fixture','test',Path('unused'),'a'*64,lambda k,i,f:f())
        self.assertEqual(len(r),4);self.assertEqual(r['fixture_12_6_time_ride']['status'],'not_started_runtime_gate')
    def test_grid_expansion(self):
        net=s.TreeNetwork(graph());c=case()
        with patch.object(w,'LOADS',((4,8,4,12,6),)),patch.object(w,'measured_run',return_value={'status':'completed','wall_s':1}),patch.object(w.shutil,'disk_usage',return_value=type('Disk',(),{'free':3*1024**3})()):
            r=w.run_grid(net,c,'fixture','test',Path('unused'),'a'*64,lambda k,i,f:f())
        self.assertEqual(len(r),4);self.assertTrue(all(x['status']=='completed' for x in r.values()))
    def test_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.assertEqual(w.pilot.checkpoint(p,'x','identity',lambda:dict(status='runtime_cap')),{'status':'runtime_cap'})
            self.assertEqual(w.pilot.checkpoint(p,'x','identity',lambda:self.fail('re-executed')),{'status':'runtime_cap'})
            with self.assertRaises(ValueError):w.pilot.checkpoint(p,'x','changed',lambda:None)

if __name__=='__main__':unittest.main()
