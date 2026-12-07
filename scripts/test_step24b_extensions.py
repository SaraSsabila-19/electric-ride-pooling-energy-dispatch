import copy, tempfile, unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import step24b_extensions as b
import test_step22_main as fixtures

class ExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.MainTests.setUpClass();cls.f=fixtures.MainTests
    @classmethod
    def tearDownClass(cls):fixtures.MainTests.tearDownClass()
    def job(self,stage,arm='energy_oracle',dynamic=False):
        return next(j for j in b.grid() if j['stage']==stage and j['arm']==arm and j['dynamic']==dynamic and (stage!='A4' or j['regen']>0))
    def spec(self,j,c):
        return dict(extension_design_sha256='a'*64,job=j,case_sha256=b.p.object_hash(c),network_sha256='fixture',model_sha256=self.f.plan['model_sha256'])
    def case(self,j):
        c=copy.deepcopy(self.f.c);c['seed']=j['seed']
        if j['stage']=='A4':c['requests']=c['requests'][:24];c['initial_nodes']=c['initial_nodes'][:6]
        return c
    def test_grid(self):
        g=b.grid();self.assertEqual(Counter(j['stage'] for j in g),{'A2':3960,'A3':240,'A4':192,'A5':600});self.assertEqual(len({j['key'] for j in g}),4992)
        self.assertEqual(len(set(b.S4)&set(b.S2)),0);self.assertEqual(len(set(b.S5)&set(b.S2)),0)
    def test_weights(self):
        old=b.f.arm
        with b.arms():
            for k,w in b.W.items():
                d,i,p=b.f.arm(k,None,None);self.assertEqual(d.beta_ride,w);self.assertEqual(d.alpha,0);self.assertEqual(i.mode,'physics');self.assertIsNone(p)
        self.assertIs(b.f.arm,old)
    def test_history_preservation(self):
        src=copy.deepcopy(self.f.c);src['initial_nodes']=[str(i) for i in range(50)];src['requests']=[dict(src['requests'][i%80],trip_id=str(i),pooling_allowed=i%35==0) for i in range(300)]
        c=b.historical_case(src,80,350001);d=b.historical_case(src,80,350001);self.assertEqual(c,d);self.assertEqual(len(c['initial_nodes']),20)
        orig={r['trip_id']:r for r in src['requests']};self.assertTrue(all(r==orig[r['trip_id']] for r in c['requests']))
    def test_dynamic_routes_and_real_run(self):
        net=b.DynamicTree(copy.deepcopy(self.f.net.graph));j=self.job('A4',dynamic=True);c=self.case(j)
        self.assertEqual(net.route_audit([c]),4)
        with tempfile.TemporaryDirectory() as t,b.arms():
            out=Path(t);row=b.custom_job(out/'r.json',out/'f.json',self.spec(j,c),j,c,self.f.mp,net)
            self.assertEqual(row['result']['summary']['runner_model'],'node_event_stop_to_stop_v1')
            with patch.object(b,'execute',side_effect=AssertionError('must not rerun')):self.assertEqual(b.custom_job(out/'r.json',out/'f.json',self.spec(j,c),j,c,self.f.mp,net),row)
    def test_dynamic_exact_native_replay(self):
        net=b.DynamicTree(copy.deepcopy(self.f.net.graph));j=self.job('A4',dynamic=True);c=self.case(j)
        with b.arms():
            first=b.execute(j,c,'fixture',self.f.mp,self.f.plan['model_sha256'],net)
            second=b.execute(j,c,'fixture',self.f.mp,self.f.plan['model_sha256'],net.reference)
        self.assertEqual(first,second)
    def test_historical_learned_execution(self):
        j=self.job('A5','energy_learned');c=self.case(j);c['requests']=[dict(r,pooling_allowed=i%35==0) for i,r in enumerate(c['requests'])]
        with tempfile.TemporaryDirectory() as t,b.arms():
            out=Path(t);r=b.custom_job(out/'r.json',out/'f.json',self.spec(j,c),j,c,self.f.mp,self.f.net)['result'];self.assertEqual(r['authorized_requests'],3)
    def test_low_soc_actual_run_and_ledger(self):
        j=self.job('A3','time_ride');c=self.case(j)
        with tempfile.TemporaryDirectory() as t,b.arms():
            out=Path(t);r=b.custom_job(out/'r.json',out/'f.json',self.spec(j,c),j,c,self.f.mp,self.f.net)['result'];self.assertAlmostEqual(r['summary']['initial_battery_wh'],20*b.p.BASE.battery_wh*.32);self.assertGreater(r['reserve_counts']['reserve_screen_calls'],0)
    def test_failure_blocks_and_persists(self):
        j=self.job('A3','time_ride');c=self.case(j)
        with tempfile.TemporaryDirectory() as t,b.arms(),patch.object(b.f.scale,'bounded',return_value={'status':'runtime_cap','wall_s':180.}):
            out=Path(t)
            with self.assertRaises(ValueError):b.custom_job(out/'r.json',out/'f.json',self.spec(j,c),j,c,self.f.mp,self.f.net)
            self.assertTrue((out/'f.json').exists());self.assertFalse((out/'r.json').exists())
            with self.assertRaisesRegex(ValueError,'prior failure'):b.custom_job(out/'r.json',out/'f.json',self.spec(j,c),j,c,self.f.mp,self.f.net)
    def test_sweep_arm_execution(self):
        j=self.job('A2','w005');c=self.case(j);spec=b.m.job_spec(self.f.plan,j['cell'],j['seed'],j['arm'],c)
        with tempfile.TemporaryDirectory() as t,b.arms():
            out=Path(t);r=b.m.execute_job(out/'r.json',out/'f.json',spec,c,self.f.mp,self.f.net);self.assertEqual(r['status'],'completed')
    def test_contrast_family_only_time_baselines(self):
        j=self.job('A3','time_ride');c=self.case(j)
        with b.arms():
            r=b.execute(j,c,'fixture',self.f.mp,self.f.plan['model_sha256'],self.f.net)
        cells={'chicago_on':{k:[copy.deepcopy(r),copy.deepcopy(r)] for k in ('time_ride','time_only','energy_physics','error_100','energy_oracle','energy_learned','w050')}}
        res,n=b.contrasts(cells);self.assertEqual(n,6);self.assertTrue(all(':energy_physics:' not in k and ':error_100:' not in k for k in res))
if __name__=='__main__':unittest.main()
