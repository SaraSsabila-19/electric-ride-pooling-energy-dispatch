import hashlib,json,tempfile,unittest,io
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
from fleets.energy.learned import LearnedModel,PHYS_FIELDS
import step22_main as m
from test_step21_scale import graph
class MainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.path=Path(cls.tmp.name)
        g=graph(n=32)
        for u,v,k,a in g.edges(keys=True,data=True):a['length']*=5
        cls.net=m.rec.enable(m.f.scale.TreeNetwork(g))
        source={'requests':[dict(trip_id=str(i),pickup_node=f'x{i%32:02}',dropoff_node=f'x{(i%32+4)%32:02}') for i in range(100)],'initial_nodes':[f'x{i:02}' for i in range(32)],'stations':['x00','x08','x16','x24']}
        cls.c=m.f.case_for(cls.net,source,310001)
        p=m.pilot.BASE;model=LearnedModel(1,.1,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,360.,(0.,)*6,tuple(getattr(p,k) for k in PHYS_FIELDS))
        cls.mp=cls.path/'model.json';cls.mp.write_text(json.dumps(model.artifact()));mh=hashlib.sha256(cls.mp.read_bytes()).hexdigest()
        cls.plan=dict(request_count=80,fleet_size=20,horizon_s=5400,regeneration=[0.,.7],networks={'chicago':'fixture','ann_arbor':'fixture-aa'},flat_sha256='fixture-flat',model_sha256=mh,placebo_calibration={'probability':41/45},placebo_calibration_id='a'*64)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def spec(self,arm='time_ride',cell='chicago_on'):return m.job_spec(self.plan,cell,310001,arm,self.c)
    def test_grid(self):
        keys=m.z.grid(m.z.SEEDS);self.assertEqual(len(keys),8640);self.assertEqual(len(set(keys)),8640)
        self.assertEqual(self.spec()['regen'],.7);self.assertEqual(self.spec('energy_oracle','ann_arbor_off')['regen'],0)
        s=self.spec('placebo','chicago_flat_off');self.assertEqual(s['p'],41/45);self.assertEqual(s['network_sha256'],'fixture-flat');self.assertEqual(s['protocol_sha256'],m.EXPECTED)
    def test_case(self):
        m.validate_case(self.c,310001,self.plan)
        with self.assertRaises(ValueError):m.validate_case(self.c,310002,self.plan)
        c=json.loads(json.dumps(self.c));c['requests'][0]['pooling_allowed']=False
        with self.assertRaises(ValueError):m.validate_case(c,310001,self.plan)
    def test_execution_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);p=d/'run.json';fail=d/'failure.json';s=self.spec()
            r=m.execute_job(p,fail,s,self.c,self.mp,self.net);self.assertEqual(r['status'],'completed');self.assertFalse(fail.exists())
            with patch.object(m.rec,'run',side_effect=AssertionError('must not rerun')):self.assertEqual(m.execute_job(p,fail,s,self.c,self.mp,self.net),r)
            x=m.read(p);x['result']['result']['summary']['seed']+=1;m.pilot.atomic(p,x)
            with self.assertRaises(ValueError):m.load(p,s,self.c,self.mp)
    def test_policy_validation(self):
        for arm,cell in [('energy_learned','chicago_on'),('error_1000','chicago_on'),('energy_oracle','ann_arbor_off'),('placebo','chicago_flat_off')]:
            s=self.spec(arm,cell);r=m.rec.run(self.net,self.c,s['network_sha256'],arm,self.mp,s['model_sha256'],s['regen'],s['p'],s['cal_id']);m.check_result(r,s,self.c,self.mp)
            with self.assertRaises(ValueError):m.check_result(r,dict(s,arm='time_only'),self.c,self.mp)
    def test_failure_persists_and_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);p=d/'run.json';fail=d/'failure.json';s=self.spec()
            with patch.object(m.rec,'run',return_value={'status':'runtime_cap','wall_s':90.0}):
                with self.assertRaises(ValueError):m.execute_job(p,fail,s,self.c,self.mp,self.net)
            self.assertFalse(p.exists());self.assertEqual(m.read(fail)['result']['attempt']['status'],'runtime_cap')
            with patch.object(m.rec,'run',side_effect=AssertionError('must not retry')):
                with self.assertRaises(ValueError):m.execute_job(p,fail,s,self.c,self.mp,self.net)
    def test_execution_exception(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);p=d/'run.json';fail=d/'failure.json'
            with patch.object(m.rec,'run',side_effect=RuntimeError('fixture error')):
                with self.assertRaises(ValueError):m.execute_job(p,fail,self.spec(),self.c,self.mp,self.net)
            self.assertFalse(p.exists());self.assertEqual(m.read(fail)['result']['status'],'execution_exception')
    def test_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            with m.lock(d):
                with self.assertRaises(ValueError):
                    with m.lock(d):pass
    def test_storage(self):
        self.assertTrue(m.z.storage_budget(13980,4096,4621938688,8640)['launch_storage_ok']);self.assertFalse(m.z.storage_budget(13980,4096,m.RESERVE,8640)['launch_storage_ok'])
    def test_mini_campaign_all_arms_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);fd=root/'results/step21/freeze';fd.mkdir(parents=True)
            (fd/'protocol.json').write_text('{}');m.pilot.atomic(fd/'manifest.json',{'files':{'protocol.json':m.digest(fd/'protocol.json')}})
            flat=root/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml';flat.parent.mkdir(parents=True);flat.write_text('fixture')
            sentinel=root/'sentinel';sentinel.write_text('unchanged')
            plan=dict(self.plan,flat_sha256=m.digest(flat),seeds=[310001],cells={k:list(v) for k,v in m.z.CELLS.items()},job_keys=m.z.grid([310001]),lineage={'scale_manifest':'fixture'},source_sha256={'sentinel':m.digest(sentinel)})
            inputs=({'chicago':{},'ann_arbor':{}},{'chicago':flat,'ann_arbor':flat},plan['networks'],self.mp,plan['model_sha256'],'fixture')
            with patch.object(m,'freeze',return_value=(plan,13980,m.digest(fd/'manifest.json'))),patch.object(m.f.work,'input_data',return_value=inputs),patch.object(m,'network',return_value=self.net),patch.object(m.f,'case_for',return_value=self.c),redirect_stdout(io.StringIO()):
                m.main(root,preflight=True)
                self.assertEqual(len(list((root/'results/step22/main/runs').glob('*.json'))),0)
                m.main(root)
                out=root/'results/step22/main';manifest=m.read(out/'manifest.json');self.assertEqual(manifest['completed'],24);self.assertEqual(len(manifest['files']),25)
                with patch.object(m.rec,'run',side_effect=AssertionError('must not rerun')):m.main(root)
    def test_frozen_hash_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/'results/step21/freeze';d.mkdir(parents=True);p={'status':'FROZEN_DESIGN'};m.pilot.atomic(d/'protocol.json',p);m.pilot.atomic(d/'manifest.json',dict(protocol_sha256=m.pilot.object_hash(p),files={'protocol.json':m.digest(d/'protocol.json')}))
            with self.assertRaisesRegex(ValueError,'unexpected frozen protocol hash'):m.freeze(Path(tmp))
if __name__=='__main__':unittest.main()
