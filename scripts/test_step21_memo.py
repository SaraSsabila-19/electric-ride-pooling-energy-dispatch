import unittest,tempfile,time
from unittest.mock import patch
from pathlib import Path
from dataclasses import replace
import step21_memo as m
import step21_scale as s
from test_step21_scale import graph,case
from fleets.vehicle import Vehicle
from fleets.energy.information import InformationPolicy,build_information_predictor
from fleets.energy.learned import LearnedModel,PHYS_FIELDS
import hashlib,json

class Tests(unittest.TestCase):
    def test_cache_and_load(self):
        net=s.TreeNetwork(graph());p=m.pilot.BASE;v=Vehicle('v','x00','x00',10000,p);seg=net.route_segments('x00','x01')[0];calls=[]
        def base(v,e,l):calls.append(l);return e.distance_m*l+v.params.aux_power_w
        f=m.memoize_builtin(base,2)
        self.assertEqual(f(v,seg,0),f(v,seg,0));self.assertEqual(calls,[0]);self.assertNotEqual(f(v,seg,1),f(v,seg,0));f(v,seg,2);self.assertLessEqual(f.cache_info().currsize,2)
        v2=Vehicle('v2','x00','x00',10000,replace(p,aux_power_w=p.aux_power_w+1));self.assertEqual(f(v2,seg,0),p.aux_power_w+1)
    def test_segment_grade_and_direction(self):
        n=s.TreeNetwork(graph());v=Vehicle('v','x00','x00',10000,m.pilot.BASE);seg=n.route_segments('x00','x01')[0];f=m.memoize_builtin(lambda v,e,l:e.grade or 0)
        self.assertNotEqual(f(v,seg,0),f(v,replace(seg,grade=-seg.grade),0));self.assertEqual(f(v,replace(seg,grade=None),0),0)
    def test_restore_on_error(self):
        original=m.runner.build_information_predictor
        with self.assertRaises(RuntimeError):
            with m.optimized():
                self.assertIsNot(m.runner.build_information_predictor,original);raise RuntimeError('test')
        self.assertIs(m.runner.build_information_predictor,original)
    def test_exact_all_modes(self):
        p=m.pilot.BASE;model=LearnedModel(1,.1,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,360.,(0.,)*6,tuple(getattr(p,k) for k in PHYS_FIELDS))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'model.json';path.write_text(json.dumps(model.artifact()));h=hashlib.sha256(path.read_bytes()).hexdigest()
            n=s.TreeNetwork(graph());c=case(n=30)
            # Simultaneous and queued requests exercise nontrivial insertion decisions.
            c['requests']=[dict(r,arrival_s=(i//4)*20.) for i,r in enumerate(c['requests'])];c['initial_nodes']=c['initial_nodes'][:4]
            for arm in ('time_ride','energy_oracle','energy_learned','energy_only','error_100','error_300','error_1000'):
                with self.subTest(arm=arm):
                    n.clear_cache();a=s.execute(n,c,'test',arm,path,h);n.clear_cache()
                    with m.optimized() as caches:
                        b=s.execute(n,c,'test',arm,path,h);self.assertGreater(caches[0].cache_info().hits,0)
                    self.assertEqual(a,b)
            for arm,args in [('calibrate',{}),('placebo',{'p':.2,'cal_id':'a'*64})]:
                n.clear_cache();a=m.pilot.execute(n,c,'test',arm,path,h,**args);n.clear_cache()
                with m.optimized(): b=m.pilot.execute(n,c,'test',arm,path,h,**args)
                self.assertEqual(a,b)
    def test_replay_checks(self):
        a=dict(status='completed',summary_sha256='a',assignment_sha256='b',completed_ids_sha256='c')
        self.assertTrue(m.verify_previous(a,a));self.assertIsNone(m.verify_previous(a,{'status':'runtime_cap'}))
        with self.assertRaises(ValueError):m.verify_previous(dict(a,summary_sha256='x'),a)
        with self.assertRaises(ValueError):m.verify_previous({'status':'runtime_cap'},a)
    def test_timeout_unknown(self):
        with patch.object(s,'execute',side_effect=lambda *args:time.sleep(.1)):
            r=m.measured(s.TreeNetwork(graph()),case(),'test','time_ride',Path('unused'),'a'*64,limit=.01)
        self.assertEqual(r['status'],'runtime_cap');self.assertIsNone(r['completed']);self.assertIsNone(r['pooled_completed'])

if __name__=='__main__':unittest.main()
