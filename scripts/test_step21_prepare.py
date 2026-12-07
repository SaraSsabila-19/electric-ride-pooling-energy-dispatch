import unittest, tempfile, json, io, shutil
from pathlib import Path
from unittest.mock import patch
from contextlib import redirect_stdout
import networkx as nx
import step21_prepare as p
from fleets.energy.learned import LearnedModel, PHYS_FIELDS

def graph(prefix='c',n=120):
    g=nx.MultiDiGraph()
    for i in range(n): g.add_node(f'{prefix}{i}',x=-87.6+i*.0001,y=41.9,elevation=i*.2)
    for i in range(n-1):
        for u,v in ((i,i+1),(i+1,i)): g.add_edge(f'{prefix}{u}',f'{prefix}{v}',key='road',length=20.,maxspeed=22.,speed_source='default')
    return g

def rows(stamp,n=300):
    return [{'trip_id':stamp+':'+str(i),'pickup_node':f'c{i%110}','dropoff_node':f'c{i%110+5}','pooling_allowed':i%2==0,'source_timestamp':stamp,'snap_m':[0.,0.]} for i in range(n)]

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj));return path

def model(folder):
    m=LearnedModel(1,1.,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,100.,(0.,)*6,tuple(getattr(p.BASE,k) for k in PHYS_FIELDS))
    f=write(folder/'learned_model.json',m.artifact());return f,p.digest(f)

class Tests(unittest.TestCase):
    def test_timestamps(self):
        ts=p.timestamps('2024-06-12');self.assertEqual(ts[0],p.s19.STAMP);self.assertTrue(ts[-1].endswith('17:45:00.000'))
    def test_restore_globals(self):
        before=(p.s19.S,p.s19.W,p.s19.N,p.s19.E,p.s19.STAMP)
        with self.assertRaises(RuntimeError):
            with p.location(p.AA,'x'): self.assertEqual(p.s19.S,p.AA[0]);raise RuntimeError()
        self.assertEqual(before,(p.s19.S,p.s19.W,p.s19.N,p.s19.E,p.s19.STAMP))
    def test_sample(self):
        bins=[rows(t) for t in p.timestamps(p.DATES[0])];g=graph();c=p.make_case(bins,g,1)
        self.assertEqual(len(c['requests']),1000);self.assertEqual(len(c['initial_nodes']),100);self.assertEqual(c,p.make_case([list(reversed(x)) for x in bins],g,1))
        for r in c['requests']: self.assertLessEqual(r['source_bin']*900,r['arrival_s']);self.assertLess(r['arrival_s'],(r['source_bin']+1)*900)
    def test_duplicate_and_short(self):
        g=graph();b=rows('x',10)
        with self.assertRaises(ValueError): p.make_case([b,b],g,1,n=10)
        with self.assertRaises(ValueError): p.make_case([b],g,1)
    def test_grades(self):
        g=graph(n=4);g.nodes['c0'].pop('elevation');r=p.grade_audit(g);self.assertAlmostEqual(r['length_weighted_mean_abs_grade'],.01);self.assertAlmostEqual(r['grade_missing_length_fraction'],1/3)
    def test_route_equivalence(self):
        g=graph(n=8);r=p.route_benchmark(g,[('c0','c7'),('c6','c1')]);self.assertEqual(r['pairs'],r['exact_matches']);self.assertGreater(r['median_node_stop_time_ratio'],1)
    def test_panel(self):
        with tempfile.TemporaryDirectory() as d:
            f,h=model(Path(d));g=graph();c=p.make_case([rows(t) for t in p.timestamps(p.DATES[0])],g,1)
            r=p.candidate_panel(p.PilotNetwork(g),c,f,h);self.assertEqual(r['statistics']['oracle']['mae_wh'],0);self.assertEqual(len(r['states']),4);self.assertGreater(len(r['candidates']),4)
    def test_count_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=write(root/'a.json',[{'n':'2'}]);b=write(root/'b.json',[{}]);
            with patch.object(p,'fetch',side_effect=[a,b]):
                with self.assertRaisesRegex(ValueError,'incomplete'): p.demand_bin(root,root,graph(),p.s19.STAMP)
    def test_main_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);c19=root/'data/processed/chicago/step19';c19.mkdir(parents=True);g=graph();nx.write_graphml(g,c19/'chicago.graphml');write(c19/'mapped_trips.json',rows(p.s19.STAMP));write(c19/'integration_report.json',{'demand':{'mapped_rows':300}});write(c19/'manifest.json',{})
            mdir=root/'data/eved/processed/step18';f,h=model(mdir);write(mdir/'selection_lock.json',{'model_sha256':h});write(mdir/'manifest.json',{})
            write(root/'results/step20/manifest.json',{});(root/'results/step21').mkdir();(root/'scripts').mkdir()
            for n in ('step21_prepare.py','step21_readiness.py','step20_pilot.py','step19_chicago.py'): shutil.copy(p.ROOT/'scripts'/n,root/'scripts'/n)
            def fetch_demand(root,cache,g,stamp):
                write(cache/'fixture.json',{'test':True});return rows(stamp),{'mapped_rows':300}
            with patch.object(p,'audit',return_value={'status':'BLOCKED_NOT_FROZEN','step20_manifest_sha256':'fixture'}),patch.object(p,'demand_bin',side_effect=fetch_demand),patch.object(p,'acquire_ann_arbor',return_value=(graph('a'),{'demand':'synthetic pending'})),redirect_stdout(io.StringIO()):
                p.main(root);final=root/'results/step21/preparation';manifest=p.digest(final/'manifest.json');p.main(root);self.assertEqual(manifest,p.digest(final/'manifest.json'));self.assertFalse(p.read(final/'manifest.json')['authorization_for_main_campaign'])
                (final/'candidate_cases.json').write_text('tampered')
                with self.assertRaises(ValueError): p.main(root)
if __name__=='__main__':unittest.main()
