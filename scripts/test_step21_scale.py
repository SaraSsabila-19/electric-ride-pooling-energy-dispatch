import unittest, tempfile, time, random
from pathlib import Path
import networkx as nx
import step21_scale as s
from step21_prepare import route_benchmark

def graph(prefix='x',n=16):
    g=nx.MultiDiGraph()
    for i in range(n): g.add_node(f'{prefix}{i:02}',x=i*.001,y=0.,elevation=i*.3)
    for i in range(n):
        for j in ((i+1)%n,(i-1)%n): g.add_edge(f'{prefix}{i:02}',f'{prefix}{j:02}',key='a',length=100.,maxspeed=36.)
    g.add_edge(f'{prefix}00',f'{prefix}01',key='slower',length=80.,maxspeed=18.)
    return g

def case(prefix='x',n=24):
    return {'seed':2,'requests':[{'trip_id':str(i),'pickup_node':f'{prefix}{i%12:02}','dropoff_node':f'{prefix}{(i%12+3)%16:02}','arrival_s':i*60.,'pooling_allowed':bool(i%2)} for i in range(n)],'initial_nodes':[f'{prefix}{i:02}' for i in range(12)],'stations':[f'{prefix}{i:02}' for i in range(4)],'arrival_window_s':3600,'horizon_s':5400}

class Tests(unittest.TestCase):
    def test_all_pairs_equal(self):
        g=graph();net=s.TreeNetwork(g)
        for u in g:
            for v in g: self.assertEqual(net.route_segments(u,v),net.reference.route_segments(u,v))
        self.assertGreater(net.stats().get('reference_tie_fallbacks',0),0)
        self.assertEqual(net.route_segments('x00','x01')[0].edge_key,'a')
    def test_asymmetry(self):
        g=graph();g.remove_edge('x01','x00','a');net=s.TreeNetwork(g)
        self.assertEqual(net.route_segments('x01','x00'),net.reference.route_segments('x01','x00'))
        self.assertGreater(len(net.route_segments('x01','x00')),1)
    def test_unreachable(self):
        g=graph();g.add_node('isolated',x=0.,y=0.);net=s.TreeNetwork(g)
        with self.assertRaises(nx.NetworkXNoPath):net.route_segments('x01','isolated')
        with self.assertRaises(nx.NodeNotFound):net.route_segments('missing','missing')
    def test_missing_grade(self):
        g=graph();del g.nodes['x01']['elevation'];net=s.TreeNetwork(g)
        self.assertIsNone(net.route_segments('x00','x01')[0].grade)
    def test_random_weighted(self):
        rng=random.Random(41);g=graph()
        for u,v,k,a in g.edges(keys=True,data=True):a['length']=rng.uniform(50,150)
        net=s.TreeNetwork(g)
        for u in g:
            for v in g:self.assertEqual(net.route_segments(u,v),net.reference.route_segments(u,v))
    def test_cache(self):
        net=s.TreeNetwork(graph());net.route_segments('x00','x01');net.route_segments('x02','x01');net.route_segments('x00','x01')
        self.assertEqual(net.stats()['tree_builds'],1);self.assertEqual(net.stats()['path_cache']['hits'],1);net.clear_cache();self.assertEqual(net.stats()['tree_cache']['currsize'],0)
    def test_synthetic_case(self):
        n=s.TreeNetwork(graph());aa=s.TreeNetwork(graph('a'));c=case();first=s.synthetic_case(n,c,aa);second=s.synthetic_case(n,c,aa)
        self.assertEqual(first,second);r=first[0]['requests'];self.assertEqual([x['arrival_s'] for x in r],[x['arrival_s'] for x in c['requests']]);self.assertEqual([x['pooling_allowed'] for x in r],[x['pooling_allowed'] for x in c['requests']]);self.assertTrue(all(x['pickup_node']!=x['dropoff_node'] for x in r));self.assertTrue(all(x['trip_id'].startswith('synthetic-aa') for x in r))
    def test_subset(self):
        c=case();a=s.subset(c,10,6,5);self.assertEqual(a,s.subset(c,10,6,5));self.assertEqual(len(a['requests']),10);self.assertEqual(len(a['initial_nodes']),6)
    def test_route_check(self):
        n=s.TreeNetwork(graph());r=s.route_check(n,case(),10);self.assertEqual(r['pairs'],r['exact_matches']);self.assertGreater(r['pairs'],10)
    def test_bounded(self):
        self.assertEqual(s.bounded(lambda:42,.1)['result'],42);r=s.bounded(lambda:time.sleep(.1),.01);self.assertEqual(r['status'],'runtime_cap');self.assertNotIn('result',r)
    def test_end_to_end_replay(self):
        net=s.TreeNetwork(graph());c=case();p=Path('unused.json');h='a'*64
        for arm in ('time_ride','energy_oracle'):
            a=s.execute(net.reference,c,'test',arm,p,h);b=s.execute(net,c,'test',arm,p,h);self.assertEqual(a,b);self.assertEqual(a['summary']['requests'],24)

if __name__=='__main__':unittest.main()
