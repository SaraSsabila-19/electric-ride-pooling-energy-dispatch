import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
import networkx as nx
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from step19_chicago import (graph_from_osm, largest_scc, add_elevation, map_trips,
    sample_requests, graph_audit, speed, directions, allowed, smoke, STAMP, S,W,N,E, BASE)
from fleets.energy.learned import LearnedModel, PHYS_FIELDS


def raw_graph():
    nodes=[{'type':'node','id':i,'lat':41.89,'lon':-87.64+i*.0001} for i in range(1,13)]
    return {'elements':nodes+[{'type':'way','id':1,'nodes':list(range(1,13)),'tags':{'highway':'residential','maxspeed':'25 mph'}}]}

def row(i,p=1,d=12):
    return {'trip_id':str(i),'trip_start_timestamp':STAMP,'pickup_centroid_latitude':41.89,'pickup_centroid_longitude':-87.64+p*.0001,'dropoff_centroid_latitude':41.89,'dropoff_centroid_longitude':-87.64+d*.0001,'shared_trip_authorized':i%2==0}

class ChicagoTests(unittest.TestCase):
    def test_directions(self):
        self.assertEqual(directions({'oneway':'-1'}),(-1,)); self.assertEqual(directions({'junction':'roundabout'}),(1,)); self.assertEqual(directions({'highway':'motorway','oneway':'no'}),(1,-1))
    def test_access(self):
        self.assertFalse(allowed({'highway':'service','access':'private'})); self.assertTrue(allowed({'highway':'residential','access':'private','motorcar':'yes'})); self.assertFalse(allowed({'highway':'residential','oneway':'reversible'}))
    def test_speed(self):
        self.assertAlmostEqual(speed({'maxspeed':'25 mph'},1)[0],40.2336); self.assertEqual(speed({'maxspeed':'signals'},1),(22.,'default')); self.assertEqual(speed({'maxspeed':'25','maxspeed:backward':'30'},-1),(30.,'tag'))
    def test_graph(self):
        g,u,a=graph_from_osm(raw_graph()); self.assertEqual((len(g),g.number_of_edges()),(12,22)); self.assertFalse(u); self.assertEqual(len(largest_scc(g)),12); self.assertEqual(graph_audit(g)['grade_known_edges'],0)
    def test_oneway(self):
        raw=raw_graph();raw['elements'][-1]['tags']['oneway']='-1';g,_,_=graph_from_osm(raw); self.assertTrue(g.has_edge('2','1'));self.assertFalse(g.has_edge('1','2'))
    def test_incomplete_response(self):
        with self.assertRaises(ValueError): graph_from_osm({'remark':'timeout','elements':[]})
    def test_elevation(self):
        g,_,_=graph_from_osm(raw_graph()); e={'xmin':W-.001,'ymin':S-.001,'xmax':E+.001,'ymax':N+.001}; m=add_elevation(g,{'2'},np.full((20,20),180.,dtype='float32'),e); self.assertEqual(m['bridge_tunnel_adjacent'],1); self.assertAlmostEqual(g.nodes['1']['elevation'],180);self.assertNotIn('elevation',g.nodes['2']);self.assertEqual(graph_audit(g)['grade_known_edges'],18)
    def test_mapping(self):
        g,_,_=graph_from_osm(raw_graph()); a,q=map_trips([row(1),row(2),row(3,1,1)],g); self.assertEqual(len(a),2);self.assertEqual(q['same_node'],1); self.assertEqual([r['pooling_allowed'] for r in a],[False,True]);self.assertEqual(a[0]['pickup_node'],'1')
    def test_duplicate(self):
        g,_,_=graph_from_osm(raw_graph());
        with self.assertRaises(ValueError): map_trips([row(1),row(1)],g)
    def test_sampling(self):
        g,_,_=graph_from_osm(raw_graph());a,_=map_trips([row(i) for i in range(30)],g); x=sample_requests(a);self.assertEqual(x,sample_requests(list(reversed(a)))); self.assertEqual(len(x),24);self.assertTrue(all(0<=r['arrival_s']<900 for r in x))
    def test_smoke(self):
        g,_,_=graph_from_osm(raw_graph());nx.set_node_attributes(g,180.,'elevation'); a,_=map_trips([row(i,1,12) for i in range(24)],g); selected=sample_requests(a)
        model=LearnedModel(1,1.,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,0.,(0.,)*6,tuple(getattr(BASE,k) for k in PHYS_FIELDS));
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'model.json';p.write_text(json.dumps(model.artifact()));h=hashlib.sha256(p.read_bytes()).hexdigest();r=smoke(g,selected,p,h,'0'*64)
            self.assertEqual(set(r['summaries']),{'time_ride','energy_learned','energy_oracle'}); self.assertEqual(r['all_edge_support']['supported'],22)
            self.assertTrue(all(s['completed']>0 for s in r['summaries'].values()))

if __name__=='__main__': unittest.main()
