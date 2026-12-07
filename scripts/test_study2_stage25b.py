import math, unittest, tempfile, zipfile
from pathlib import Path
import networkx as nx
import numpy as np
from fleets.network import RoadNetwork
from fleets.dispatch.objectives import InsertionDelta,score_insertion
import study2_stage25b as b

class Tests(unittest.TestCase):
    def setUp(self):
        self.mp=b.ROOT/'data/eved/processed/step18/learned_model.json';self.mh=b.digest(self.mp);self.w=dict(physics=1.,learned=.58,sigma100=.88,sigma300=.45)
    def toy(self):
        g=nx.MultiDiGraph()
        for i in range(4):g.add_node(str(i),x=i*.001,y=42.,elevation=10.+i)
        for i in range(4):
            for j in range(4):
                if i!=j:g.add_edge(str(i),str(j),length=100.+20*abs(i-j),maxspeed=22,grade=.01*(j-i))
        c=dict(seed=320001,horizon_s=1800,initial_nodes=['0','1'],stations=['0'],requests=[dict(trip_id=str(i),pickup_node='0',dropoff_node='3',arrival_s=60,pooling_allowed=True) for i in range(4)])
        return RoadNetwork(g),c
    def test_grid(self):
        self.assertEqual(len(set(b.ARMS)),10);self.assertEqual(len(b.a.DEV)*len(b.a.CITIES)*(len(b.ARMS)-1),540);self.assertEqual(len(b.CONTRASTS)*2,8)
    def test_config(self):
        d,_,_=b.arm_params('T0',self.w,self.mp,self.mh);o,_,_=b.ORIGINAL_ARM('time_only',self.mp,self.mh);net,c=self.toy();self.assertEqual(b.a.cfg_for(c,'toy',d).fingerprint(),b.a.cfg_for(c,'toy',o).fingerprint())
        for arm in b.ARMS:
            d,info,name=b.arm_params(arm,self.w,self.mp,self.mh);self.assertEqual(d.beta_ride,0);self.assertEqual(d.beta,1);self.assertAlmostEqual(score_insertion(InsertionDelta(600.,100.,50.),d),1+.5*d.alpha)
    def test_weights(self):
        for k in b.PREDICTORS:
            e,ei,_=b.arm_params('E-'+k,self.w,self.mp,self.mh);r,ri,_=b.arm_params('R-'+k,self.w,self.mp,self.mh);self.assertEqual(ei,ri);self.assertEqual(r.alpha,self.w[k]);self.assertEqual(e.alpha,1.)
        self.w['sigma300']=0.;r,_,_=b.arm_params('R-sigma300',self.w,self.mp,self.mh);self.assertEqual(r.objective,'time_only')
    def test_power(self):
        self.assertGreater(b.power(600,4.,False),b.power(360,4.,False));self.assertGreater(b.power(360,4.,True),b.power(360,4.,False));self.assertIsNone(b.power(360,0.,True));self.assertGreater(b.power(360,3.,False),.8)
    def test_exact_all_arms(self):
        net,c=self.toy();results={}
        for arm in b.ARMS:
            row=b.execute(net,c,'toy',arm,self.w,self.mp,self.mh);native=b.execute(net,c,'toy',arm,self.w,self.mp,self.mh,logging=False);self.assertEqual(row['result'],native['result']);self.assertTrue(row['shadow']['first_nonempty_round']);results[arm]=row
        self.assertEqual(results['E-physics']['result'],results['R-physics']['result'])
        old=b.a.job(net,c,'toy','time_only',self.mp,self.mh);self.assertEqual(old['result'],results['T0']['result']);b.validate(old,c,'toy','T0',self.w,self.mp,self.mh,with_R=False)
        self.assertIn('R',b.diagnostics([results['R-sigma300']])['predictors']['sigma300']);self.assertNotIn('R',b.diagnostics([old])['predictors']['sigma300']);self.assertIs(b.f.arm,b.ORIGINAL_ARM)
    def test_zero_weight(self):
        net,c=self.toy();self.w['sigma300']=0.;r=b.execute(net,c,'toy','R-sigma300',self.w,self.mp,self.mh);t=b.execute(net,c,'toy','T0',self.w,self.mp,self.mh);self.assertEqual(r['result']['assignment_sha256'],t['result']['assignment_sha256']);self.assertEqual(r['result']['summary']['battery_net_depletion_wh'],t['result']['summary']['battery_net_depletion_wh'])
    def test_power_report(self):
        cells={}
        for city in b.a.CITIES:
            cells[city]={arm:[dict(summary=dict(battery_wh_per_completed=100.+(i%7)*(0 if arm=='T0' else 1)+j)) for i in range(30)] for j,arm in enumerate(b.ARMS)}
        r=b.power_report(cells);self.assertEqual(len(r['contrasts']),8);self.assertFalse(r['confirmatory_authorized'])
    def test_checkpoint_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.json';b.m.record(p,{'key':1},{'status':'completed'});self.assertEqual(b.unpack_checkpoint(p)['job'],{'key':1});x=b.read(p);x['result']['status']='changed';b.p.atomic(p,x)
            with self.assertRaises(ValueError):b.unpack_checkpoint(p)
if __name__=='__main__':unittest.main(verbosity=2)
