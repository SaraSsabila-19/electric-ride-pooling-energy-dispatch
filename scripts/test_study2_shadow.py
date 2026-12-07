import unittest, math, hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
import networkx as nx
from fleets.network import RoadNetwork
from fleets.energy.information import build_information_predictor,InformationPolicy
from fleets.dispatch.objectives import score_insertion,InsertionDelta
import study2_shadow as s
import study2_dev as d

class ShadowTests(unittest.TestCase):
    def test_centered(self):
        self.assertEqual(s.centered([1,2,3],[12,14,16]),(4/3,2/3))
        self.assertEqual(s.slope([dict(cov=2,var=4)])['lambda_clipped'],.5)
    def test_zero(self):
        self.assertFalse(s.slope([dict(cov=0,var=0)])['identified'])
        self.assertEqual(s.slope([])['lambda_clipped'],0.)
    def test_clip(self):
        self.assertEqual(s.slope([dict(cov=4,var=2)])['lambda_clipped'],1.)
        self.assertEqual(s.slope([dict(cov=-1,var=2)])['lambda_clipped'],0.)
    def test_agreement(self):
        self.assertEqual(s.pair_counts(np.array([1,3,2]),np.array([1,2,3])),(3,2,0,0))
        self.assertEqual(s.pair_counts(np.array([1,1]),np.array([1,2])),(1,0,1,0))
        self.assertEqual(s.pair_counts(np.array([1,2]),np.array([1,1])),(0,0,0,1))
    def test_objective_scaling(self):
        a=replace(d.p.ENERGY,beta_ride=0,alpha=.4);x=InsertionDelta(600.,100.,50.)
        self.assertAlmostEqual(score_insertion(x,a),1.2)
    def test_seed_isolation(self):
        self.assertEqual(len(d.DEV),30);self.assertEqual(len(d.REPLAY),20)
        self.assertFalse(set(d.DEV)&set(range(330001,330361)))
        self.assertFalse(set(d.DEV)&set(range(310001,310361)))
    def test_synthetic_exact(self):
        g=nx.MultiDiGraph()
        for i in range(4):g.add_node(str(i),x=i*.001,y=42.,elevation=10.+i)
        for i in range(4):
            for j in range(4):
                if i!=j:g.add_edge(str(i),str(j),length=100.+20*abs(i-j),maxspeed=22,grade=.01*(j-i))
        net=RoadNetwork(g)
        root=Path(__file__).resolve().parents[1];mp=root/'data/eved/processed/step18/learned_model.json';mh=hashlib.sha256(mp.read_bytes()).hexdigest()
        c=dict(seed=320001,horizon_s=1800,initial_nodes=['0','1'],stations=['0'],requests=[dict(trip_id=str(i),pickup_node='0',dropoff_node='3',arrival_s=60,pooling_allowed=True) for i in range(4)])
        for arm in ('time_only','energy_oracle'):
            net.clear_cache();base=d.f.execute(net,c,'toy',arm,mp,mh,d.p.BASE.eta_regen)
            row=d.job(net,c,'toy',arm,mp,mh)
            self.assertEqual(base,row['result']);self.assertTrue(row['shadow']['first_nonempty_round'])
            for r in row['shadow']['rounds']:
                if r['n']:
                    self.assertEqual(r['predictors']['oracle']['E']['regret'],0.)
                    self.assertEqual(r['predictors']['oracle']['E']['exact_oracle'],1)
                    self.assertEqual(r['predictors']['oracle']['abs_error_sum'],0.)
    def test_shadow_regret_and_zero_weight(self):
        from types import SimpleNamespace
        o=s.Observer.__new__(s.Observer);o.cfg=SimpleNamespace(dispatch=d.p.STANDARD)
        o.active='none';o.weights={'physics':0.};o.rounds=[];o.sample=None
        # Identical route time; oracle and physics rank the two plans oppositely.
        o.catalog={(0,0):[(0,1,0.,0.,100.,0.,0.,0.),(0,2,0.,100.,0.,100.,100.,100.)]}
        o.finish((1,1),1,{})
        r=o.rounds[0]['predictors']['physics']
        self.assertEqual(r['E']['regret'],1.);self.assertEqual(r['E']['exact_oracle'],0)
        self.assertEqual(r['R']['regret'],0.);self.assertEqual(r['R']['changed_from_t0'],0)
    def test_no_global_patch(self):
        import fleets.runner as runner, fleets.dispatch.dispatcher as dispatcher
        self.assertIs(runner.propose_round,dispatcher.propose_round)

if __name__=='__main__':unittest.main(verbosity=2)
