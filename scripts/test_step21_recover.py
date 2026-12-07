import unittest, random, tempfile, hashlib, json
from pathlib import Path
from fleets.vehicle import Vehicle, PassengerStop
from fleets.dispatch.insertion import RideRequest, enumerate_insertions
from fleets.energy.learned import LearnedModel, PHYS_FIELDS
import fleets.dispatch.dispatcher as dispatcher
import step21_recover as r
import step21_final_pilot as f
from test_step21_scale import graph, case

class Tests(unittest.TestCase):
    def setUp(self):
        g=graph(n=16)
        for u,v,k,a in g.edges(keys=True,data=True):a['length']*=5
        self.net=r.enable(f.scale.TreeNetwork(g));self.source=case(n=80)
        self.case=f.case_for(self.net,self.source,22101,fleet=4)
    def compare(self,v,req,registry,picked,now):
        kwargs=dict(network=self.net,service=f.pilot.SERVICE,requests=registry,onboard_pickup_s=picked,now_s=now,edge_predictor=lambda v,s,l:float(s.distance_m*(l+1)/10))
        base=enumerate_insertions(v,req,**kwargs)
        counts=dict(pairs_pruned=0,plans_pruned=0,plans_evaluated=0)
        fast=r.screened(enumerate_insertions,counts,v,req,**kwargs)
        self.assertEqual(base,fast);return counts
    def test_late_prune(self):
        p=f.pilot.BASE;v=Vehicle('v','x00','x00',p.battery_wh*.8,p);req=RideRequest('r','x08','x09',0.,True)
        self.assertEqual(self.compare(v,req,{'r':req},{},900.)['pairs_pruned'],1)
    def test_boundary(self):
        p=f.pilot.BASE;v=Vehicle('v','x00','x00',p.battery_wh*.8,p);req=RideRequest('r','x01','x02',0.,True)
        limit=f.pilot.SERVICE.max_wait_s-f.pilot.SERVICE.board_dwell_s-r.distance(self.net,v.node,req.pickup_node)
        for x in [-.001,-1e-10,0.,1e-10,.001]:self.compare(v,req,{'r':req},{},limit+x)
    def test_random_plans(self):
        rng=random.Random(420);p=f.pilot.BASE;nodes=self.net.nodes
        for i in range(150):
            v=Vehicle('v',rng.choice(nodes),'x00',p.battery_wh*.8,p)
            now=rng.uniform(100,950);a,b,c,d=rng.sample(list(nodes),4)
            req=RideRequest('r',a,b,0.,bool(i%2));old=RideRequest('o',c,d,0.,bool(i%3))
            picked={}
            if i%3==1:v.planned_stops=[PassengerStop('o','pickup',c),PassengerStop('o','dropoff',d)]
            elif i%3==2:v.onboard_request_ids=['o'];picked={'o':now/2};v.planned_stops=[PassengerStop('o','dropoff',d)]
            self.compare(v,req,{'r':req,'o':old},picked,now)
    def test_restore(self):
        old=dispatcher.enumerate_insertions
        with self.assertRaises(RuntimeError):
            with r.screening():raise RuntimeError('fixture')
        self.assertIs(dispatcher.enumerate_insertions,old)
    def test_full_replay(self):
        p=f.pilot.BASE;m=LearnedModel(1,.1,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,360.,(0.,)*6,tuple(getattr(p,k) for k in PHYS_FIELDS))
        with tempfile.TemporaryDirectory() as d:
            mp=Path(d)/'model.json';mp.write_text(json.dumps(m.artifact()));mh=hashlib.sha256(mp.read_bytes()).hexdigest()
            for name in f.ON+('time_only','time_ride_equivalent','oracle_only','calibrate_oracle','placebo'):
                prob=.5 if name=='placebo' else None;cid='a'*64 if name=='placebo' else None
                a=f.run(self.net,self.case,'fixture',name,mp,mh,p.eta_regen,prob,cid)
                b=r.run(self.net,self.case,'fixture',name,mp,mh,p.eta_regen,prob,cid)
                self.assertTrue(r.result_matches(a,b),name)
    def test_result_guard(self):
        a={'status':'completed','result':{'a':1}};b={'status':'completed','result':{'a':2}}
        self.assertTrue(r.result_matches(a,a));self.assertFalse(r.result_matches(a,b));self.assertFalse(r.result_matches(a,{'status':'runtime_cap'}))
if __name__=='__main__':unittest.main()
