import unittest
from pathlib import Path
from dataclasses import replace
import step21_pooling as p
from test_step21_scale import graph,case
from fleets.vehicle import Vehicle
from fleets.dispatch.insertion import RideRequest,enumerate_insertions
from fleets.dispatch.insertion import physics_edge_predictor
from fleets.energy.predictor import build_predictor
import fleets.dispatch.dispatcher as dispatcher

class Tests(unittest.TestCase):
    def setUp(self):
        g=graph(n=16)
        for u,v,k,a in g.edges(keys=True,data=True): a['length']*=5
        self.net=p.scale.TreeNetwork(g)
        self.case=case(n=80)
        self.path=Path('unused.json');self.h='a'*64
    def test_consent_audit(self):
        a=p.consent_audit(self.case);self.assertEqual(a['authorized'],40);self.assertEqual(a['authorized_fraction'],.5)
    def test_consent_preserved(self):
        c=p.consent_case(self.case,n=20,fleet=4);self.assertEqual(c,p.consent_case(self.case,n=20,fleet=4));self.assertTrue(all(r in self.case['requests'] and r['pooling_allowed'] for r in c['requests']));self.assertIsNone(p.consent_case(self.case,n=41,fleet=4))
    def test_waves(self):
        a=p.anchors(self.net,self.case,n=8);c=p.waves(self.case,a,fleet=4);self.assertEqual(len(c['requests']),16);self.assertEqual(len({r['trip_id'] for r in c['requests']}),16);self.assertTrue(all(r['pooling_allowed'] for r in c['requests']));self.assertEqual({r['arrival_s'] for r in c['requests']},{900.,2700.});self.assertEqual(len(c['initial_nodes']),4)
        for i in range(0,16,2):self.assertEqual(c['requests'][i]['pickup_node'],c['requests'][i+1]['pickup_node']);self.assertEqual(c['requests'][i]['dropoff_node'],c['requests'][i+1]['dropoff_node'])
    def test_positive(self):
        c=p.positive(self.case,p.anchors(self.net,self.case,n=1)[0]);r=p.run(self.net,c,'fixture','time_ride',self.path,self.h);self.assertEqual(r['completed'],2);self.assertEqual(r['pooled_completed'],2);self.assertGreater(r['pooled_vehicle_km'],0);self.assertGreater(r['diagnostics']['service_feasible_shared_pairs'],0)
    def test_negative(self):
        c=p.positive(self.case,p.anchors(self.net,self.case,n=1)[0],False);r=p.run(self.net,c,'fixture','time_ride',self.path,self.h);self.assertEqual(r['completed'],2);self.assertEqual(r['pooled_completed'],0);self.assertEqual(r['pooled_vehicle_km'],0);self.assertEqual(r['diagnostics']['service_feasible_shared_pairs'],0)
    def test_paired_waves_end_to_end(self):
        c=p.waves(self.case,p.anchors(self.net,self.case,n=8),fleet=4)
        for arm in p.ARMS:
            r=p.run(self.net,c,"fixture",arm,self.path,self.h)
            self.assertEqual(r["completed"],16);self.assertGreater(r["pooled_vehicle_km"],0);self.assertGreater(r["pooled_completed"],0)
    def test_instrument_restore(self):
        original=dispatcher.enumerate_insertions
        with self.assertRaises(RuntimeError):
            with p.instrument():
                self.assertIsNot(dispatcher.enumerate_insertions,original);raise RuntimeError()
        self.assertIs(dispatcher.enumerate_insertions,original)
    def test_instrument_equivalence(self):
        c=p.positive(self.case,p.anchors(self.net,self.case,n=1)[0]);a=p.scale.execute(self.net,c,'fixture','energy_oracle',self.path,self.h);self.net.clear_cache()
        with p.instrument(),p.memo.optimized():b=p.scale.execute(self.net,c,'fixture','energy_oracle',self.path,self.h)
        self.assertEqual(a,b)
    def test_timeout(self):
        from unittest.mock import patch
        import time
        with patch.object(p.scale,'execute',side_effect=lambda *args:time.sleep(.1)):
            r=p.run(self.net,self.case,'fixture','time_ride',self.path,self.h,cap=.01)
        self.assertEqual(r['status'],'runtime_cap');self.assertIsNone(r['pooled_completed']);self.assertTrue(r['diagnostics_partial'])

if __name__=='__main__':unittest.main()
