import sys, tempfile, unittest, json
from pathlib import Path
from dataclasses import replace
import networkx as nx
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from step20_pilot import *
from fleets.energy.learned import LearnedModel, PHYS_FIELDS
from test_step19_chicago import raw_graph,row
from step19_chicago import graph_from_osm,map_trips

class PilotTests(unittest.TestCase):
    def setUp(self):
        g,_,_=graph_from_osm(raw_graph()); nx.set_node_attributes(g,180.,'elevation'); self.net=PilotNetwork(g)
        self.mapped,_=map_trips([row(i) for i in range(30)],g); self.case=inputs(self.net,self.mapped,21001)
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.p=Path(self.tmp.name)/'model.json'
        model=LearnedModel(1,1.,(0.,)*6,(1.,)*6,(-1e6,)*6,(1e6,)*6,100.,(0.,)*6,tuple(getattr(BASE,k) for k in PHYS_FIELDS)); self.p.write_text(json.dumps(model.artifact()));self.h=digest(self.p)
    def test_routing(self):
        baseline=RoadNetwork(self.net.graph.copy())
        for a in self.net.graph:
            for b in self.net.graph:
                self.assertEqual(self.net.route_segments(a,b),baseline.route_segments(a,b))
        self.net.clear_cache();self.assertEqual(self.net._segments.cache_info().currsize,0)
    def test_paired_inputs(self):
        self.assertEqual(self.case,inputs(self.net,list(reversed(self.mapped)),21001)); self.assertNotEqual(self.case,inputs(self.net,self.mapped,21002)); self.assertFalse(set(CAL_SEEDS)&set(PILOT_SEEDS))
    def test_weights(self):
        self.assertAlmostEqual(BETA_EQ,.13625); self.assertGreater(STANDARD.beta_ride,BETA_EQ)
        self.assertEqual(arm('energy_only',self.p,self.h)[0].beta,0)
    def test_policies(self):
        for name in ARMS:
            d,i,p=arm(name,self.p,self.h,.2,'cal');self.assertEqual(i.mode,'learned' if name in ('energy_learned','energy_only') else 'oracle' if name=='energy_oracle' else 'degraded_oracle' if name.startswith('error_') else 'physics')
        self.assertEqual(arm('calibrate',self.p,self.h)[2].mode,'calibrate')
    def test_power(self):
        self.assertIsNone(paired_power(0)); self.assertIsNone(paired_power(float('nan'))); self.assertGreater(paired_power(5),paired_power(3)); self.assertGreater(paired_power(3),100)
    def test_checkpoint(self):
        folder=Path(self.tmp.name); self.assertEqual(checkpoint(folder,'x','id',lambda:{'a':1}),{'a':1}); self.assertEqual(checkpoint(folder,'x','id',lambda:1/0),{'a':1})
        with self.assertRaises(ValueError):checkpoint(folder,'x','different',lambda:{})
        data=json.loads((folder/'x.json').read_text());data['result']['a']=2;atomic(folder/'x.json',data)
        with self.assertRaises(ValueError):checkpoint(folder,'x','id',lambda:{})
    def test_three_arms(self):
        b=execute(self.net,self.case,'network','time_ride',self.p,self.h)
        for a in ('energy_learned','energy_oracle','error_100'):
            r=execute(self.net,self.case,'network',a,self.p,self.h); self.assertEqual(r['summary']['requests'],24); self.assertEqual(r['summary']['seed'],b['summary']['seed']); self.assertGreater(r['summary']['completed'],0)
        self.assertEqual(b,execute(self.net,self.case,'network','time_ride',self.p,self.h))
    def test_bad_policy(self):
        r=execute(self.net,self.case,'network','time_ride',self.p,self.h)
        with self.assertRaises(ValueError):audit_run(r['summary'],InformationPolicy('oracle'),None)
    def test_placebo(self):
        c=execute(self.net,self.case,'network','calibrate',self.p,self.h)
        p=calibration_probability([c['summary']]); r=execute(self.net,self.case,'network','placebo',self.p,self.h,p,'cal'); self.assertEqual(r['summary']['placebo_policy']['probability'],p)
    def test_compare(self):
        a=execute(self.net,self.case,'network','time_ride',self.p,self.h); b=execute(self.net,self.case,'network','energy_learned',self.p,self.h);r=compare([a],[b]); self.assertEqual(r['per_completed_saving_pp']['n'],1); self.assertIsNone(r['per_completed_saving_pp']['n_for_80pct_power_0p5pp_bonferroni6']);self.assertEqual(compare([a],[a])['completion_difference_pp']['mean'],0)
    def test_edge_audit(self):
        r=fixed_edge_audit(self.net,self.p,self.h,21001,'network');self.assertEqual(r['n'],66);self.assertEqual(r['errors']['oracle']['mae_wh'],0);self.assertGreater(r['errors']['error_1000']['mae_wh'],r['errors']['error_100']['mae_wh'])
    def test_no_regen(self):
        r=execute(self.net,self.case,'network','energy_oracle',self.p,self.h,params=replace(BASE,eta_regen=0));self.assertEqual(r['summary']['regen_before_soc_clipping_wh'],0)

    def test_pipeline_and_resume(self):
        import step20_pilot as pilot
        from unittest.mock import patch
        from contextlib import redirect_stdout
        import io
        root=Path(self.tmp.name)/'root'; (root/'scripts').mkdir(parents=True)
        for name in ('step20_pilot.py','step19_chicago.py','step17e_calibrate.py','step17d_eved_partitions.py'):
            shutil.copy(Path(__file__).resolve().parents[2]/'scripts'/name,root/'scripts'/name)
        data=root/'data/processed/chicago/step19'; data.mkdir(parents=True)
        model=root/'data/eved/processed/step18'; model.mkdir(parents=True)
        shutil.copy(self.p,model/'learned_model.json'); dump(model/'selection_lock.json',{'model_sha256':self.h,'validation_beats_distance_grade':True})
        dump(model/'manifest.json',{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in model.iterdir()})
        mapped,_=map_trips([row(i) for i in range(689)],self.net.graph)
        dump(data/'mapped_trips.json',mapped); case=inputs(self.net,mapped,SEED);dump(data/'requests.json',case['requests'])
        nx.write_graphml(self.net.graph,data/'chicago.graphml'); flat=self.net.graph.copy(); nx.set_node_attributes(flat,0.,'elevation');nx.write_graphml(flat,data/'chicago_flat_counterfactual.graphml')
        h=digest(data/'chicago.graphml'); old=execute(self.net,case,h,'time_ride',self.p,self.h)
        dump(data/'smoke_results.json',{'summaries':{'time_ride':old['summary']}})
        dump(data/'manifest.json',{'outputs':{p.name:digest(p) for p in data.iterdir()},'source_script_sha256':digest(root/'scripts/step19_chicago.py'),'model_sha256':self.h})
        with patch.multiple(pilot,ROOT=root,CAL_SEEDS=(20001,),PILOT_SEEDS=(21001,21002),SENS_SEEDS=(21001,21002)),redirect_stdout(io.StringIO()):
            pilot.main(); out=root/'results/step20'; first=digest(out/'pilot_report.json');pilot.main(); self.assertEqual(first,digest(out/'pilot_report.json'))
        report=json.loads((out/'pilot_report.json').read_text());self.assertEqual(len(report['comparisons_vs_time_ride']),9);self.assertEqual(report['comparisons_vs_time_ride']['energy_learned']['per_completed_saving_pp']['n'],2);self.assertEqual(len(report['fixed_edge_panel']),2)

if __name__=='__main__':unittest.main()
