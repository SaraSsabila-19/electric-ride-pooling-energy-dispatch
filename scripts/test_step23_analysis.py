import csv, json, math, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import stats
import step23_analysis as a


def fixture(n=360):
    seeds=list(range(310001,310001+n));cells={}
    for cell,arms in a.m.z.CELLS.items():
        cells[cell]={}
        for arm in arms:
            rows=[]
            for i,seed in enumerate(seeds):
                base=1000.+i
                e={'time_ride':0,'energy_oracle':4,'time_ride_equivalent':3,'time_only':2,'placebo':-8,'oracle_only':5,'energy_physics':3,'energy_learned':3,'error_100':2,'error_300':-2,'error_1000':-10}[arm]
                e+= (i%5-2)*.05 if arm!='time_ride' else 0
                if arm=='energy_oracle' and cell=='ann_arbor_on':e+=2
                if arm=='energy_oracle' and cell.endswith('_off') and cell!='chicago_flat_off':e-=1
                wh=base*(1-e/100)
                s={k:0 for k in a.METRICS};s.update(seed=seed,requests=80,completed=80,picked_up=80,completion_rate=1.,battery_wh_per_completed=wh/80,battery_net_depletion_wh=wh,vehicle_km=50.,passenger_km=70.,pooled_vehicle_km=15.,wait_s_picked={'n':80,'mean':100.+(5 if arm!='time_ride' else 0),'p95':200.},ride_s_completed={'n':80,'mean':300.,'p95':500.},placebo_diagnostics={'eligible_rounds':5,'placebo_changed_rounds':4})
                rows.append(dict(summary=s,completed_ids=[str(k) for k in range(80)],assignment_sha256=arm))
            cells[cell][arm]=rows
    return cells,seeds

class AnalysisTests(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(a.holm([.01,.04,.03,None,.001,.20]),[.05,.12,.12,1.,.006,.4]);self.assertEqual(a.holm([None]*6),[1.]*6)
    def test_t_and_intervals(self):
        x=[1.,2.,4.,5.,7.];r=a.summary(x);self.assertAlmostEqual(r['p'],stats.ttest_1samp(x,0).pvalue);np.testing.assert_allclose(r['ci'],stats.t.interval(.95,4,loc=np.mean(x),scale=stats.sem(x)))
        self.assertGreater(a.summary(x,.05/6)['ci'][1],r['ci'][1]);self.assertEqual(a.summary([2.]*4)['p'],None);self.assertEqual(a.summary([2.]*4)['sd'],0)
    def test_missing_and_negative(self):
        r=a.summary([1.,None,3.]);self.assertEqual(r['missing'],1);self.assertEqual(r['status'],'defined_only_exploratory');self.assertIsNone(r['p']);self.assertIsNone(a.ratio({'x':0},{'x':1},'x'));self.assertIsNone(a.ratio({'x':1},{'x':None},'x'));self.assertEqual(a.ratio({'x':1},{'x':-1},'x'),200)
    def test_primary_formula(self):
        c,s=fixture(10);v=a.primary_values(c);self.assertEqual(set(v),set(a.FAMILY));self.assertAlmostEqual(np.mean(v['flat_oracle_vs_standard']),4);self.assertAlmostEqual(np.mean(v['network_contrast_on']),2);self.assertAlmostEqual(np.mean(v['regen_interaction_mean_networks']),2);self.assertAlmostEqual(np.mean(v['learned_vs_standard_mean_networks']),3);self.assertAlmostEqual(v['flat_oracle_vs_equivalent'][2],100*(1-.96/.97));self.assertAlmostEqual(v['flat_oracle_vs_placebo'][2],100*(1-.96/1.08))
    def test_service_and_threshold(self):
        c,s=fixture(10);r,_=a.analyze(c,s);self.assertTrue(r['comparisons']['chicago_on:energy_oracle']['service']['all_pass']);self.assertEqual(r['transition_brackets']['chicago_on'],[[100,300]])
        for x in c['chicago_on']['error_100']:x['summary']['wait_s_picked']['mean']=160.
        r,_=a.analyze(c,s);self.assertFalse(r['comparisons']['chicago_on:error_100']['service']['all_pass']);self.assertEqual(r['transition_brackets']['chicago_on'],[])
        c['chicago_on']['energy_oracle'][0]['summary']['ride_s_completed']['mean']=None
        self.assertIsNone(a.service(c,'chicago_on','time_ride','energy_oracle')['all_pass'])
    def test_missing_primary_not_confirmed(self):
        c,s=fixture(10);c['chicago_flat_off']['time_ride'][0]['summary']['battery_wh_per_completed']=None;r,_=a.analyze(c,s);self.assertFalse(r['primary']['flat_oracle_vs_standard']['reject_zero']);self.assertEqual(r['primary']['flat_oracle_vs_standard']['holm_p'],1);self.assertTrue(r['primary']['flat_oracle_vs_equivalent']['reject_zero'])
    def test_full_grid_exports(self):
        c,s=fixture();self.assertEqual(sum(len(rs) for arms in c.values() for rs in arms.values()),8640)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);r=a.outputs(p,{'seeds':s},c,{'verified_jobs':8640});self.assertEqual(len(r['primary']),6);self.assertEqual(r['seeds'],360);self.assertEqual(r['placebo']['application_rate'],.8)
            with (p/'run_metrics.csv').open() as f:self.assertEqual(sum(1 for _ in csv.DictReader(f)),8640)
            with (p/'primary_seed_effects.csv').open() as f:self.assertEqual(sum(1 for _ in csv.DictReader(f)),360)
            self.assertEqual(json.loads((p/'analysis_report.json').read_text())['verified_jobs'],8640)
            import xml.etree.ElementTree as ET
            for f in p.glob('*.svg'):ET.parse(f)
    def test_incomplete_manifest_blocks_before_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'results/step22/main';out.mkdir(parents=True);a.m.pilot.atomic(out/'manifest.json',dict(status='MAIN_COMPLETE',completed=8639,protocol_sha256=a.m.EXPECTED,files={}));a.m.pilot.atomic(out/'design.json',{})
            with patch.object(a.m,'freeze',return_value=({'job_keys':a.m.z.grid(a.m.z.SEEDS)},0,'fixture')):
                with self.assertRaisesRegex(ValueError,'main not complete'):a.audit(root)
if __name__=='__main__':unittest.main()
