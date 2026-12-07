import unittest, tempfile, json
from pathlib import Path
from step21_readiness import expected_runs, stats, paired, digest, verify_files, checkpoint, objhash, audit, ARMS, SEEDS

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x));return p

def result(seed,energy=240,completed=24):
    return {'summary':{'seed':seed,'requests':24,'completed':completed,'completion_rate':completed/24,'battery_net_depletion_wh':energy,'battery_wh_per_completed':energy/completed},'assignments':{'r':'v'},'completed_ids':list(range(completed))}
class TestReadiness(unittest.TestCase):
    def test_count(self): self.assertEqual(len(expected_runs()),331)
    def test_zero(self): self.assertEqual(stats([0,0])['ci'],[0,0])
    def test_ratio_not_total(self):
        b=[result(1,240,23),result(2,240,23)];a=[result(1),result(2)]
        p=paired(b,a);self.assertEqual(p['total_fleet_saving_pct']['mean'],0);self.assertGreater(p['energy_per_completed_saving_pct']['mean'],4);self.assertFalse(p['illustrative_tost_1pp_pass'])
    def test_unpaired(self):
        with self.assertRaises(ValueError): paired([result(1)],[result(2)])
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);f=write(p/'x.json',{'a':1});h=digest(f);verify_files(p,{'x.json':h});f.write_text('changed')
            with self.assertRaises(ValueError): verify_files(p,{'x.json':h})
    def test_traversal(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):verify_files(Path(d),{'../x':'x'})
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            r=result(1);p=write(Path(d)/'x.json',{'result':r,'result_sha256':objhash(r)});self.assertEqual(checkpoint(p),r);write(p,{'result':r,'result_sha256':'bad'})
            with self.assertRaises(ValueError): checkpoint(p)
    def test_full_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'results/step20';source=write(root/'src/x.py',{});a=write(root/'data/processed/chicago/step19/x.json',{});b=write(root/'data/eved/processed/step18/x.json',{})
            m19=write(a.parent/'manifest.json',{'outputs':{'x.json':digest(a)}});m18=write(b.parent/'manifest.json',{'x.json':{'bytes':b.stat().st_size,'sha256':digest(b)}})
            design={'pilot_seeds':list(SEEDS),'arms':list(ARMS),'sources':{'src/x.py':digest(source)},'step19_manifest_sha256':digest(m19),'step18_manifest_sha256':digest(m18)};did=objhash(design);write(p/'pilot_design.json',design)
            for name in expected_runs()|{'edge_21001','edge_21002'}:
                seed=int(name.split('_')[1]) if name.startswith('pilot_') else 1;r=result(seed);write(p/'runs'/(name+'.json'),{'result':r,'result_sha256':objhash(r)})
            report={'design_sha256':did,'comparisons_vs_time_ride':{a:{'per_completed_saving_pp':{'n':30,'mean':0,'n_for_80pct_power_0p5pp_bonferroni6':None}} for a in ARMS if a!='time_ride'},'placebo':{},'fixed_edge_panel':[]};write(p/'pilot_report.json',report);write(p/'manifest.json',{'design_sha256':did,'files':{str(f.relative_to(p)):digest(f) for f in p.rglob('*.json')}})
            r=audit(root);self.assertEqual(r['verified_simulation_checkpoints'],331);self.assertFalse(r['authorization_for_main_campaign'])
            (p/'runs/pilot_21001_time_ride.json').unlink()
            with self.assertRaises(ValueError):audit(root)
if __name__=='__main__':unittest.main()
