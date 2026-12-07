import unittest
import tempfile
import json
import csv
import gzip
from pathlib import Path
from step17d_eved_partitions import partition, verify_inputs, digest, INPUTS, load_trips


def fixture():
    t={}
    for v in (10,455):
        for i in range(10):
            t[v,i]={'eligible':True,'day_min':i,'day_max':i}
    t[541,0]={'eligible':True,'day_min':0,'day_max':0}
    return t

class PartitionTests(unittest.TestCase):
    def test_cutoffs(self):
        p,c=partition(fixture()); self.assertEqual(c['10']['validation_first_day'],7); self.assertEqual(c['10']['test_first_day'],8)
        self.assertEqual(p[10,6],'train'); self.assertEqual(p[10,7],'validation'); self.assertEqual(p[10,8],'test')
    def test_external(self):
        p,_=partition(fixture()); self.assertEqual(p[541,0],'external_vehicle')
    def test_excluded(self):
        t=fixture(); t[10,0]['eligible']=False; p,_=partition(t); self.assertEqual(p[10,0],'quality_excluded')
    def test_crossing(self):
        t=fixture(); t[10,6]['day_max']=7; p,_=partition(t); self.assertEqual(p[10,6],'boundary_embargo')
    def test_same_day(self):
        t=fixture(); t[10,99]={'eligible':True,'day_min':7,'day_max':7}; p,_=partition(t); self.assertEqual(p[10,99],p[10,7])
    def test_repeatability(self):
        t=fixture(); self.assertEqual(partition(t),partition(dict(reversed(list(t.items())))))
    def test_too_few_days(self):
        t=fixture(); t={k:v for k,v in t.items() if k[0]!=10 or k[1]<5}; self.assertRaises(ValueError,partition,t)
    def test_load_trips(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'trip_quality.csv').write_text('vehicle_id,trip_id,candidate_10s_95pct,coverage_10s,rows\n10,1,1,1,2\n')
            with gzip.open(p/'bev_samples.csv.gz','wt') as f:
                f.write('VehId,Trip,DayNum\n10,1,4.99\n10,1,5.01\n')
            t=load_trips(p)[10,1]; self.assertEqual((t['rows'],t['day_min'],t['day_max']),(2,4,5))
            (p/'trip_quality.csv').write_text('vehicle_id,trip_id,candidate_10s_95pct,coverage_10s,rows\n10,1,1,1,3\n')
            self.assertRaises(ValueError,load_trips,p)
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); m={}
            for n in INPUTS:
                (p/n).write_text(n); m[n]={'sha256':digest(p/n),'bytes':(p/n).stat().st_size}
            (p/'manifest.json').write_text(json.dumps(m)); self.assertEqual(verify_inputs(p),m)
            (p/INPUTS[0]).write_text('changed'); self.assertRaises(ValueError,verify_inputs,p)

if __name__=='__main__': unittest.main()
