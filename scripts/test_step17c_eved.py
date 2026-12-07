import csv
import gzip
import io
import json
import math
import tempfile
import unittest
import zipfile
from pathlib import Path

from step17c_eved import FIELDS, analyze, power_parts, scan


def row(t,speed=36,current=10,voltage=360,soc=50,grade=0):
    return (1,t,speed,current,voltage,soc,grade,0)


class Tests(unittest.TestCase):
    def test_constant_power(self):
        self.assertEqual(power_parts(3600,3600,1),(1,0))
        self.assertEqual(power_parts(-3600,-3600,1),(0,1))
    def test_crossing(self):
        self.assertEqual(power_parts(3600,-3600,2),(.5,.5))
        self.assertEqual(power_parts(-3600,3600,2),(.5,.5))
    def test_scan_and_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); archive=out/'test.zip'
            s=io.StringIO(); w=csv.writer(s); w.writerow(FIELDS+['extra'])
            w.writerow([10,1,*row(0), 'preserve'])
            w.writerow([10,1,*row(1000,soc=49),'preserve'])
            w.writerow([999,1,*row(1000),'other'])
            with zipfile.ZipFile(archive,'w') as z: z.writestr('one.csv',s.getvalue())
            groups,counts,soc,total,n=scan(archive,out)
            self.assertEqual((counts[10],soc[10],total,n),(2,2,3,1))
            with gzip.open(out/'bev_samples.csv.gz','rt') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),2); self.assertEqual(rows[0]['extra'],'preserve')
            q=analyze(groups,out)[10]
            self.assertEqual(q['pairs_2s'],1); self.assertEqual(q['positive_Wh_10s'],1)
            self.assertEqual(q['distance_m_10s'],10); self.assertEqual(q['positive_discharge_sign_agreement'],1)
    def test_schema_union_and_reordering(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); archive=out/'test.zip'
            def make(cols, values):
                buf=io.StringIO(); w=csv.writer(buf); w.writerow(cols)
                w.writerow([values[c] for c in cols]); return buf.getvalue()
            a=dict(zip(FIELDS,[10,1,*row(0)])); a['first_only']='alpha'
            b=dict(zip(FIELDS,[10,1,*row(1000,soc=49)])); b['second_only']='beta'
            del b['Gradient']
            c=dict(zip(FIELDS,[10,1,*row(2000,soc=48)])); c['first_only']='gamma'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('a.csv',make(list(a),a))
                z.writestr('b.csv',make(list(reversed(b)),b))
                z.writestr('c.csv',make(list(reversed(c)),c))
            g,counts,soc,total,n=scan(archive,out)
            self.assertEqual((counts[10],soc[10],total,n),(3,3,3,3))
            self.assertTrue(math.isnan(g[10,1][1][6]))
            with gzip.open(out/'bev_samples.csv.gz','rt') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([(r['first_only'],r['second_only']) for r in rows], [('alpha',''),('','beta'),('gamma','')])
            self.assertEqual(rows[1]['Timestamp(ms)'],'1000')
            self.assertEqual(rows[1]['Gradient'],'')
            rep=json.loads((out/'schema_report.json').read_text())
            self.assertEqual(rep['files']['b.csv']['missing_optional_analysis_columns'],['Gradient'])
            self.assertTrue(rep['files']['c.csv']['columns_reordered_only'])
            q=analyze(g,out)[10]
            self.assertEqual(q['pairs_10s'],2); self.assertEqual(q['positive_Wh_10s'],2)
    def test_required_column_missing(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); archive=out/'test.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('bad.csv',','.join(c for c in FIELDS if c!='HV Battery Voltage[V]')+'\n')
            with self.assertRaisesRegex(ValueError,'Missing required measurement columns.*Voltage'):
                scan(archive,out)
            self.assertFalse((out/'bev_samples.csv.gz').exists())
    def test_duplicate_columns_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); archive=out/'test.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('bad.csv',','.join(FIELDS+['VehId'])+'\n')
            with self.assertRaisesRegex(ValueError,'duplicate column'):
                scan(archive,out)
    def test_malformed_row_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); archive=out/'test.zip'
            with zipfile.ZipFile(archive,'w') as z:
                z.writestr('bad.csv',','.join(FIELDS)+'\n10,1\n')
            with self.assertRaisesRegex(ValueError,'Malformed row'):
                scan(archive,out)
    def test_gaps_duplicates_and_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            g={(10,1):[row(0),row(1000),row(1000),row(2000),row(33000),row(38000),row(39000,voltage=0)],
               (10,2):[row(0),row(math.nan),row(1000)]}
            q=analyze(g,out)[10]
            self.assertEqual(q['duplicate_timestamp_rows'],2)
            self.assertEqual(q['excluded_duplicate_pairs'],3)
            self.assertEqual(q['excluded_gap_gt30_pairs'],1)
            self.assertEqual(q['excluded_invalid_measurement_pairs'],1)
            self.assertEqual(q['excluded_bad_timestamp_trip_pairs'],1)
            self.assertEqual(q['pairs_2s'],0); self.assertEqual(q['pairs_5s'],1)
            self.assertEqual(q['candidate_10s_95pct'],0)
    def test_missing_grade_retained(self):
        with tempfile.TemporaryDirectory() as d:
            q=analyze({(455,1):[row(0,grade=math.nan),row(1000)]},Path(d))[455]
            self.assertEqual(q['pairs_10s'],1); self.assertEqual(q['grade_available_pairs_10s'],0)

if __name__=='__main__': unittest.main()
