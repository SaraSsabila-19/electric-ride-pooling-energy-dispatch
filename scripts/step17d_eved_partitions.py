"""Freeze reproducible, trip-disjoint eVED development and evaluation partitions.
No model is fitted; no held-out energy outcomes are summarized.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from collections import Counter, defaultdict

EXPECTED = {10: (167257, 201, 161), 455: (303824, 293, 263), 541: (5227, 10, 10)}
INPUTS = ('bev_samples.csv.gz', 'intervals.csv.gz', 'trip_quality.csv', 'quality_report.json', 'schema_report.json', 'source_energy_notebook_code.txt')
PARTS = ('train', 'validation', 'test', 'external_vehicle', 'boundary_embargo', 'quality_excluded')


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_inputs(source):
    m = json.loads((source/'manifest.json').read_text())
    for name in INPUTS:
        p = source/name
        if m[name]['bytes'] != p.stat().st_size or m[name]['sha256'] != digest(p):
            raise ValueError(f'STEP 17C integrity failure: {name}')
    return m


def load_trips(source):
    trips = {}
    with (source/'trip_quality.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            key = (int(r['vehicle_id']), int(r['trip_id']))
            if key in trips:
                raise ValueError(f'Duplicate trip {key}')
            eligible = int(r['candidate_10s_95pct'])
            coverage = float(r['coverage_10s'])
            if eligible not in (0, 1) or not math.isfinite(coverage) or not 0 <= coverage <= 1.000000001:
                raise ValueError(f'Invalid quality record {key}')
            trips[key] = {'eligible': bool(eligible), 'expected_rows': int(r['rows']),
                          'coverage_10s': coverage, 'rows': 0, 'day_min': None, 'day_max': None}
    with gzip.open(source/'bev_samples.csv.gz', 'rt', newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            key = (int(float(r['VehId'])), int(float(r['Trip'])))
            if key not in trips:
                raise ValueError(f'Unknown sample trip {key}')
            t = trips[key]
            day = float(r['DayNum'])
            if not math.isfinite(day):
                raise ValueError(f'Invalid day {key}')
            day = math.floor(day)
            t['rows'] += 1
            t['day_min'] = day if t['day_min'] is None else min(t['day_min'], day)
            t['day_max'] = day if t['day_max'] is None else max(t['day_max'], day)
    for k,t in trips.items():
        if not t['rows'] or t['rows'] != t['expected_rows']:
            raise ValueError(f'Sample count mismatch {k}')
    return trips


def partition(trips, development=(10,455), external=541):
    if external in development or len(set(development)) != len(development):
        raise ValueError('Overlapping vehicle roles')
    result, cutoffs = {}, {}
    for k,t in trips.items():
        if k[0] not in (*development,external):
            raise ValueError(f'Unexpected vehicle {k[0]}')
        if t['day_min'] is None or t['day_max'] < t['day_min']:
            raise ValueError(f'Invalid day range {k}')
        if not t['eligible']:
            result[k] = 'quality_excluded'
        elif k[0] == external:
            result[k] = 'external_vehicle'
    for v in development:
        eligible = {k:t for k,t in trips.items() if k[0]==v and t['eligible']}
        # Count distinct observed trip-start days, not labels or energy outcomes.
        days = sorted({t['day_min'] for t in eligible.values()})
        n = len(days)
        if n < 7:
            raise ValueError(f'Insufficient distinct eligible start days for vehicle {v}')
        i = min(n-2,max(1,round(.70*n)))
        j = min(n-1,max(i+1,round(.85*n)))
        a,b = days[i], days[j]
        cutoffs[str(v)] = {'validation_first_day': a, 'test_first_day': b, 'eligible_start_days': n}
        for k,t in eligible.items():
            lo,hi=t['day_min'],t['day_max']
            if hi<a: part='train'
            elif lo>=a and hi<b: part='validation'
            elif lo>=b: part='test'
            else: part='boundary_embargo'
            result[k]=part
        for part in ('train','validation','test'):
            if not any(k[0]==v and p==part for k,p in result.items()):
                raise ValueError(f'Empty {part} for vehicle {v}')
    if not any(p=='external_vehicle' for p in result.values()):
        raise ValueError('Empty external vehicle evaluation')
    if set(result)!=set(trips):
        raise ValueError('Incomplete partition')
    return result,cutoffs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('.'))
    args=ap.parse_args()
    parent=args.root.resolve()/'data/eved/processed'
    source=parent/'step17c'; final=parent/'step17d'
    if final.exists():
        raise SystemExit(f'Output already exists: {final}; refusing overwrite')
    manifest=verify_inputs(source)
    quality=json.loads((source/'quality_report.json').read_text())
    if quality['commit']!='549403600cf53c749cef57dff40ca8ed0622f2ec' or quality['archive_sha256']!='4ce320ef96f7a9197e4c2673de70162ab705acf16ff1b2c544ceb2b0bb73d48e':
        raise ValueError('Unexpected source provenance')
    trips=load_trips(source)
    observed={v:(sum(t['rows'] for k,t in trips.items() if k[0]==v),sum(k[0]==v for k in trips),sum(k[0]==v and t['eligible'] for k,t in trips.items())) for v in EXPECTED}
    if observed!=EXPECTED or {k[0] for k in trips}!=set(EXPECTED):
        raise ValueError(f'Unexpected trip audit totals: {observed}')
    result,cutoffs=partition(trips)
    counts={str(v):{p:{'trips':0,'samples':0} for p in PARTS} for v in EXPECTED}
    for k,p in result.items():
        c=counts[str(k[0])][p]; c['trips']+=1; c['samples']+=trips[k]['rows']
    report={'method':'per-vehicle chronological observed eligible trip-start day cutoffs, 70/15/15 target; crossing trips embargoed',
            'external_vehicle':541,'development_vehicles':[10,455], 'cutoffs':cutoffs,'counts':counts,
            'quality_rule':'STEP 17C provisional 10 s maximum gap, >=95% duration coverage, positive distance, valid timestamps',
            'energy_convention':'battery demand = -raw I*V; 410/412 informative SOC diagnostic agreements; two disagreements retained for audit',
            'gradient_units':'unresolved; no model fitting permitted until confirmed',
            'input_manifest_sha256':digest(source/'manifest.json'), 'input_files':manifest,
            'processor_sha256':digest(Path(__file__)),
            'limitations':'Only 3 same-model vehicles; external evaluation is descriptive (10 candidate trips). Calendar days may overlap across vehicles. Counts are provisional until final measurement quality checks.'}
    with tempfile.TemporaryDirectory(prefix='.step17d_',dir=parent) as temp:
        out=Path(temp)/'output'; out.mkdir()
        with (out/'trip_partitions.csv').open('w',newline='') as f:
            w=csv.writer(f); w.writerow(['vehicle_id','trip_id','partition','eligible','day_min','day_max','sample_rows','coverage_10s'])
            for k,t in sorted(trips.items()):
                w.writerow([*k,result[k],int(t['eligible']),t['day_min'],t['day_max'],t['rows'],t['coverage_10s']])
        (out/'partition_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        (out/'manifest.json').write_text(json.dumps({p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir())},indent=2)+'\n')
        os.rename(out,final)
    print('=== CHRONOLOGICAL TRIP PARTITIONS ===')
    for v,c in counts.items():
        print('Vehicle',v,'cutoffs:',cutoffs.get(v,'held-out vehicle'))
        for p,n in c.items(): print(f'  {p}: {n["trips"]} trips, {n["samples"]} samples')
    print('TOTALS:')
    for p in PARTS:
        print(f'  {p}: {sum(c[p]["trips"] for c in counts.values())} trips, {sum(c[p]["samples"] for c in counts.values())} samples')
    print('Outputs:',final)
    print('STEP 17D PASS: partitions assigned; no model fitting performed')

if __name__=='__main__':
    main()
