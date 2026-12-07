"""Create a lossless BEV subset and provisional interval-level quality audit.
No current sign or gradient unit is assumed. No model fitting is performed.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict

COMMIT = '549403600cf53c749cef57dff40ca8ed0622f2ec'
ARCHIVE_HASH = '4ce320ef96f7a9197e4c2673de70162ab705acf16ff1b2c544ceb2b0bb73d48e'
EXPECTED = {10: (167257, 201), 455: (303824, 293), 541: (5227, 10)}
FIELDS = ['VehId','Trip','DayNum','Timestamp(ms)','Vehicle Speed[km/h]',
          'HV Battery Current[A]','HV Battery Voltage[V]','HV Battery SOC[%]',
          'Gradient','Energy_Consumption']
GAPS = (2, 5, 10, 30)


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (ValueError, TypeError):
        return math.nan


def integer(x):
    v = num(x)
    if math.isfinite(v) and v.is_integer():
        return int(v)
    raise ValueError(f'Invalid integer identifier: {x!r}')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def power_parts(p0, p1, dt):
    """Positive and negative magnitudes of linear power integral, in Wh."""
    if p0 >= 0 and p1 >= 0:
        return (p0+p1)*dt/7200, 0.0
    if p0 <= 0 and p1 <= 0:
        return 0.0, -(p0+p1)*dt/7200
    fraction = abs(p0)/(abs(p0)+abs(p1))
    first, second = abs(p0)*fraction*dt/7200, abs(p1)*(1-fraction)*dt/7200
    return (first, second) if p0 > 0 else (second, first)


def scan(archive, out):
    groups = defaultdict(list)
    raw_counts = Counter()
    soc_counts = Counter()
    total = 0
    # Union all weekly headers before writing; preserve raw fields by name.
    # Missing optional fields remain blank in the raw export and NaN in analysis.
    required = set(FIELDS[:7])
    with zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if n.lower().endswith('.csv') and '__MACOSX' not in n)
        if not names or len(names) != len(set(names)):
            raise ValueError('No CSV files or duplicate archive member name')
        header = []
        schemas = {}
        for name in names:
            with z.open(name) as f:
                r = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig', newline=''))
                columns = next(r, [])
                if not columns or len(set(columns)) != len(columns) or any(not c.strip() for c in columns):
                    raise ValueError(f'Empty or duplicate column names in {name}')
                if {'source_file','source_record'} & set(columns):
                    raise ValueError(f'Reserved provenance column in {name}')
                missing = sorted(required - set(columns))
                if missing:
                    raise ValueError(f'Missing required measurement columns in {name}: {missing}')
                schemas[name] = columns
                header.extend(c for c in columns if c not in header)
        # Include optional analysis fields even if absent from every source.
        header.extend(c for c in FIELDS if c not in header)
        reference = schemas[names[0]]
        report = {'reference_file': names[0], 'union_columns': header,
                  'required_columns': sorted(required), 'files': {}}
        for name, columns in schemas.items():
            added = sorted(set(columns)-set(reference))
            removed = sorted(set(reference)-set(columns))
            missing_optional = sorted(set(FIELDS)-set(columns))
            report['files'][name] = {'columns': columns, 'added_vs_first': added,
                                     'removed_vs_first': removed,
                                     'missing_optional_analysis_columns': missing_optional,
                                     'columns_reordered_only': not added and not removed and columns != reference}
            if columns != reference:
                print(f'Schema variation {name}: added={added}, removed={removed}, missing_optional={missing_optional}', flush=True)
        (out/'schema_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(f'Header audit: {len(names)} files; {len(header)} union columns', flush=True)
        with gzip.open(out/'bev_samples.csv.gz', 'wt', encoding='utf-8', newline='') as dst:
            w = csv.writer(dst)
            w.writerow(['source_file','source_record']+header)
            for name in names:
                with z.open(name) as f:
                    r = csv.reader(io.TextIOWrapper(f, encoding='utf-8-sig', newline=''))
                    columns = next(r)
                    if columns != schemas[name]:
                        raise ValueError(f'Header changed between passes in {name}')
                    ix = {c: i for i, c in enumerate(columns)}
                    order = [ix.get(c) for c in header]
                    for record, row in enumerate(r, 1):
                        total += 1
                        if len(row) != len(columns):
                            raise ValueError(f'Malformed row: {name}:{record}')
                        v = num(row[ix['VehId']])
                        if v not in EXPECTED:
                            continue
                        v = int(v)
                        trip = integer(row[ix['Trip']])
                        vals = tuple(num(row[ix[c]]) if c in ix else math.nan for c in FIELDS[2:])
                        groups[v,trip].append(vals)
                        raw_counts[v] += 1
                        if 0 <= vals[5] <= 100:
                            soc_counts[v] += 1
                        w.writerow([name,record]+[row[i] if i is not None else '' for i in order])
                print(f'Scanned {name}; BEV records retained={sum(raw_counts.values())}', flush=True)
    return groups, raw_counts, soc_counts, total, len(names)


def analyze(groups, out):
    trip_rows = []
    vehicle = defaultdict(Counter)
    with gzip.open(out/'intervals.csv.gz','wt',encoding='utf-8',newline='') as f:
        w = csv.writer(f)
        w.writerow(['vehicle_id','trip_id','t0_ms','t1_ms','dt_s','speed0_kmh','speed1_kmh',
                    'distance_m','acceleration_m_s2','power0_raw_W','power1_raw_W',
                    'signed_IV_Wh','positive_IV_Wh','negative_IV_magnitude_Wh',
                    'soc0_pct','soc1_pct','gradient0_raw','gradient1_raw','grade_available',
                    'within_10s'])
        for (v, trip), rows in sorted(groups.items()):
            q = Counter()
            # vals: day, timestamp, speed, current, voltage, SOC, gradient, source energy.
            q['rows'] = len(rows)
            q['invalid_timestamp'] = sum(not math.isfinite(r[1]) for r in rows)
            q['original_time_reversals'] = sum(b[1]<a[1] for a,b in zip(rows,rows[1:]))
            ordered = sorted((r for r in rows if math.isfinite(r[1])), key=lambda r:r[1])
            dup = Counter(r[1] for r in ordered)
            q['duplicate_timestamp_rows'] = sum(n for n in dup.values() if n>1)
            q['span_s'] = (ordered[-1][1]-ordered[0][1])/1000 if ordered else 0
            q['source_energy_sum_raw'] = math.fsum(r[7] for r in rows if math.isfinite(r[7]))
            q['source_energy_valid_rows'] = sum(math.isfinite(r[7]) for r in rows)
            for a,b in zip(ordered,ordered[1:]):
                dt = (b[1]-a[1])/1000
                q['adjacent_pairs'] += 1
                if dt <= 0 or dup[a[1]]>1 or dup[b[1]]>1:
                    q['excluded_duplicate_pairs'] += 1
                    continue
                if q['invalid_timestamp']:
                    # Do not silently bridge a missing time point in a trip.
                    q['excluded_bad_timestamp_trip_pairs'] += 1
                    continue
                if dt>30:
                    q['excluded_gap_gt30_pairs'] += 1
                    q['gap_gt30_s'] += dt
                    continue
                if not all(math.isfinite(r[i]) for r in (a,b) for i in (2,3,4)) or min(a[2],b[2])<0 or min(a[4],b[4])<=0:
                    q['excluded_invalid_measurement_pairs'] += 1
                    continue
                p0,p1=a[3]*a[4],b[3]*b[4]
                pos,neg=power_parts(p0,p1,dt)
                dist=(a[2]+b[2])*dt/7.2
                acc=(b[2]-a[2])/3.6/dt
                grade = all(math.isfinite(r[6]) for r in (a,b))
                for gap in GAPS:
                    if dt<=gap:
                        q[f'pairs_{gap}s'] += 1
                        q[f'covered_{gap}s'] += dt
                        q[f'distance_m_{gap}s'] += dist
                        q[f'positive_Wh_{gap}s'] += pos
                        q[f'negative_Wh_{gap}s'] += neg
                if dt<=10:
                    q['grade_available_pairs_10s'] += int(grade)
                    if all(0<=r[5]<=100 for r in (a,b)):
                        delta=b[5]-a[5]
                        if delta < 0:
                            q['soc_down_pairs'] += 1
                            q['soc_down_raw_Wh'] += pos-neg
                        elif delta > 0:
                            q['soc_up_pairs'] += 1
                            q['soc_up_raw_Wh'] += pos-neg
                w.writerow([v,trip,a[1],b[1],dt,a[2],b[2],dist,acc,p0,p1,pos-neg,pos,neg,
                            a[5],b[5],a[6],b[6],int(grade),int(dt<=10)])
            soc_delta = None
            if len(ordered)>=2 and all(0<=r[5]<=100 for r in (ordered[0],ordered[-1])):
                soc_delta=ordered[-1][5]-ordered[0][5]
            coverage=q['covered_10s']/q['span_s'] if q['span_s']>0 else 0
            raw=q['positive_Wh_10s']-q['negative_Wh_10s']
            row=dict(q)
            row.update(vehicle_id=v,trip_id=trip,soc_change_pct=soc_delta,coverage_10s=coverage,
                       raw_signed_IV_Wh_10s=raw)
            # A provisional coverage screen, not a final inclusion decision.
            row['candidate_10s_95pct']=int(coverage>=.95 and q['distance_m_10s']>0 and not q['invalid_timestamp'])
            trip_rows.append(row)
            vehicle[v].update(q)
            vehicle[v]['trips'] += 1
            vehicle[v]['candidate_10s_95pct'] += row['candidate_10s_95pct']
            if row['candidate_10s_95pct'] and soc_delta is not None and soc_delta !=0 and raw!=0:
                vehicle[v]['informative_trip_soc_sign'] += 1
                vehicle[v]['positive_discharge_sign_agreement'] += int(raw*soc_delta<0)
                vehicle[v]['negative_discharge_sign_agreement'] += int(raw*soc_delta>0)
    fields=['vehicle_id','trip_id','soc_change_pct','coverage_10s','raw_signed_IV_Wh_10s','candidate_10s_95pct']
    fields += sorted(set().union(*(r.keys() for r in trip_rows))-set(fields))
    with open(out/'trip_quality.csv','w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader(); w.writerows(trip_rows)
    return vehicle


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('.'))
    args=ap.parse_args()
    root=args.root.resolve(); repo=root/'data/eved/source'; parent=root/'data/eved/processed'
    parent.mkdir(parents=True,exist_ok=True)
    final=parent/'step17c'
    if final.exists():
        raise SystemExit(f'Output already exists: {final}; refusing overwrite')
    if shutil.disk_usage(parent).free<2*1024**3:
        raise SystemExit('Need at least 2 GiB free for temporary archive and output')
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    commit=git('rev-parse','HEAD').decode().strip()
    if commit!=COMMIT:
        raise SystemExit(f'Unexpected source commit: {commit}')
    with tempfile.TemporaryDirectory(prefix='.step17c_',dir=parent) as temp:
        work=Path(temp); out=work/'output'; out.mkdir(); archive=work/'eVED.zip'
        with open(archive,'wb') as f:
            subprocess.run(['git','-C',str(repo),'cat-file','blob','HEAD:data/eVED.zip'],stdout=f,check=True)
        sha=digest(archive)
        if sha!=ARCHIVE_HASH:
            raise SystemExit(f'Unexpected archive SHA-256: {sha}')
        nb=json.loads(git('show','HEAD:code/EnergyConsumptionCalculation.ipynb'))
        code='\n\n'.join(''.join(cell.get('source',[])) for cell in nb['cells'] if cell.get('cell_type')=='code')
        (out/'source_energy_notebook_code.txt').write_text(code,encoding='utf-8')
        groups, counts, soc, total, files=scan(archive,out)
        observed={v:(counts[v],sum(k[0]==v for k in groups)) for v in EXPECTED}
        if (observed,total,files)!=(EXPECTED,22436808,54):
            raise SystemExit(f'Coverage differs from STEP 17B: {observed}, {total}, {files}')
        archive.unlink()
        result=analyze(groups,out)
        report={'commit':commit,'archive_sha256':sha,'total_rows':total,'csv_files':files,
                'sign_convention':'unresolved; raw I*V retained','gradient_unit':'unresolved; raw retained',
                'processor_sha256':digest(Path(__file__)), 'python_version':sys.version,
                'gap_thresholds_s':GAPS,'provisional_coverage_screen':.95,'vehicles':{}}
        for v in sorted(EXPECTED):
            q=result[v]; q['soc_valid_rows']=soc[v]
            report['vehicles'][str(v)]=dict(q)
            print(f'\nVEHICLE {v}: {counts[v]} rows, {q["trips"]} trips')
            print(f'SOC coverage: {soc[v]}/{counts[v]} ({100*soc[v]/counts[v]:.2f}%)')
            print(f'Duplicate timestamp rows: {q["duplicate_timestamp_rows"]}; invalid timestamps: {q["invalid_timestamp"]}')
            print(f'Gaps >30 s: {q["excluded_gap_gt30_pairs"]}')
            for gap in GAPS:
                pct=100*q[f'covered_{gap}s']/q['span_s'] if q['span_s'] else 0
                net=q[f'positive_Wh_{gap}s']-q[f'negative_Wh_{gap}s']
                print(f'Gap <= {gap}s: {q[f"pairs_{gap}s"]} pairs, coverage {pct:.2f}%, distance {q[f"distance_m_{gap}s"]/1000:.2f} km, raw net {net:.2f} Wh')
            print(f'Provisional >=95% duration coverage, 10s gap and positive distance: {q["candidate_10s_95pct"]} trips')
            print(f'Raw signed IV integral (10s) Wh: {q["positive_Wh_10s"]-q["negative_Wh_10s"]:.3f}')
            print(f'SOC sign diagnostic: {q["positive_discharge_sign_agreement"]} positive-discharge / {q["negative_discharge_sign_agreement"]} negative-discharge agreements, {q["informative_trip_soc_sign"]} informative trips')
        (out/'quality_report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        print('\n=== SOURCE NOTEBOOK: RELEVANT CODE LINES (not executed) ===')
        for line in code.splitlines():
            if any(k in line.lower() for k in ('battery current','battery voltage','energy_consumption','3600','3600000','gradient')):
                print(line[:500])
        manifest={p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir())}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        os.rename(out,final)
    print(f'Outputs: {final}')
    print('STEP 17C PASS: BEV subset and provisional interval audit completed; sign/units and final inclusion rules pending')


if __name__=='__main__':
    main()
