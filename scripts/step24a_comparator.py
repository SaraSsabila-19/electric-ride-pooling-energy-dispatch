#!/usr/bin/env python3
"""Post hoc supplementary amendment A1. Never edit original protocol or outcomes."""
import argparse, json, math, time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import step23_analysis as a
from step21_readiness import read, digest, require, verify_files
from fleets.energy.plant import STANDARD_GRAVITY_M_S2 as G
from fleets.energy.information import InformationPolicy

m=a.m; p=m.pilot; ROOT=m.ROOT
CELL='chicago_flat_off'; ARM='time_ride_implied'; MARGIN=1.; SPEED=22/3.6

def derive(params=p.BASE,dispatch=p.ENERGY,speed=SPEED):
    # At zero grade, no clipping, fixed speed: moving energy = A*T + B*R;
    # auxiliary energy also accrues over dwell. R in actual scoring includes dwell.
    A=(params.mass_empty_kg*G*params.c_rr + .5*params.rho_air*params.c_d*params.frontal_area_m2*speed**2)*speed/(3600*params.eta_drive)
    B=params.passenger_mass_kg*G*params.c_rr*speed/(3600*params.eta_drive)
    C=params.aux_power_w/3600
    k=dispatch.alpha*dispatch.time_ref_s/dispatch.energy_ref_wh
    t=dispatch.beta+k*(A+C);r=dispatch.beta_ride+k*B
    return dict(reference_speed_kmh=speed*3.6,empty_traction_wh_per_s=A,passenger_traction_wh_per_passenger_s=B,aux_wh_per_s=C,time_coefficient=t,ride_coefficient=r,beta_ride=r/t)

@contextmanager
def added_arm():
    original=m.f.arm
    def arm(name,mp,mh,p_=None,cal_id=None):
        if name==ARM:return replace(p.STANDARD,beta_ride=derive()['beta_ride']),InformationPolicy('physics'),None
        return original(name,mp,mh,p_,cal_id)
    with patch.object(m.f,'arm',arm):yield

def extra_energy(s):
    if not all(a.finite(s.get(k)) for k in ('plant_net_demand_wh','auxiliary_wh','battery_net_depletion_wh','battery_deficit_wh','battery_overflow_wh','battery_added_wh')):return None
    if any(abs(s[k])>1e-5 for k in ('battery_deficit_wh','battery_overflow_wh','battery_added_wh')):return None
    if not math.isclose(s['plant_net_demand_wh'],s['battery_net_depletion_wh'],abs_tol=1e-5):return None
    return s['plant_net_demand_wh']-s['auxiliary_wh']

def nonaux_effect(b,o,per_completed):
    x,y=extra_energy(b),extra_energy(o)
    if x is None or y is None:return None
    if per_completed:
        if not b['completed'] or not o['completed']:return None
        x/=b['completed'];y/=o['completed']
    return 100*(1-y/x) if x>0 else None

def decomposition(cells):
    arms={};comparisons={}
    for cell,rr in cells.items():
        for arm in rr:
            ss=a.records(cells,cell,arm); base=a.records(cells,cell,'time_ride')
            arms[cell+':'+arm]=dict(aux_wh=a.summary([s['auxiliary_wh'] for s in ss]),aux_share_pct=a.summary([100*s['auxiliary_wh']/s['battery_net_depletion_wh'] if s['battery_net_depletion_wh']>0 else None for s in ss]),nonaux_wh=a.summary([extra_energy(s) for s in ss]),fleet_depletion_pct=a.summary([100*s['battery_net_depletion_wh']/s['initial_battery_wh'] if s['initial_battery_wh']>0 else None for s in ss]),charge_sessions=sum(s['charge_sessions'] for s in ss),reserve_breaches=sum(s['vehicles_ever_below_reserve'] for s in ss),battery_deficit_wh=sum(s['battery_deficit_wh'] for s in ss),battery_overflow_wh=sum(s['battery_overflow_wh'] for s in ss))
            if arm!='time_ride':
                d=a.direct(cells,cell,'time_ride',arm)
                comparisons[cell+':'+arm]=dict(nonaux_total_saving=a.summary([nonaux_effect(b,o,False) for b,o in zip(base,ss,strict=True)]),nonaux_per_completed_saving=a.summary([nonaux_effect(b,o,True) for b,o in zip(base,ss,strict=True)]),wait_p95_difference=d['wait_p95_difference'],ride_p95_difference=d['ride_p95_difference'])
    return dict(arms=arms,comparisons=comparisons)

def supplementary(cells):
    d=a.direct(cells,CELL,ARM,'energy_oracle');v=a.effects(cells,CELL,ARM,'energy_oracle');ci=a.summary(v,.10)
    # TOST equivalence in the prespecified relative saving measure. A non-significant superiority test is not equivalence.
    equivalent=bool(ci['n']==ci['n_expected'] and ci['sd'] is not None and ci['sd']>0 and ci['ci'][0]>-MARGIN and ci['ci'][1]<MARGIN)
    d['energy_equivalence_90ci']=ci;d['energy_equivalence_margin_pp']=MARGIN;d['energy_equivalence_supported']=equivalent
    d['positive_saving_above_1pp']=bool(d['energy']['p'] is not None and d['energy']['missing']==0 and d['energy']['ci'] and d['energy']['ci'][0]>MARGIN and d['service']['all_pass'] is True)
    B,A=a.records(cells,CELL,ARM),a.records(cells,CELL,'energy_oracle')
    d['nonaux_total_saving']=a.summary([nonaux_effect(b,o,False) for b,o in zip(B,A,strict=True)])
    d['nonaux_per_completed_saving']=a.summary([nonaux_effect(b,o,True) for b,o in zip(B,A,strict=True)])
    return dict(oracle_vs_implied=d,implied_vs_standard=a.direct(cells,CELL,'time_ride',ARM),implied_vs_time_only=a.direct(cells,CELL,'time_only',ARM),implied_vs_rolling=a.direct(cells,CELL,'time_ride_equivalent',ARM),decomposition=decomposition(cells))

def main(root=ROOT,execute=False):
    out=root/'results/step24/amendment_A1_v1';main_dir=root/'results/step22/main'
    require(main_dir.is_dir(),'original main results missing')
    with m.lock(out),m.lock(main_dir):
        plan,cells,identity=a.audit(root)
        sources,paths,hashes,mp,mh,scalehash=m.f.work.input_data(root)
        require(hashes==plan['networks'] and mh==plan['model_sha256'] and scalehash==plan['lineage']['scale_manifest'],'input lineage mismatch')
        flat=root/'data/processed/chicago/step19/chicago_flat_counterfactual.graphml';require(digest(flat)==plan['flat_sha256'],'flat graph mismatch')
        doc=root/'docs/STEP24A_AMENDMENT.md'
        design=dict(status='POST_HOC_SUPPLEMENTARY',original=identity,amendment_sha256=digest(doc),script_sha256=digest(Path(__file__)),derivation=derive(),cell=CELL,arm=ARM,seeds=plan['seeds'],jobs=360,cap_s=90,energy_equivalence_margin_pp=MARGIN,primary='oracle vs implied time + ride; 95% paired t CI, 90% equivalence CI; no claim within frozen family',service='original mean gates; conditional per-run p95 descriptive',missing='no inference if any pair missing; no seed replacement or outcome-based stopping')
        path=out/'design.json'
        if path.exists():require(read(path)==design,'amendment differs; refuse overwrite')
        else:p.atomic(path,design)
        print('A1 DESIGN',json.dumps(design),flush=True)
        if not execute:print('A1 PREPARED; no runs launched. --execute authorizes supplementary experiment.');return
        runs=out/'runs';fails=out/'failures';runs.mkdir(exist_ok=True);fails.mkdir(exist_ok=True)
        require(not list(fails.iterdir()),'previous failure requires review')
        expected={f'{CELL}_{seed}_{ARM}.json' for seed in plan['seeds']};require({q.name for q in runs.iterdir()}<=expected,'unexpected checkpoint file')
        original=m.network(paths['chicago']);cases={seed:m.f.case_for(original,sources['chicago'],seed) for seed in plan['seeds']};original.clear_cache();del original
        net=m.network(flat);rows=[];start=time.monotonic()
        with added_arm():
            try:
                for i,seed in enumerate(plan['seeds'],1):
                    c=cases[seed];m.validate_case(c,seed,plan)
                    old=read(main_dir/'runs'/f'{CELL}_{seed}_time_ride.json');require(old['job']['case_sha256']==p.object_hash(c),'case differs from original')
                    spec=m.job_spec(plan,CELL,seed,ARM,c)|dict(amendment_design_sha256=p.object_hash(design),beta_ride=derive()['beta_ride'])
                    key=f'{CELL}_{seed}_{ARM}.json';require(m.budget(root,32768,361-i)['launch_storage_ok'],'storage budget exceeded')
                    row=m.execute_job(runs/key,fails/key,spec,c,mp,net);rows.append(row['result'])
                    print('A1',i,'/ 360',seed,'seconds',round(row['wall_s'],2),'elapsed_min',round((time.monotonic()-start)/60,2),flush=True)
            finally:net.clear_cache()
        require(len(rows)==360 and {q.name for q in runs.iterdir()}==expected,'incomplete supplemental grid')
        require(digest(main_dir/'manifest.json')==identity['main_manifest_sha256'],'original manifest changed');verify_files(main_dir,read(main_dir/'manifest.json')['files']);verify_files(root,plan['source_sha256'])
        cells[CELL][ARM]=rows
        report=supplementary(cells);report.update(status='POST_HOC_COMPLETE',design_sha256=p.object_hash(design))
        rp=out/'report.json';manifest=out/'manifest.json'
        if manifest.exists():verify_files(out,read(manifest)['files']);require(read(rp)==report,'existing supplemental results differ')
        else:
            p.atomic(rp,report);a.write_csv(out/'run_metrics.csv',[a.metric_row(CELL,ARM,r) for r in rows]);p.atomic(manifest,dict(status='POST_HOC_COMPLETE',files={str(q.relative_to(out)):digest(q) for q in [path,rp,out/'run_metrics.csv',*sorted(runs.glob('*.json'))]}))
        print('A1 ORACLE VS IMPLIED',json.dumps(report['oracle_vs_implied']),flush=True)
        print('A1 DIAGNOSTICS',json.dumps({k:{'aux_wh':v['aux_wh']['mean'],'aux_share_pct':v['aux_share_pct']['mean'],'max_fleet_depletion_pct':v['fleet_depletion_pct'].get('maximum'),'charge_sessions':v['charge_sessions'],'reserve_breaches':v['reserve_breaches']} for k,v in report['decomposition']['arms'].items()}),flush=True)
        print('A1 COMPLETE — 360/360 VERIFIED; ORIGINAL 8640 UNCHANGED',flush=True);print('Outputs:',out,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args();main(execute=args.execute)
