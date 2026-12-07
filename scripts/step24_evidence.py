#!/usr/bin/env python3
"""Collect verified manuscript evidence without rerunning simulations or copying raw data."""
from pathlib import Path
import csv, hashlib, json, os, shutil, tempfile, zipfile
import step23_analysis as a
from step21_readiness import read,digest,verify_files,require
ROOT=a.ROOT
ANALYSIS='results/step23/analysis'
MAIN='results/step22/main'
FREEZE='results/step21/freeze'
DEV={
'data/eved/processed/step17c':('schema_report.json','quality_report.json'),
'data/eved/processed/step17d':('partition_report.json',),
'data/eved/processed/step17e':('calibration_report.json',),
'data/eved/processed/step17f':('residual_report.json',),
'data/eved/processed/step18':('evaluation_report.json','selection_lock.json','learned_model.json'),
'data/processed/chicago/step19':('integration_report.json',),
'results/step20':('pilot_report.json',),
'results/step21/preparation':('preparation_report.json','insertion_panel.json'),
'results/step21/pooling':('pooling_report.json',),
'results/step21/final_pilot':('pilot_report.json','design.json'),
'results/step21/recovery':('recovery_report.json','design.json'),
}

def selected_manifest(root,folder,names):
    p=root/folder;m=read(p/'manifest.json');files=m.get('files',m.get('outputs',m))
    for name in names:
        entry=files[name];sha=entry['sha256'] if isinstance(entry,dict) else entry
        verify_files(p,{name:sha})
    return [f'{folder}/{n}' for n in (*names,'manifest.json')]

def csv_count(p):
    with p.open(newline='',encoding='utf-8') as f:return sum(1 for _ in csv.DictReader(f))

def evidence(root):
    plan,_,freeze_hash=a.m.freeze(root)
    mm=read(root/MAIN/'manifest.json');am=read(root/ANALYSIS/'manifest.json');identity=am['identity']
    require(mm['status']=='MAIN_COMPLETE' and mm['protocol_sha256']==a.m.EXPECTED and mm['completed']==8640,'main campaign incomplete')
    require(set(mm['files'])=={'design.json'}|{'runs/'+k+'.json' for k in plan['job_keys']},'main manifest inventory differs')
    require({p.name for p in (root/MAIN/'runs').iterdir()}=={k+'.json' for k in plan['job_keys']} and not list((root/MAIN/'failures').iterdir()),'main checkpoint or failure inventory differs')
    verify_files(root/MAIN,mm['files']);verify_files(root/ANALYSIS,am['files'])
    require(am['analysis_script_sha256']==digest(root/'scripts/step23_analysis.py'),'analysis source differs')
    require(identity['verified_jobs']==8640 and identity['protocol_sha256']==a.m.EXPECTED and identity['freeze_manifest_sha256']==freeze_hash and identity['main_manifest_sha256']==digest(root/MAIN/'manifest.json'),'analysis lineage mismatch')
    r=read(root/ANALYSIS/'analysis_report.json');require(r['status']=='ANALYSIS_COMPLETE' and r['seeds']==360 and all(r[k]==v for k,v in identity.items()),'report identity mismatch')
    require(set(r['primary'])==set(a.FAMILY) and all(v['n']==360 and v['missing']==0 for v in r['primary'].values()),'primary effects incomplete')
    require(csv_count(root/ANALYSIS/'run_metrics.csv')==8640 and csv_count(root/ANALYSIS/'primary_seed_effects.csv')==360,'CSV count mismatch')
    names=[f'{ANALYSIS}/{n}' for n in (*am['files'],'manifest.json')]+[f'{FREEZE}/{n}' for n in ('protocol.json','seed_list.json','manifest.json')]+[f'{MAIN}/{n}' for n in ('manifest.json','design.json')]
    for folder,ns in DEV.items():names.extend(selected_manifest(root,folder,ns))
    names.extend(plan['source_sha256']);names.extend(['scripts/step22_main.py','scripts/step23_analysis.py','scripts/step24_evidence.py','scripts/test_step24_evidence.py','docs/STEP24_MANUSCRIPT_DRAFT.md','docs/STEP24_EVIDENCE.md'])
    names.extend(str(p.relative_to(root)) for p in sorted((root/'docs').glob('STEP*.md')))
    return sorted(set(names)),r

def archive(root,names,out):
    require(not out.exists(),'archive already exists; verify instead of overwriting')
    inventory={}
    for name in sorted(set(names)):
        p=(root/name).resolve();require(p.is_relative_to(root.resolve()) and p.is_file(),'invalid archive member: '+name);inventory[name]=digest(p)
    require(shutil.disk_usage(out.parent).free>sum((root/n).stat().st_size for n in inventory)+2*1024**3,'insufficient storage reserve')
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='evidence-') as tmp:
        stage=Path(tmp)/'bundle.zip'
        with zipfile.ZipFile(stage,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for n in inventory:z.write(root/n,n)
            z.writestr('EVIDENCE_SHA256.json',json.dumps(inventory,indent=2,sort_keys=True)+'\n')
        verify_archive(stage,inventory);os.rename(stage,out)
    return inventory

def verify_archive(out,expected=None):
    with zipfile.ZipFile(out) as z:
        names=z.namelist();require(len(names)==len(set(names)),'duplicate archive member');m=json.loads(z.read('EVIDENCE_SHA256.json'))
        require(set(names)==set(m)|{'EVIDENCE_SHA256.json'},'archive inventory mismatch')
        if expected is not None:require(m==expected,'archive differs from source inventory')
        for n,h in m.items():require(hashlib.sha256(z.read(n)).hexdigest()==h,'archive checksum mismatch: '+n)
    return m

def main(root=ROOT):
    with a.m.lock(root/MAIN):
        names,r=evidence(root);out=root/'results/step24';out.mkdir(parents=True,exist_ok=True);bundle=out/'Fleets_STEP24_manuscript_evidence.zip'
        expected={n:digest(root/n) for n in names}
        m=verify_archive(bundle,expected) if bundle.exists() else archive(root,names,bundle)
        print('VERIFIED MAIN 8640/8640; PRIMARY SEEDS 360; EVIDENCE FILES',len(m))
        print('PRIMARY HOLM REJECTIONS',sum(v['reject_zero'] for v in r['primary'].values()),'OF 6')
        print('TRANSITION BRACKETS',json.dumps(r['transition_brackets']))
        print('EVIDENCE SHA256',digest(bundle));print('BUNDLE BYTES',bundle.stat().st_size)
        print('STEP 24 EVIDENCE READY — MANUSCRIPT REVIEW PENDING');print(bundle)
if __name__=='__main__':main()
