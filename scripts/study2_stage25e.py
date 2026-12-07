#!/usr/bin/env python3
"""25E read-only confirmation audit, frozen analysis and evidence export."""
import hashlib, json, math, os, shutil, zipfile
from pathlib import Path
import study2_stage25c as c
import study2_confirm_analysis as stats
b=c.b
read,digest,require,verify_files=c.read,c.digest,c.require,c.verify_files
APPROVED='39d87cf6caa7fb2d3253fc4ddb108376dbbf5420079a14194fc2be3de945dbcb'
FREEZE_SHA='4961b926ec2b4a5c4af022f3fd94139ff02b26e069e77fe0f9f9b83cb8f4ce63'
RUN_SHA='4ebbbcfe270a8c0a3c42246a97ac857fd7f97e7ab7e0554cee9e0686315b51a5'
OUT='results/study2/analysis_v1'

def collect(row,city,arm,seed):
    result=row['result']
    require(result['summary']['seed']==seed,'seed mismatch')
    diag=stats.seed_diagnostics(row)
    return result,b.analysis.metric_row(city,arm,result),dict(city=city,arm=arm,seed=seed,**diag)

def inventory(root):
    protocol,fh=c.frozen(root,APPROVED)
    require(fh==FREEZE_SHA,'unexpected freeze manifest')
    out=root/c.OUT;man=read(out/'manifest.json')
    require(digest(out/'manifest.json')==RUN_SHA,'unexpected completed run manifest')
    expected={'design.json'}|{'runs/'+key for key in c.keys()}
    require(man['status']=='CONFIRMATORY_COMPLETE' and man['jobs']==7200 and man['protocol_sha256']==APPROVED and man['freeze_manifest_sha256']==fh and set(man['files'])==expected,'manifest scope mismatch')
    require(read(out/'design.json')==dict(protocol_sha256=APPROVED,freeze_manifest_sha256=fh,job_count=7200,job_keys=sorted(c.keys())),'design mismatch')
    require({q.name for q in (out/'runs').iterdir()}==c.keys() and not list((out/'failures').iterdir()),'unexpected runs or failures')
    verify_files(out,man['files'])
    return protocol,man

def pack(target,mapping):
    """Stream compression and verify all entry hashes against source bytes."""
    require(len(mapping)==len(set(mapping)),'duplicate entry')
    expected={name:digest(path) for name,path in mapping.items()}
    partial=target.with_suffix('.zip.partial')
    try:
        with zipfile.ZipFile(partial,'w',zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
            for name,path in mapping.items():z.write(path,name)
        with zipfile.ZipFile(partial) as z:
            require(len(z.namelist())==len(expected) and set(z.namelist())==set(expected),'archive inventory')
            for name,sha in expected.items():
                h=hashlib.sha256()
                with z.open(name) as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
                require(h.hexdigest()==sha,'archive checksum mismatch '+name)
        os.replace(partial,target)
    finally:
        if partial.exists():partial.unlink()
    return digest(target)

def main(root=c.ROOT):
    root=Path(root);out=root/OUT;run=root/c.OUT
    with c.m.lock(out):
        require(shutil.disk_usage(root).free>2*c.GIB+sum(q.stat().st_size for q in (run/'runs').glob('*.json')),'storage projection fails; no simulation files removed')
        protocol,man=inventory(root)
        plan,sources,paths,hashes,mp,mh=c.inspect(root,protocol)
        print('25E frozen protocol, prior studies, environment and run manifest verified',flush=True)
        cells={city:{arm:[] for arm in b.ARMS} for city in b.a.CITIES};metrics=[];runtime=[];done=0
        diagpath=out/'seed_diagnostics.jsonl';partial=out/'seed_diagnostics.jsonl.partial'
        try:
            with partial.open('w',encoding='utf-8') as df:
                for city in b.a.CITIES:
                    net=c.m.network(paths[city]);w=protocol['weights'][city];nid=hashes[city]
                    for seed in c.SEEDS:
                        case=b.f.case_for(net,sources[city],seed);c.m.validate_case(case,seed,plan);casehash=c.p.object_hash(case);rows={}
                        for arm in b.ARMS:
                            key=f'{city}_{seed}_{arm}';spec=dict(protocol_sha256=APPROVED,freeze_manifest_sha256=FREEZE_SHA,city=city,seed=seed,arm=arm,case_sha256=casehash,network_sha256=nid,model_sha256=mh)
                            row=b.unpack_checkpoint(run/'runs'/(key+'.json'),spec)['result'];b.validate(row,case,nid,arm,w,mp,mh)
                            r,metric,diag=collect(row,city,arm,seed)
                            if arm.startswith('R-') and w[arm[2:]]==1:require(r==rows['E-'+arm[2:]],'unit-weight mismatch')
                            if arm.startswith('R-') and w[arm[2:]]==0:require(r['assignment_sha256']==rows['T0']['assignment_sha256'],'zero-weight mismatch')
                            rows[arm]=r;cells[city][arm].append(r);metrics.append(metric);runtime.append(row['wall_s']);df.write(json.dumps(diag,sort_keys=True,allow_nan=False)+'\n');done+=1
                            if done%360==0:print('25E VERIFIED',done,'/ 7200',flush=True)
                    net.clear_cache();del net
            require(done==7200,'incomplete verification');os.replace(partial,diagpath)
        finally:
            if partial.exists():partial.unlink()
        report=stats.analyze(cells,c.SEEDS)
        report['provenance']=dict(protocol_sha256=APPROVED,freeze_manifest_sha256=FREEZE_SHA,confirmatory_manifest_sha256=RUN_SHA,jobs=done,sum_run_wall_s=math.fsum(runtime),study1_manifests=protocol['study1_manifests'],weights=protocol['weights'],analysis_source_sha256=digest(root/'scripts/study2_confirm_analysis.py'),note='Frozen analysis; shadow diagnostics descriptive per seed, T0 shared-state comparisons; no simulator execution.')
        c.p.atomic(out/'analysis_report.json',report)
        b.analysis.write_csv(out/'run_metrics.csv',metrics)
        effects={city:{ident:b.analysis.effects(cells,city,ref,target) for ident,ref,target,ni in b.CONTRASTS} for city in b.a.CITIES}
        b.analysis.write_csv(out/'primary_seed_effects.csv',[dict(city=city,seed=seed,**{ident:values[i] for ident,values in effects[city].items()}) for city in b.a.CITIES for i,seed in enumerate(c.SEEDS)])
        # Verify again before archiving. The frozen inputs and all Study 1 records remain unchanged.
        c.inspect(root,protocol);inventory(root)
        outputs=['analysis_report.json','run_metrics.csv','primary_seed_effects.csv','seed_diagnostics.jsonl']
        mapping={'analysis/'+k:out/k for k in outputs}
        mapping.update({'confirmatory/'+k:run/k for k in sorted(set(man['files'])|{'manifest.json'})})
        mapping.update({'freeze/'+k:root/c.FREEZE/k for k in ('manifest.json','protocol.json','approval.json')})
        mapping.update({'sources/'+k:root/k for k in protocol['source_sha256']})
        for k in ('scripts/study2_stage25e.py','docs/STUDY2_STAGE25E.md','STUDY2_25E_BASELINE_SHA256.txt','STUDY2_25E_UPDATED_SHA256.txt'):
            mapping['sources/'+k]=root/k
        for folder,files in ((b.a.OUT,('manifest.json','design.json','calibration.json')),(b.OUT,('manifest.json','design.json','development_report.json'))):
            for k in files:mapping['lineage/'+folder+'/'+k]=root/folder/k
        c.p.atomic(out/'manifest.json',dict(status='ANALYSIS_COMPLETE',protocol_sha256=APPROVED,confirmatory_manifest_sha256=RUN_SHA,files={k:digest(v) for k,v in mapping.items()}))
        mapping['analysis/manifest.json']=out/'manifest.json'
        target=out/'Fleets_STUDY2_25E_confirmatory_evidence.zip';sha=pack(target,mapping)
        for ident,r in report['primary'].items():print('PRIMARY',ident,'mean',r['energy']['mean'],'CI',r['energy']['ci'],'Holm p',r['holm_p'],'NI lower',r['bonferroni_ni_lower'],'service',r['service']['all_pass'],'favorable',r['favorable_energy_service'],flush=True)
        print('STUDY2 25E COMPLETE — 7200 CHECKPOINTS VERIFIED; 8 FROZEN HYPOTHESES ANALYZED; NO NEW SIMULATIONS',flush=True)
        print('EVIDENCE',target,'SHA256',sha,flush=True)

if __name__=='__main__':main()
