"""Budget gate, Slurm receipts and portable export for Amendment 1."""
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from precision_export import ACCOUNT, OPS, job_records

DEST = OPS/'amendment1'
SRC = Path(__file__).resolve().parents[2]
STUDY = 'studies/ode_insight_20261202/'
DOC = 'docs/report4/ode-insight/'
PARENT = SRC/DOC/'results.json'
PAIRED = SRC/'docs/report4/celeba128-midpoint/paired-results.json'
STEPS = (2,4,8,16)
MODES = [('midpoint',k) for k in STEPS]+[('rk4',8)]
TIMES = (.1,.3,.5,.7,.9)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,allow_nan=False,indent=2)
        f.write('\n')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validated_jobs(ids):
    jobs=job_records(ids)
    check(set(jobs)==set(ids) and all(r['state']=='COMPLETED' and r['exit']=='0:0'
          and r['account']==ACCOUNT and 'gres/gpu=1' in r['allocation'] for r in jobs.values()),
          f'Incomplete or unexpected allocations: {jobs}')
    return jobs


def plan():
    probe=read(DEST/'probe.json')
    jid=(DEST/'probe.job').read_text().strip()
    check(probe['job']==jid, 'Probe job ID')
    elapsed=int(validated_jobs([jid])[jid]['seconds'])
    part=read(PARENT)
    overhead={}
    for k in ('1','8'):
        pilot=read(OPS/'raw'/f'pilot-FID-{k}.json')
        job=part['jobs'][f'FID-{k}']
        overhead[k]=int(job['elapsed'])-pilot['cold_batch_s']-39*pilot['warm_batch_s']
    # Same 40 batches, PNG encoding, staging and full reference. Allow for a slower card.
    fixed=1.6*max(overhead.values())
    seconds={'field': elapsed+320*max(probe['batch_seconds'][1:])}
    for k in STEPS:
        seconds[f'FID-{k}']=40*probe['fid_probe'][str(k)]['batch_seconds']+fixed
    total=elapsed+sum(seconds.values())
    tokens={'A100':'a100','H100':'h100','H200':'h200','L40S':'l40s','RTX 6000':'rtx6000','B200':'b200'}
    types=[v for k,v in tokens.items() if k in probe['gpu'].upper()]
    check(len(types)==1,'Cannot identify GPU type: '+probe['gpu'])
    budget=dict(gpu=probe['gpu'],constraint=types[0],probe_job=jid,probe_gpu_seconds=elapsed,
        historical_fid10k_overhead_seconds=overhead,fid_fixed_seconds=fixed,
        projected_seconds=seconds, time_limit_minutes={n:math.ceil(1.5*v/60) for n,v in seconds.items()},
        total_projected_gpu_hours=total/3600,cap_gpu_hours=5)
    save(DEST/'budget.json', budget)
    print(json.dumps(budget),flush=True)
    if total>5*3600:
        raise ValueError('Projected total exceeds 5 GPU-hours; no full jobs submitted')
    for name, mins in budget['time_limit_minutes'].items():
        args=['field'] if name=='field' else ['fid',name.split('-')[1]]
        cmd=['sbatch','--parsable',f'--constraint={types[0]}',f'--time={mins}',f'--job-name=in6-{name}',
             f'--output={DEST}/%x-%j.out',STUDY+'midpoint_job.sh',*args]
        with (DEST/(name+'.job.json')).open('x') as f:
            job=subprocess.check_output(cmd,cwd=SRC,env={**os.environ,'SBATCH_ACCOUNT':ACCOUNT},text=True).strip()
            json.dump(dict(job=job,command=cmd),f)
        print(name,job,mins,'minutes',flush=True)


def export():
    parent=read(PARENT)
    budget=read(DEST/'budget.json')
    probe=read(DEST/'probe.json')
    names=['field',*(f'FID-{k}' for k in STEPS)]
    ledger={n:read(DEST/(n+'.job.json')) for n in names}
    jobs=validated_jobs([budget['probe_job'],*(r['job'] for r in ledger.values())])
    check(len(jobs)==6 and budget['total_projected_gpu_hours']<=5,'Budget or duplicate allocations')
    pair,=(r for r in read(PAIRED) if r['epoch']==160)
    identity=probe['identity']
    check((identity['path'],identity['sha256'],identity['ema'],identity['weights'],identity['training_substeps'])==
          (pair['checkpoint'],pair['checkpoint_sha256'],.9999,'model_ema1',4),'Paired record identity')
    rec={n:read(DEST/(n+'.json')) for n in names}
    for n,r in rec.items():
        check(r['job']==ledger[n]['job'] and r['identity']==identity and r['gpu']==probe['gpu']
              and r['compiled'] is False,'Allocation, model or GPU: '+n)
    field=rec['field']
    check(field['bank_sha256']==parent['input_bank']['sha256']==probe['bank_sha256']
          and field['images']==2048 and field['batch']==32 and len(field['batch_seconds'])==320
          and all(field[k] is False for k in ('fp32_autocast','matmul_tf32','cudnn_tf32')),'FP32 field/inputs')
    cells={(r['t'],r['method'],r['steps'],r['block']):r for r in field['rows']}
    check(len(cells)==len(field['rows'])==325,'Raw field grid')
    rows=[]
    for method,k in MODES:
        for block in [*range(12),None]:
            samples=[cells[t,method,k,block] for t in TIMES]
            agg={key:sum(r[key] for r in samples) for key in ('base_squared_sum','difference_squared_sum')}
            agg['max_abs']=max(r['max_abs'] for r in samples)
            for t,r in zip((*TIMES,'pooled'),[*samples,agg],strict=True):
                rel=math.sqrt(r['difference_squared_sum']/r['base_squared_sum'])
                check(math.isfinite(rel) and r.get('relative_l2',rel)==rel and (k!=4 or r['max_abs']==rel==0),
                      f'Bad field value at {method} {k}, {block}, {t}')
                rows.append(dict(epoch=160, checkpoint_sha256=identity['sha256'], job=field['job'],gpu=field['gpu'],
                    precision='fp32', method=method,steps=k,t=t,output='velocity' if block is None else 'FFN',
                    block=block,relative_l2=rel,base_squared_sum=r['base_squared_sum'],
                    difference_squared_sum=r['difference_squared_sum'],max_abs=r['max_abs']))
    fids={}
    for k in STEPS:
        f=rec[f'FID-{k}']
        for key in ('seed','images','batch','sampler','reference','autocast','cuda_rng_start_sha256','compiled'):
            check(f[key]==parent['fid10k']['1'][key]==parent['fid10k']['8'][key],'FID pairing: '+key)
        check(f['steps']==k and math.isfinite(f['fid10k']) and f['reference_train_images']==162770,'FID receipt')
        rows.append(dict(epoch=160,checkpoint_sha256=identity['sha256'],job=f['job'],gpu=f['gpu'],
                         precision='bf16',method='midpoint',steps=k,output='FID10k',fid10k=f['fid10k']))
        fids[str(k)]=f
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (DEST/'midpoint-consistency.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    parent['table_sha256']['midpoint-consistency.csv']=sha(DEST/'midpoint-consistency.csv')
    sources=parent['source_sha256']
    old_verifier=sources[STUDY+'verify_export.py']
    for name in ('midpoint_control.py','midpoint_job.sh','midpoint_export.py','verify_export.py'):
        sources[STUDY+name]=sha(SRC/STUDY/name)
    parent['counts']['midpoint_consistency']=len(rows)
    parent['midpoint_control']=dict(parent_manifest_sha256=sha(PARENT),parent_verifier_sha256=old_verifier,
        source_base_commit=(DEST/'source-commit.txt').read_text().strip(),
        protocol=DOC+'protocol.md',protocol_sha256=sha(SRC/DOC/'protocol.md'),
        paired_record=str(PAIRED.relative_to(SRC)),paired_record_sha256=sha(PAIRED),checkpoint=identity,
        raw_workspace=str(DEST),raw_sha256={n:sha(DEST/(n+'.json')) for n in ('probe','budget',*names)},
        timing_probe=probe,budget=budget,jobs=jobs,ledger=ledger,field={k:v for k,v in field.items()
        if k not in ('rows','batch_seconds')},fid10k=fids,
        reading_inputs=dict(pooled_midpoint4_to_16_velocity=next(r['relative_l2'] for r in rows
            if r['output']=='velocity' and r['t']=='pooled' and r['steps']==16),
            fid10k_16_minus_4=fids['16']['fid10k']-fids['4']['fid10k']))
    save(DEST/'results.json',parent)
    print('PASS 390 FP32 comparisons, exact midpoint4, four matched BF16 FID10k, six completed allocations')


if __name__=='__main__':
    {'plan':plan,'collect':export}[sys.argv[1]]()
