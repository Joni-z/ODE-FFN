"""Collect Part 2 measured rows into three tables. No reading is applied."""
import contextlib
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from precision_export import ACCOUNT, OPS, job_records, read

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/report4/ode-insight'
OUT=OPS/'part2'
TARGET=OUT/'curated'
TIMES=(.1,.3,.5,.7,.9)
MODELS=('native','K1','W3','T','G2','M4')
SOURCES=('generative.py','m4_paths.py','part2_measure.py','part2_job.sh','part2_queue.py','part2_export.py',
         'verify_export.py')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def table(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (TARGET/name).open('x',newline='') as f:
        w=csv.DictWriter(f,keys)
        w.writeheader()
        w.writerows(rows)


def hidden_summary(cells):
    token=np.concatenate([c[0] for c in cells])
    energy=np.concatenate([c[1] for c in cells]).sum(axis=0)
    values,idx=np.unique(np.concatenate([c[2] for c in cells]),return_inverse=True)
    counts=np.zeros(len(values),dtype=np.int64)
    np.add.at(counts,idx,np.concatenate([c[3] for c in cells]))
    total=int(counts.sum())
    cumulative=np.cumsum(counts)
    medabs=float(values[np.searchsorted(cumulative,[(total-1)//2,total//2],side='right')].astype(float).mean())
    result=dict(tokens=len(token),entries=total,y_squared_sum=energy[0],q_minus_y_squared_sum=energy[1],
                abs_gt1_count=int(energy[2]),fraction_abs_gt1=energy[2]/total,
                q_minus_y_over_y=math.sqrt(energy[1]/energy[0]),median_abs_y=medabs)
    for i,k in enumerate(('displacement','straightness','integrated_divergence')):
        result[k+'_median'],result[k+'_p90']=np.quantile(token[:,i],[.5,.9])
    result['integrated_divergence_mean']=float(token[:,2].mean())
    return result


def hidden_rows():
    ops=read(OUT/'operators.json')
    identities={r['epoch']:r for r in ops['identities']}
    rows=[dict(kind='operator',model='M4',sha256=identities[r['epoch']]['sha256'],**r) for r in ops['rows']]
    receipt=read(OUT/'hidden.json')
    base=dict(model='M4',epoch=160,sha256=receipt['identity']['sha256'])
    for item in receipt['files']:
        if sha(OUT/item['file'])!=item['sha256']:
            raise ValueError(item)
    with contextlib.ExitStack() as stack:
        data={d['t']:stack.enter_context(np.load(OUT/d['file'])) for d in receipt['files']}
        for b in range(12):
            for f in (1,2):
                prefix=f'b{b}f{f}_'
                groups=[[data[t][prefix+k] for k in ('tokens','energy','values','counts')] for t in TIMES]
                for t,cs in [*zip(TIMES,([g] for g in groups)),('pooled',groups)]:
                    rows.append(dict(**base,kind='hidden',block=b,flow=f,t=t,**hidden_summary(cs)))
    for b,f,t,im,tok,k,e in receipt['roundtrip']:
        rows.append(dict(**base,kind='roundtrip',block=b,flow=f,t=t,image=im,token=tok,steps=k,relative_error=e))
    for k in (4,16,64):
        selected=[r for r in receipt['roundtrip'] if r[-2]==k]
        for b,f in [(i,j) for i in range(12) for j in (1,2)]+[('all','all')]:
            vals=[r[-1] for r in selected if b=='all' or (r[0],r[1])==(b,f)]
            rows.append(dict(**base,kind='roundtrip_summary',block=b,flow=f,t='pooled',
                             steps=k,tokens=len(vals),relative_error_median=float(np.median(vals))))
    return rows


def collect():
    budget=read(OUT/'budget.json')
    ledger={name:read(OUT/(name+'.job.json')) for name in budget['estimates']}
    ids=[budget['probe_job']['job'],*(v['job'] for v in ledger.values())]
    jobs=job_records(ids)
    if set(ids)!=set(jobs) or any(r['state']!='COMPLETED' or r['exit']!='0:0' or r['account']!=ACCOUNT
                           or 'gres/gpu=1' not in r['allocation'] for r in jobs.values()):
        raise ValueError(f'Slurm allocations: {jobs}')
    failed=[read(path) for path in OUT.glob('failed-*.ledger')]
    failed_jobs=job_records([v['job'] for v in failed]) if failed else {}
    retry_projection=budget['total_gpu_hours']+sum(int(j['seconds']) for j in failed_jobs.values())/3600
    if retry_projection>8:
        raise ValueError('Budget including retry exceeds cap')
    pilot=read(OUT/'probe.json')
    parent=read(DOC/'results.json')
    frows,trows=[],[]
    for model in MODELS:
        cell={n:read(OUT/f'fid-{model}-{n}.json') for n in (5,10,20,50)}
        for n,r in cell.items():
            key=f'fid-{model}-'+('50' if model in ('M4','K1') and n==50 else 'remaining')
            assert r['job']==ledger[key]['job'] and r['identity']==pilot['identities'][model]
            frows.append(dict(model=model,epoch=160,checkpoint_sha256=r['identity']['sha256'],outer_steps=n,
                fid10k=r['fid10k'],D=r['fid10k']-cell[50]['fid10k'],gpu=r['gpu'],job=r['job']))
        r=read(OUT/f'trajectory-{model}.json')
        assert r['job']==ledger['trajectory-'+model]['job'] and r['identity']==pilot['identities'][model]
        assert sha(OUT/r['file'])==r['sha256'] and r['latents_sha256']==pilot['trajectory_latents_sha256']
        with np.load(OUT/r['file']) as arrays:
            metrics={'straightness':arrays['distance']/arrays['chord'].sum(axis=1),
                     'turning_radians':arrays['angle'].mean(axis=1),'jacobian_frobenius_rms':arrays['jac2'].mean(axis=1)**.5}
            for i in [*range(512),'pooled']:
                trows.append(dict(model=model,epoch=160,sample=i,checkpoint_sha256=r['identity']['sha256'],
                          job=r['job'],gpu=r['gpu'],**{k:float(v.mean() if i=='pooled' else v[i]) for k,v in metrics.items()}))
    hrows=hidden_rows()
    TARGET.mkdir(exist_ok=False)
    tables={'m4-flow.csv':hrows,'generative-fid.csv':frows,'generative-trajectory.csv':trows}
    for name,rows in tables.items():
        table(name,rows)
        parent['table_sha256'][name]=sha(TARGET/name)
    for name in SOURCES:
        path='studies/ode_insight_20261202/'+name
        parent['source_sha256'][path]=sha(ROOT/path)
    evidence=['docs/report4/ode-insight/protocol.md','docs/report4/celeba128-midpoint/paired-results.json',
              'docs/celeba128-gate-20261202/results-g2.json']
    raw=[p for p in OUT.iterdir() if p.suffix in ('.json','.npz') and not p.name.endswith('.job.json')]
    parent['part2']=dict(parent_sha256=sha(DOC/'results.json'),base_commit=(OUT/'base-commit.txt').read_text().strip(),
        raw_directory=str(OUT),raw_sha256={p.name:sha(p) for p in sorted(raw)},evidence_sha256={p:sha(ROOT/p) for p in evidence},
        probe=pilot,budget=budget,jobs=jobs,ledger=ledger,failed_attempts=failed_jobs,
        projection_including_retries_gpu_hours=retry_projection,
        config=dict(ema=.9999,epoch=160,outer_steps=[5,10,20,50],images=10000,seed=0,trajectory_samples=512,
                    trajectory_steps=50,trajectory_batch=8,hutchinson_probes_per_sample_step=1,hutchinson_seed=20261202,
                    roundtrip_tokens=256,roundtrip_steps=[4,16,64],roundtrip_seed=20261202),
        counts={k:len(v) for k,v in tables.items()},missing_m4_milestones=read(OUT/'operators.json')['missing'],
        roundtrip_tokens=read(OUT/'hidden.json')['tokens'],m4_milestones=read(OUT/'operators.json')['identities'],
        fid_receipts={m:{str(n):read(OUT/f'fid-{m}-{n}.json') for n in (5,10,20,50)} for m in MODELS})
    with (TARGET/'results.json').open('x') as f:
        json.dump(parent,f,allow_nan=False,indent=2)
        f.write('\n')
    print('Collected',parent['part2']['counts'])


if __name__=='__main__':
    collect()
