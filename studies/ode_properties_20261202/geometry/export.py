"""Build the geometry table and manifest on Torch from completed raw receipts."""
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess

from dispatch import ACCOUNT, OUT, REPLAYS, read

LABELS = ('K1','M4','W1','W2')
METHODS = ('euler','midpoint','rk4')
STEPS = (1,2,4,8,16,32)
DOC = OUT/'src/docs/report4/ode-insight'
FIELDS = ('experiment','scope','model','epoch','intervention','block','flow','time','method','steps',
          'n','norm','h_norm','negative_step_tokens','negative_map_tokens','negative_step_flows','negative_map_flows',
          'min_fold_h_norm','median_logabs','median_flows_abs_le_1','base_sq','difference_sq','relative_l2',
          'fitted_order','log_error_norm_slope','fid10k','original_fid10k','fid_delta')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slope(xs, ys):
    xmean, ymean = statistics.mean(xs), statistics.mean(ys)
    return math.fsum((x-xmean)*(y-ymean) for x,y in zip(xs,ys)) / math.fsum((x-xmean)**2 for x in xs)


def summarize_tokens(rows, raw, base, all_norms):
    groups = defaultdict(list)
    for token in raw['tokens']:
        groups[token['block'], token['flow']].append(token)
    medians, step_counts, map_counts, fold_norms = [], [], [], []
    if len(groups) != 24:
        raise ValueError('Missing flow groups')
    for (b,f), tokens in sorted(groups.items()):
        step_count = sum(min(r['step_signs']) < 0 for r in tokens)
        full_count = sum(r['sign'] < 0 for r in tokens)
        med = statistics.median(r['logabs'] for r in tokens)
        detail = {}
        if base['experiment'] == 'E3':
            norm = all_norms[b,f]
            h_norm = norm * (.25 if base['model']=='M4' else 1.)
            detail = dict(norm=norm, h_norm=h_norm)
            if step_count:
                fold_norms.append(h_norm)
        rows.append(dict(**base, scope='flow', block=b, flow=f, n=len(tokens), negative_step_tokens=step_count,
                         negative_map_tokens=full_count, median_logabs=med, **detail))
        medians.append(med)
        step_counts.append(step_count)
        map_counts.append(full_count)
    rows.append(dict(**base, scope='model', n=len(raw['tokens']), negative_step_tokens=sum(step_counts),
                     negative_map_tokens=sum(map_counts), negative_step_flows=sum(x>0 for x in step_counts),
                     negative_map_flows=sum(x>0 for x in map_counts), median_logabs=statistics.median(medians),
                     median_flows_abs_le_1=sum(abs(x)<=1 for x in medians),
                     min_fold_h_norm=min(fold_norms) if fold_norms else None))
    return fold_norms


def main():
    rows, hashes, checks, lemma = [], {}, {}, {}
    used_jobs = set()
    parent = read(DOC/'results.json')
    refs = {(v['model'], v['epoch']):v for v in parent['checkpoints']+parent['part2']['m4_milestones']}
    projected = read(OUT/'budget.json')
    def receipt(name, label, epoch):
        path = OUT/f'{name}.json'
        obj = read(path)
        if obj['identity']['sha256'] != refs[label,epoch]['sha256'] or obj['bank_sha256'] != parent['input_bank']['sha256'] or obj['gpu'] != projected['gpu']:
            raise ValueError(f'Identity mismatch: {name}')
        hashes[path.name] = sha(path)
        used_jobs.add(obj['job'])
        return obj
    for label in LABELS:
        fold_norms = []
        for epoch in range(0,161,20):
            obj = receipt(f'e3-{label}-{epoch}', label, epoch)
            base = dict(experiment='E3', model=label, epoch=epoch)
            spectral = {(r['block'],r['flow']):r['spectral_norm'] for r in obj['norms']}
            fold_norms.extend(summarize_tokens(rows,obj,base,spectral))
            if (label,epoch) in REPLAYS:
                checks[f'{label}-{epoch}'] = obj['reproduction']
            if obj['w2_check']:
                lemma = obj['w2_check']
        rows.append(dict(experiment='E3', scope='all_epochs', model=label,
                         min_fold_h_norm=min(fold_norms) if fold_norms else None))
    for label in ('K1','M4'):
        for arm in ('remove','only'):
            geom = receipt(f'e4-{label}-{arm}',label,160)
            base = dict(experiment='E4',model=label,epoch=160,intervention=arm)
            summarize_tokens(rows,geom,base,{})
            sums = geom['velocity']
            pooled = {k:math.fsum(r[k] for r in sums) for k in ('difference_sq','base_sq')}
            for r in [*sums, dict(t='pooled', **pooled)]:
                rows.append(dict(**base, scope='velocity', time=r['t'], n=10240 if r['t']=='pooled' else 2048,
                                 difference_sq=r['difference_sq'],base_sq=r['base_sq'],
                                 relative_l2=math.sqrt(r['difference_sq']/r['base_sq'])))
            fid = receipt(f'fid-{label}-{arm}',label,160)
            original = parent['part2']['fid_receipts'][label]['50']
            if fid['original'] != original or fid['cuda_rng_start_sha256'] != original['cuda_rng_start_sha256']:
                raise ValueError('FID reference or noise stream mismatch')
            rows.append(dict(**base, scope='fid', n=10000, fid10k=fid['fid10k'],original_fid10k=original['fid10k'],
                             fid_delta=fid['fid10k']-original['fid10k']))
    orders, relationships = defaultdict(list), defaultdict(list)
    for label,epoch in REPLAYS:
        raw = receipt(f'e5-{label}-{epoch}',label,epoch)
        norms = {(r['block'],r['flow']):r['spectral_norm'] for r in raw['norms']}
        chunks = defaultdict(list)
        for r in raw['rows']:
            chunks[r['block'],r['flow'],r['method'],r['steps']].append(r)
        for (b,f), norm in sorted(norms.items()):
            for method in METHODS:
                errors = {}
                base = dict(experiment='E5', model=label, epoch=epoch,block=b,flow=f,method=method,norm=norm)
                for n in STEPS:
                    group = chunks[b,f,method,n]
                    err,den = (math.fsum(r[k] for r in group) for k in ('difference_sq','base_sq'))
                    rel = math.sqrt(err/den)
                    rows.append(dict(**base,scope='error',steps=n, n=sum(r['tokens'] for r in group),
                                     difference_sq=err,base_sq=den,relative_l2=rel))
                    errors[n] = rel
                    if method=='midpoint' and n==4:
                        for s in (label,'both'):
                            relationships[s].append((norm,rel))
                selected = [(math.log(1/n), math.log(e)) for n,e in errors.items() if e>1e-10]
                order = slope(*zip(*selected)) if len(selected) >= 2 else None
                rows.append(dict(**base,scope='order',n=len(selected),fitted_order=order))
                if order is not None:
                    for l,e in ((label,epoch),(label,'pooled'),('both','pooled')):
                        orders[l,e,method].append(order)
    for (label,epoch,method), values in sorted(orders.items(),key=str):
        rows.append(dict(experiment='E5', scope='median_order',model=label,epoch=epoch,method=method,n=len(values),
                         fitted_order=statistics.median(values)))
    for label, pairs in sorted(relationships.items()):
        rows.append(dict(experiment='E5',scope='norm_slope',model=label,epoch='pooled',method='midpoint',steps=4,
                         n=len(pairs),log_error_norm_slope=slope(*zip(*[(math.log(x),math.log(y)) for x,y in pairs]))))
    target = OUT/'curated'
    target.mkdir(exist_ok=True)
    used_jobs.add(projected['probe_job'])
    ids = sorted(used_jobs)
    command = ['sacct','-XnP','-j',','.join(ids),'-o','JobIDRaw,Account,State,ExitCode,ElapsedRaw,AllocTRES']
    accounting = subprocess.check_output(command, text=True).splitlines()
    jobs = {}
    for line in accounting:
        job,account,state,code,seconds,alloc = line.split('|')
        if account != ACCOUNT or state!='COMPLETED' or code!='0:0' or 'gres/gpu=1' not in alloc:
            raise ValueError(f'Unexpected allocation: {line}')
        jobs[job] = dict(account=account,state=state,exit=code,elapsed_seconds=int(seconds),allocated=alloc)
    if set(jobs)!=set(ids):
        raise ValueError('Missing GPU accounting')
    path = target/'geometry.csv'
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f,FIELDS,lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for name in ('probe.json','budget.json',*(p.name for p in OUT.glob('*.job.json'))):
        hashes[name] = sha(OUT/name)
    code = Path(__file__).resolve().parent
    manifest = dict(raw_path=str(OUT), raw_sha256=hashes, csv_sha256=sha(path), rows=len(rows),
                    parent_sha256=sha(DOC/'results.json'), controls=checks, w2_lemma=lemma,
                    source_base_commit='e1272811d4d763f2a8c2c9a9e248a87e2f1b8aff',
                    fold_clarification_commit='97c0819',
                    checkpoints=[{k:refs[l,e][k] for k in ('model','epoch','path','sha256')}
                                 for l in LABELS for e in range(0,161,20)],
                    sampling=dict(bank_images=2048,times=[.1,.3,.5,.7,.9],tokens_per_flow=256,
                                  bank_forward='fp32_no_tf32',jacobians='float64',fid_images=10000,
                                  fid_noise_seed=0,fid_batch=256,outer_sampler='single-branch Heun50'),
                    integration=dict(first_images=256,precision='float64',methods=METHODS,steps=STEPS,
                                     reference='RK4-128',order_fit_error_floor=1e-10),
                    bank_sha256=parent['input_bank']['sha256'], token_seed=20261202, gpu=projected['gpu'],
                    budget=projected, jobs=jobs, gpu_hours=sum(j['elapsed_seconds'] for j in jobs.values())/3600,
                    source_sha256={p.name:sha(p) for p in sorted(code.iterdir()) if p.suffix in ('.py','.sh') and not p.name.startswith('.')})
    (target/'geometry.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(f'Exported {len(rows)} rows and {len(jobs)} GPU receipts; {manifest["gpu_hours"]:.3f} GPU-hours')


if __name__=='__main__':
    main()
