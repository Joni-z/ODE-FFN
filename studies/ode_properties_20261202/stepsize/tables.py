"""Produce the full-precision E7 table and its registered summary inputs."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def equivalent(u):
    target = u['F']
    points = [(m,u[f'D{m}']) for m in (1,2,4)]
    for m,v in points:
        if target==v:
            return dict(multiplier=m, status='exact')
    crossings = []
    for (m1,v1),(m2,v2) in zip(points,points[1:]):
        if min(v1,v2)<target<max(v1,v2):
            f = math.log(target/v1)/math.log(v2/v1)
            crossings.append(math.exp(math.log(m1)+f*math.log(m2/m1)))
    if len(crossings)==1:
        return dict(multiplier=crossings[0],status='interpolated')
    if crossings:
        return dict(multiplier=None,status='multiple crossings',solutions=crossings)
    return dict(multiplier=None,status='below observed u range' if target<min(u[f'D{m}'] for m in (1,2,4))
                else 'above observed u range')


def collect(raw):
    budget = read(raw/'budget.json')
    inv = budget['inventory']
    cells = {}
    provenance = []
    for p in sorted((raw/'cells').glob('*.json')):
        cell = read(p)
        key = cell['kind'],cell['model'],cell['epoch']
        if key in cells:
            raise ValueError(f'Duplicate cell {key}')
        cells[key] = cell
        provenance.append(dict(kind=key[0],model=key[1],epoch=key[2],file='cells/'+p.name,
                          raw_sha256=sha(p),checkpoint=cell['checkpoint'],checkpoint_sha256=cell['checkpoint_sha256'],
                          job=cell['job'],gpu=cell['gpu']))
    expected = {(k,'R1',e) for k in ('a','g') for e in inv['a']}
    expected |= {('c',m,e) for m in ('F','D1','D2','D4') for e in (20,60,100,160)}
    expected |= ({('b',m,e) for m,e in inv['b']} if budget['includes_all_b'] else
                 {tuple(t) for t in budget['probe_cells'] if t[0]=='b'})
    if set(cells)!=expected:
        raise ValueError(f'Coverage: missing {expected-set(cells)}, extra {set(cells)-expected}')
    rows, a_summary, bc_summary = [],[],[]
    geom = defaultdict(list)
    for (kind,label,epoch),cell in cells.items():
        if kind=='g':
            for r in cell['rows']:
                kw,kp = r['w_grad_l1']/r['g_l1'], r['p_grad_l1']/r['g_l1']
                k = kw+kp
                geom[epoch,r['block'],r['side']].append(k)
                rows.append(dict(experiment='Gaussian',model=label,epoch=epoch,**r,w_part=kw,p_part=kp,kappa=k))
    trained = []
    for (kind,label,epoch),cell in cells.items():
        if kind=='a':
            for r in cell['rows']:
                kw,kp = r['w_grad_l1']/r['g_l1'],r['p_grad_l1']/r['g_l1']
                k = kw+kp
                k0 = median(geom[epoch,r['block'],r['side']])
                item = dict(experiment='E7a',model=label,epoch=epoch,**r,w_part=kw,p_part=kp,
                            kappa=k,kappa0=k0,kappa_ratio=k/k0)
                rows.append(item)
                trained.append(item)
        if kind in ('b','c'):
            parts = defaultdict(list)
            for r in cell['rows']:
                parts[r['step'],r['block']].append(r)
                rows.append(dict(experiment='E7'+kind,model=label,epoch=epoch,**r,u=math.sqrt(r['delta_sq']/r['base_sq'])))
            pool = defaultdict(list)
            for (step,b),group in sorted(parts.items()):
                base = sum(r['base_sq'] for r in group)
                diff = sum(r['delta_sq'] for r in group)
                u = math.sqrt(diff/base)
                rows.append(dict(experiment='E7'+kind,model=label,epoch=epoch,step=step,block=b,time='pooled',
                                 tokens=sum(r['tokens'] for r in group),base_sq=base,delta_sq=diff,u=u))
                pool[step].append(u)
            bc_summary.append(dict(experiment='E7'+kind,model=label,epoch=epoch,
                                    **{f'u{n}':median(v) for n,v in pool.items()}))
    for epoch in [*inv['a'],'pooled']:
        group = [r for r in trained if epoch=='pooled' or r['epoch']==epoch]
        a_summary.append(dict(epoch=epoch,n=len(group),**{k:median(r[k] for r in group) for k in
                                 ('w_part','p_part','kappa','kappa0','kappa_ratio')},
                              **{k:sum(r[k] for r in group) for k in ('g_zero','g_entries','w_grad_zero','p_grad_zero')}))
    u8 = {(r['experiment'],r['model'],r['epoch']):r['u8'] for r in bc_summary}
    b_ratios = []
    for e in (20,60,100,160):
        for denom in ('N1','N1i'):
            if ('E7b','R1',e) in u8 and ('E7b',denom,e) in u8:
                b_ratios.append(dict(epoch=e,denominator=denom,ratio=u8['E7b','R1',e]/u8['E7b',denom,e]))
    comparisons = []
    for epoch in (20,60,100,160):
        group = {m:cells['c',m,epoch] for m in ('F','D1','D2','D4')}
        if not group['D1']['initial_ffn_hashes']==group['D2']['initial_ffn_hashes']==group['D4']['initial_ffn_hashes']:
            raise ValueError('Collapsed arms differ at initialization')
        u = {m:u8['E7c',m,epoch] for m in group}
        held = {}
        for m,c in group.items():
            before,after = mean(c['held_before']),mean(c['held_after'])
            held[m] = dict(before=before,after=after,decrease=before-after,
                           batch_before=c['held_before'],batch_after=c['held_after'])
        gap = group['D1']['initial_max_per_image_ffn_and_velocity']
        comparisons.append(dict(epoch=epoch,u8=u,u8_ratio=u['F']/u['D1'],equivalent=equivalent(u),
                                held=held,loss_decrease_ratio=held['F']['decrease']/held['D1']['decrease'],
                                initial_max_ffn=max(gap[:-1]),initial_max_velocity=gap[-1],initial_by_output=gap))
    interp = [r['equivalent']['multiplier'] for r in comparisons if r['equivalent']['multiplier'] is not None]
    manifest = read(raw/'stream.json')
    extra = read(raw/'stream-extended.json')
    result = dict(schema=1,raw_root=str(raw),inventory=inv,coverage=len(cells),provenance=provenance,
        source=dict(base_commit='16f6a22b73a3e855932a06c6e38b90d719b13314',
                    protocol_commit='4b647f7ed4bdaa691014d10071038a6e85f31020',
                    file_manifest='source.sha256', manifest_sha256=sha(raw/'source.sha256')),
        stream=dict(prefix_sha256=sha(raw/'stream.json'),extension_sha256=sha(raw/'stream-extended.json'),
                    part_b_sha256=manifest['part_b_file_sha256'],held_images_sha256=manifest['held_images'],
                    held_noise_sha256=manifest['held_noise'],held_indices=manifest['held_indices'],
                    batches=[{k:v for k,v in r.items() if k!='flips'} for r in manifest['batches']+extra['batches']]),
        one_step=read(raw/'one-step.json'),sign_check=read(raw/'sign.json'),budget=budget,
        accounting=read(raw/'accounting.json'),a=a_summary,block_medians=bc_summary,
        b_ratios=b_ratios,c=comparisons,equivalent_count=len(interp),
        equivalent_median=median(interp) if len(interp)==4 else None,
        within_range_median=median(interp) if interp else None)
    return rows,result


def main(raw,dest):
    rows,summary = collect(raw)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (dest/'stepsize.csv').open('x') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with (dest/'stepsize.json').open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write('\n')
    print(f'{len(rows)} CSV rows, {summary["coverage"]} raw cells')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('raw',type=Path)
    p.add_argument('dest',type=Path)
    a=p.parse_args()
    main(a.raw,a.dest)
