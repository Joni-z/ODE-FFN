"""Independently verify every published E7 ratio and median from primitive rows."""
import csv
import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def near(left,right):
    np.testing.assert_allclose(float(left),float(right),atol=0,rtol=2e-13)


def key(r):
    return tuple(str(r.get(k,'')) for k in ('experiment','model','epoch','block','batch','draw','side','step','time'))


def verify(raw,dest):
    info=read(dest/'stepsize.json')
    assert info['source']['manifest_sha256']==digest(raw/info['source']['file_manifest'])
    with (dest/'stepsize.csv').open() as f:
        published=list(csv.DictReader(f))
    table={key(r):r for r in published}
    assert len(table)==len(published)
    used=set()
    def check_row(identity,values):
        k=key(identity)
        assert k not in used
        used.add(k)
        for field,value in values.items():
            near(table[k][field],value)
    source=[(p,read(p)) for p in sorted((raw/'cells').glob('*.json'))]
    prov={r['file']:r for r in info['provenance']}
    assert len(source)==info['coverage']==len(prov)
    assert len({c['gpu'] for _,c in source})==1
    stream=read(raw/'stream.json')
    ext=read(raw/'stream-extended.json')
    assert ext['prefix_sha256']==info['stream']['prefix_sha256']==digest(raw/'stream.json')
    assert info['stream']['extension_sha256']==digest(raw/'stream-extended.json')
    assert info['stream']['part_b_sha256']==stream['part_b_file_sha256']
    all_batches=stream['batches']+ext['batches']
    assert len(all_batches)==54 and len(stream['held_indices'])==256
    all_ids=list(stream['held_indices'])
    for i,(r,pub) in enumerate(zip(all_batches,info['stream']['batches'],strict=True)):
        assert r['batch']==i+1 and len(r['indices'])==len(r['flips'])==256
        assert pub=={k:v for k,v in r.items() if k!='flips'}
        all_ids.extend(r['indices'])
    assert len(set(all_ids))==len(all_ids)
    geom=defaultdict(list)
    arows=defaultdict(list)
    summaries={}
    held={}
    gaps={}
    init_hash={}
    ck_hash={}
    for p,c in source:
        kind,m,e=c['kind'],c['model'],c['epoch']
        ref=prov['cells/'+p.name]
        assert ref['raw_sha256']==digest(p) and c['checkpoint_sha256']==ref['checkpoint_sha256']
        assert ck_hash.setdefault(c['checkpoint'],c['checkpoint_sha256'])==c['checkpoint_sha256']
        if kind in ('a','b','c'):
            assert c['stream_sha256']==ext['prefix_sha256']
        if kind=='c':
            assert c['extended_sha256']==digest(raw/'stream-extended.json')
            assert c['final_adamw_age']==50 and len(c['losses'])==50
        if kind in ('a','b'):
            assert len(c['losses'])==8
            scales={'N1i-2x':[1,1,2],'N1i-4x':[1,1,4]}.get(m,[1,1])
            assert [g['scale'] for g in c['groups']]==scales
            assert all(g['step']==635*e and g['lr']==5e-5*g['scale'] for g in c['groups'])
        if kind in ('a','g'):
            n=8 if kind=='a' else 20
            which='batch' if kind=='a' else 'draw'
            assert {(r['block'],r['side'],r[which]) for r in c['rows']}==set(itertools.product(range(12),['input','output'],range(1,n+1)))
            assert len(c['rows'])==12*2*n
            for r in c['rows']:
                parts=np.array([r['w_grad_l1'],r['p_grad_l1']])/r['g_l1']
                k=float(np.sum(parts))
                assert 0<=r['g_zero']<=r['g_entries']
                ident=dict(experiment='Gaussian' if kind=='g' else 'E7a',model=m,epoch=e,**r)
                val=dict(w_part=parts[0],p_part=parts[1],kappa=k,**{f:r[f] for f in r if f not in ('batch','draw','side','block')})
                item=e,r['block'],r['side']
                if kind=='g':
                    geom[item].append(k)
                    check_row(ident,val)
                else:
                    arows[e].append((ident,val,item))
        else:
            steps=(1,8,50) if kind=='c' else (1,8)
            times=(.1,.3,.5,.7,.9)
            assert len(c['rows'])==len(steps)*12*5
            indexed={(r['step'],r['block'],r['time']):r for r in c['rows']}
            assert set(indexed)==set(itertools.product(steps,range(12),times))
            common=dict(experiment='E7'+kind,model=m,epoch=e)
            for n in steps:
                block_u=[]
                for b in range(12):
                    group=[indexed[n,b,t] for t in times]
                    for r in group:
                        assert r['tokens']==256*(64 if b<4 else 96)
                        ident=dict(**common,step=n,block=b,time=r['time'])
                        vals={k:r[k] for k in ('base_sq','delta_sq','tokens')}
                        check_row(ident,dict(**vals,u=np.sqrt(r['delta_sq']/r['base_sq'])))
                    sums={k:math.fsum(r[k] for r in group) for k in ('base_sq','delta_sq','tokens')}
                    u=np.sqrt(sums['delta_sq']/sums['base_sq'])
                    check_row(dict(**common,step=n,block=b,time='pooled'),dict(**sums,u=u))
                    block_u.append(u)
                summaries['E7'+kind,m,e,n]=np.median(block_u)
            if kind=='c':
                assert len(c['held_before'])==len(c['held_after'])==4
                assert c['group_lrs']==([5e-5]*2+([int(m[1])*5e-5] if m in ('D2','D4') else []))
                held[m,e]=(c['held_before'],c['held_after'])
                init_hash[m,e]=c['initial_ffn_hashes']
                if m=='D1':
                    gaps[e]=c['initial_max_per_image_ffn_and_velocity']
    all_a=defaultdict(list)
    for ep,rr in arows.items():
        for ident,vals,item in rr:
            assert len(geom[item])==20
            base=np.median(geom[item])
            vals.update(kappa0=base,kappa_ratio=vals['kappa']/base)
            check_row(ident,vals)
            for dest_ep in (ep,'pooled'):
                all_a[dest_ep].append(vals)
    assert used==set(table)
    for r in info['a']:
        subset=all_a[r['epoch']]
        assert r['n']==len(subset)
        for f in ['w_part','p_part','kappa','kappa0','kappa_ratio']:
            near(r[f],np.median([s[f] for s in subset]))
        for f in ['g_zero','g_entries','w_grad_zero','p_grad_zero']:
            assert r[f]==sum(s[f] for s in subset)
    assert len(info['a'])==9 and len(geom)==8*24
    seen=set()
    for r in info['block_medians']:
        for n in ([1,8,50] if r['experiment']=='E7c' else [1,8]):
            k=r['experiment'],r['model'],r['epoch'],n
            near(r['u'+str(n)],summaries[k])
            seen.add(k)
    assert seen==set(summaries)
    for r in info['b_ratios']:
        e=r['epoch']
        near(r['ratio'],summaries['E7b','R1',e,8]/summaries['E7b',r['denominator'],e,8])
    mult=[]
    for r in info['c']:
        e=r['epoch']
        assert init_hash['D1',e]==init_hash['D2',e]==init_hash['D4',e]
        for m,v in r['u8'].items():
            near(v,summaries['E7c',m,e,8])
            before,after=held[m,e]
            h=r['held'][m]
            assert h['batch_before']==before and h['batch_after']==after
            near(h['before'],np.mean(before))
            near(h['after'],np.mean(after))
            near(h['decrease'],np.mean(before)-np.mean(after))
        near(r['u8_ratio'],r['u8']['F']/r['u8']['D1'])
        near(r['loss_decrease_ratio'],r['held']['F']['decrease']/r['held']['D1']['decrease'])
        assert gaps[e]==r['initial_by_output'] and len(gaps[e])==13
        near(r['initial_max_ffn'],max(gaps[e][:-1]))
        near(r['initial_max_velocity'],gaps[e][-1])
        f=np.log(summaries['E7c','F',e,8])
        uv=[np.log(summaries['E7c',m,e,8]) for m in ['D1','D2','D4']]
        found=[]
        for j,(a,b) in enumerate(zip(uv,uv[1:])):
            if min(a,b)<=f<=max(a,b):
                lo,hi=sorted([(a,j),(b,j+1)])
                found.append(2**float(np.interp(f,[lo[0],hi[0]],[lo[1],hi[1]])))
        found=sorted(set(found))
        eq=r['equivalent']
        if len(found)==1:
            near(eq['multiplier'],found[0])
            mult+=found
        else:
            assert eq['multiplier'] is None
    assert info['equivalent_count']==len(mult)
    if mult:
        near(info['within_range_median'],np.median(mult))
    if len(mult)==4:
        near(info['equivalent_median'],np.median(mult))
    else:
        assert info['equivalent_median'] is None
    real=read(raw/'one-step.json')
    assert real==info['one_step'] and real['compared']==real['exact']>0
    assert real['candidate_loss']==real['training_code_loss'] and real['rng_after']==all_batches[0]['rng_after']
    for r in info['sign_check']:
        near(r['predicted'],(r['w_grad_l1']+r['p_grad_l1'])/r['g_l1'])
        assert abs(r['factored_slope']/r['direct_slope']-r['predicted'])<1e-8
    budget=read(raw/'budget.json')
    assert info['budget']==budget and max(budget['wall_cap_hours'],budget['projection_hours'])<=4
    acc=read(raw/'accounting.json')
    assert info['accounting']==acc and all(x['Account']=='torch_pr_637_tandon_advanced' and x['State']=='COMPLETED' and x['ExitCode']=='0:0' for x in acc)
    assert sum(int(x['ElapsedRaw']) for x in acc)<=14400
    assert {r['job'] for r in prov.values()}=={x['JobIDRaw'] for x in acc}
    print(f'PASS {len(source)} raw cells, {len(table)} rows, {len(all_a["pooled"])} trained gradients, {len(geom)*20} Gaussian draws, {len(summaries)} block medians, {len(info["b_ratios"])} E7b ratios, {len(info["c"])} paired epochs, {len(all_ids)} distinct images.')


if __name__=='__main__':
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
