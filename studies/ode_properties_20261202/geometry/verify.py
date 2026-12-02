"""Verify exported E3--E5 statistics against raw positions and per-time energies."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FLOW_KEYS = {(b,f) for b in range(12) for f in (1,2)}
TIMES = (.1,.3,.5,.7,.9)
STEPS = (1,2,4,8,16,32)
METHODS = ('euler','midpoint','rk4')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a,b, context):
    require(math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-13), f'{context}: {a} vs {b}')


def fit(x,y):
    return float(np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]), y, rcond=None)[0][0])


def verify(folder, raw):
    manifest = read(folder/'geometry.json')
    require(sha(folder/'geometry.csv')==manifest['csv_sha256'], 'CSV SHA256')
    for name,digest in manifest['raw_sha256'].items():
        require(sha(raw/name)==digest, name)
    with (folder/'geometry.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows)==manifest['rows'], 'CSV row count')
    parent = read(raw/'src/docs/report4/ode-insight/results.json')
    require(sha(raw/'src/docs/report4/ode-insight/results.json')==manifest['parent_sha256'], 'Parent digest')
    for name,digest in manifest['source_sha256'].items():
        require(sha(Path(__file__).parent/name)==digest, f'Source hash: {name}')
    require(manifest['budget']['projected_hours']<=8 and manifest['gpu_hours']<=8, 'GPU budget')
    require(manifest['w2_lemma']['tokens']==256 and manifest['w2_lemma']['max_abs_log_error']<1e-8, 'W2 full determinant')
    index = {}
    keys = ('experiment','scope','model','epoch','intervention','block','flow','time','method','steps')
    for i,r in enumerate(rows):
        key=tuple(r[k] for k in keys)
        require(key not in index,f'Duplicate CSV key {key}')
        index[key]=i
    used = set()
    def get(experiment,scope,model,epoch='',arm='',b='',f='',t='',method='',steps=''):
        key=tuple(map(str,(experiment,scope,model,epoch,arm,b,f,t,method,steps)))
        used.add(index[key])
        return rows[index[key]]

    # Rebuild the canonical positions directly from the registered generator.
    rng = np.random.default_rng(20261202)
    positions = {}
    for b in range(12):
        width = 64 if b<4 else 96
        for f in (1,2):
            want = set()
            extra = rng.integers(5)
            for i,t in enumerate(TIMES):
                ids=rng.choice(2048*width,51+int(i==extra),replace=False)
                want.update((t,*divmod(int(n),width)) for n in ids)
            positions[b,f]=want
    count_tokens = count_medians = count_orders = count_slopes = 0
    norm_lookup = {}
    for model in ('K1','M4','W1','W2'):
        all_fold_norms=[]
        cases = [('E3',e,'') for e in range(0,161,20)]
        if model in ('K1','M4'):
            cases += [('E4',160,a) for a in ('remove','only')]
        for exp,epoch,arm in cases:
            name=f'e3-{model}-{epoch}' if exp=='E3' else f'e4-{model}-{arm}'
            obj=read(raw/f'{name}.json')
            groups=defaultdict(list)
            for tok in obj['tokens']:
                groups[tok['block'],tok['flow']].append(tok)
            require(groups.keys()==FLOW_KEYS,name)
            medians,steps_total,full_total,minimum=[],[],[],[]
            num_steps=4 if model=='M4' else 1
            norms={(v['block'],v['flow']):v['spectral_norm'] for v in obj['norms']}
            control = {}
            if exp=='E3' and model in ('K1','M4') and epoch in (0,160):
                old=Path(parent['controls']['raw_directory'])/f'{model}-{epoch}.json'
                require(sha(old)==parent['controls']['raw_sha256'][old.name], 'Amendment 3 hash')
                control={(a['block'],a['flow'],a['t'],a['image'],a['token']):a for a in read(old)['volume_rows']}
            for (b,f),items in groups.items():
                row=get(exp,'flow',model,epoch,arm,b,f)
                require(len(items)==int(row['n'])==256 and {(v['t'],v['image'],v['token']) for v in items}==positions[b,f],name)
                step=full=0
                for v in items:
                    signs=v['step_signs']
                    require(len(signs)==num_steps and set(signs)<={-1,1} and np.prod(signs)==v['sign'],name)
                    step+=int(-1 in signs)
                    full+=int(v['sign']==-1)
                    if control:
                        prev=control[b,f,v['t'],v['image'],v['token']]
                        require(prev['sign']==v['sign'] and abs(prev['logabs']-v['logabs'])<=1e-8,'Reproduction')
                m=float(np.median([v['logabs'] for v in items]))
                close(row['median_logabs'],m,name)
                require((int(row['negative_step_tokens']),int(row['negative_map_tokens']))==(step,full),name)
                if exp=='E3':
                    norm_lookup[model,epoch,b,f]=norms[b,f]
                    hnorm=norms[b,f]/num_steps
                    close(row['h_norm'],hnorm,name)
                    close(row['norm'],norms[b,f],name)
                    require(not (num_steps==1 and hnorm<1 and step),f'P3 violation {name}')
                    if step:
                        minimum.append(hnorm)
                medians.append(m)
                steps_total.append(step)
                full_total.append(full)
                count_tokens+=len(items)
            row=get(exp,'model',model,epoch,arm)
            close(row['median_logabs'], np.median(medians),name)
            require(int(row['median_flows_abs_le_1'])==sum(abs(x)<=1 for x in medians),name)
            require(int(row['n'])==6144 and (int(row['negative_step_tokens']),int(row['negative_map_tokens']),
                int(row['negative_step_flows']),int(row['negative_map_flows']))==
                (sum(steps_total),sum(full_total),int(np.count_nonzero(steps_total)),int(np.count_nonzero(full_total))),name)
            count_medians+=25
            if minimum:
                close(row['min_fold_h_norm'],min(minimum),name)
                all_fold_norms.extend(minimum)
            else:
                require(row['min_fold_h_norm']=='',name)
            if exp=='E4':
                for t in [*TIMES,'pooled']:
                    rows_t=[v for v in obj['velocity'] if t=='pooled' or v['t']==t]
                    require(len(rows_t)==(5 if t=='pooled' else 1),name)
                    err=sum(v['difference_sq'] for v in rows_t)
                    base=sum(v['base_sq'] for v in rows_t)
                    row=get(exp,'velocity',model,epoch,arm,t=t)
                    for col,value in [('difference_sq',err),('base_sq',base),('relative_l2',np.sqrt(err/base))]:
                        close(row[col],value,name)
                fid=read(raw/f'fid-{model}-{arm}.json')
                orig=parent['part2']['fid_receipts'][model]['50']
                for key in ('gpu','precision','reference','cuda_rng_start_sha256','images','batch','seed','outer_steps','sampler','compiled'):
                    require(fid[key]==orig[key],f'FID pairing {name} {key}')
                require(fid['identity']==orig['identity'],f'FID identity {name}')
                row=get(exp,'fid',model,epoch,arm)
                close(row['fid10k'],fid['fid10k'],name)
                close(row['original_fid10k'],orig['fid10k'],name)
                close(row['fid_delta'],fid['fid10k']-orig['fid10k'],name)
        row=get('E3','all_epochs',model)
        if all_fold_norms:
            close(row['min_fold_h_norm'],min(all_fold_norms),model)
        else:
            require(row['min_fold_h_norm']=='',model)

    slope_pairs, orders=defaultdict(list),defaultdict(list)
    for model in ('K1','M4'):
        for epoch in (0,160):
            obj=read(raw/f'e5-{model}-{epoch}.json')
            by_key=defaultdict(dict)
            for v in obj['rows']:
                by_key[v['block'],v['flow'],v['method'],v['steps']][v['t']]=v
            require(len(obj['rows'])==24*3*6*5 and len(by_key)==24*3*6,'E5 coverage')
            for b,f in sorted(FLOW_KEYS):
                norm=norm_lookup[model,epoch,b,f]
                for method in METHODS:
                    x,y=[],[]
                    for n in STEPS:
                        chunk=by_key[b,f,method,n]
                        require(set(chunk)==set(TIMES),'E5 time grid')
                        err=sum(v['difference_sq'] for v in chunk.values())
                        den=sum(v['base_sq'] for v in chunk.values())
                        rel=np.sqrt(err/den)
                        row=get('E5','error',model,epoch,b=b,f=f,method=method,steps=n)
                        tokens=5*256*(64 if b<4 else 96)
                        require(int(row['n'])==tokens and all(v['images']==256 and v['tokens']==tokens//5 for v in chunk.values()),'E5 sample count')
                        for col,val in [('norm', norm),('difference_sq',err),('base_sq',den),('relative_l2',rel)]:
                            close(row[col],val,'E5 error')
                        if rel>1e-10:
                            x.append(-np.log(n))
                            y.append(np.log(rel))
                        if method=='midpoint' and n==4:
                            for l in (model,'both'):
                                slope_pairs[l].append((np.log(norm),np.log(rel)))
                    row=get('E5','order',model,epoch,b=b,f=f,method=method)
                    require(int(row['n'])==len(y),'Order threshold')
                    if len(x)<2:
                        require(row['fitted_order']=='','Undefined order')
                        continue
                    val=fit(x,y)
                    close(row['fitted_order'],val,'Fitted order')
                    count_orders+=1
                    for group_model, group_epoch in ((model,epoch),(model,'pooled'),('both','pooled')):
                        orders[group_model,group_epoch,method].append(val)
    for (model,epoch,method), values in orders.items():
        row=get('E5','median_order',model,epoch,method=method)
        require(int(row['n'])==len(values),'Median order count')
        close(row['fitted_order'],np.median(values),'Median order')
        count_medians+=1
    for model, points in slope_pairs.items():
        r=get('E5','norm_slope',model,'pooled',method='midpoint',steps=4)
        require(int(r['n'])==len(points), 'Slope count')
        close(r['log_error_norm_slope'], fit(*zip(*points)), 'Slope')
        count_slopes+=1
    require(len(used)==len(rows),'Unverified CSV rows')
    print(f'PASS {len(rows)} rows, {count_tokens} token determinants, {count_medians} medians, '
          f'{count_orders} flow orders, {count_slopes} norm slopes, 4 FID pairs')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--curated',required=True,type=Path)
    p.add_argument('--raw',required=True,type=Path)
    args=p.parse_args()
    verify(args.curated,args.raw)
