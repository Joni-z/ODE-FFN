"""Export portable measurement tables and replay them against content-hashed raw receipts."""
import argparse
import csv
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

from queue_jobs import OUT, ACCOUNT, read, record

ROOT=Path(__file__).resolve().parents[3]
EPOCH={'R1':160,'T':160,'T2':120,'K1':160,'M4':160,'native':160}
LINEAR=('R1','T','T2')
NONLINEAR=('K1','M4')
CUTS=(1e-5,1e-6,1e-7)
FIELDS=('experiment','model','epoch','metric','precision','form','cutoff','scope','block','flow',
        'time','image','first','stop','n','diff_sq','base_sq','value')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda:src.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def require(ok,message):
    if not ok:
        raise ValueError(message)


def raw_tables(raw,partial=False):
    rows=[]
    spectra={}
    required={}
    def take(filename):
        p=raw/filename
        required[filename]=sha(p)
        return read(p)
    def add(label,exp,metric,value,**keys):
        require(math.isfinite(value),f'Nonfinite {label} {metric}')
        rows.append(dict(experiment=exp,model=label,epoch=EPOCH[label],metric=metric,value=value,**keys))
    def velocity(label,data,exp):
        groups=defaultdict(list)
        for r in data['velocity']:
            groups[r['precision'],r['cutoff']].append(r)
        expected={('fp32',None),('bf16',None)} if exp=='E1' else {('fp32',c) for c in CUTS}
        require(groups.keys()==expected,'Precision and cutoff coverage')
        offset=0 if exp=='E1' else 1024
        n=2048-offset
        for (prec,cut),parts in groups.items():
            require([r['t'] for r in parts]==[.1,.3,.5,.7,.9],'velocity times')
            require(all(len(r['diff_sq'])==len(r['base_sq'])==n for r in parts),'velocity image counts')
            diff=math.fsum(d for r in parts for d in r['diff_sq'])
            base=math.fsum(d for r in parts for d in r['base_sq'])
            add(label,exp,'relative_velocity',math.sqrt(diff/base),scope='pooled',precision=prec,cutoff=cut,
                n=n*5,diff_sq=diff,base_sq=base)
            if exp=='E1':
                val,t,im,d,b=max((math.sqrt(d/b),r['t'],i,d,b) for r in parts
                                 for i,(d,b) in enumerate(zip(r['diff_sq'],r['base_sq'],strict=True)))
                add(label,exp,'max_relative_velocity',val,scope='image',time=t,image=im,
                    precision=prec,diff_sq=d,base_sq=b,n=1)
    for label in LINEAR:
        if partial and not (raw/f'e1-{label}.json').exists():
            continue
        data=take(f'e1-{label}.json')
        velocity(label,data,'E1')
        for form in ('original','collapsed'):
            parts=[r for r in data['cost'] if r['form']==form]
            require([r['block'] for r in parts]==list(range(12)),'cost coverage')
            for k in ('parameters','matmul_flops','pointwise_flops','flops_excluding_silu','silu_elements'):
                values={r[k] for r in parts}
                require(len(values)==1,'Nonuniform E1 FFN')
                add(label,'E1',k,values.pop(),form=form,scope='per_FFN',n=12)
    for label in NONLINEAR:
        if partial and not (raw/f'e2-{label}.json').exists():
            continue
        data=take(f'e2-{label}.json')
        map_name=f'fit-{label}.pt'
        require(Path(data['map_path']).name==map_name and sha(raw/map_name)==data['map_sha256'],
                f'{label} fitted-map bytes')
        required[map_name]=data['map_sha256']
        velocity(label,data,'E2')
        spectra[label]=[]
        require(len(data['spectra'])==24*3,'spectrum coverage')
        for v in data['spectra']:
            b,f,c=v['block'],v['flow'],v['cutoff']
            require(v['tokens']==5*1024*(64 if b<4 else 96),'fit tokens')
            if c==1e-6:
                spectra[label].append(dict(block=b,flow=f,singular_values=v['singular_values']))
            for name in ('rank','space_dimension','min_retained','max_singular','condition_retained'):
                add(label,'E2',name,v[name],scope='flow',cutoff=c,block=b,flow=f,n=v['tokens'])
        groups=defaultdict(list)
        for r in data['residual']:
            groups[r['method'],r['block'],r['flow']].append(r)
        all_flows=defaultdict(list)
        for (method,b,f),parts in groups.items():
            require(len(parts)==5 and {r['t'] for r in parts}=={.1,.3,.5,.7,.9},'residual times')
            n=sum(r['tokens'] for r in parts)
            require(n==5*1024*(64 if b<4 else 96),'test tokens')
            err,base=(math.fsum(r[k] for r in parts) for k in ('diff_sq','base_sq'))
            val=math.sqrt(err/base)
            add(label,'E2','test_residual',val,scope='flow',form=method,block=b,flow=f,n=n,diff_sq=err,base_sq=base)
            all_flows[method].append((val,n,err,base))
        expected={'I+P',*(f'fit-{c:g}' for c in CUTS)}
        if label=='M4':
            expected.add('midpoint_linearization')
        require(all_flows.keys()==expected,'residual method coverage')
        for method,vals in all_flows.items():
            require(len(vals)==24,'expected 24 native flows')
            err,base=(math.fsum(v[i] for v in vals) for i in (2,3))
            add(label,'E2','test_residual',math.sqrt(err/base),scope='pooled',form=method,
                n=sum(v[1] for v in vals),diff_sq=err,base_sq=base)
            add(label,'E2','median_test_residual',statistics.median(v[0] for v in vals),
                scope='over_flows',form=method,n=24)
    prior_doc=ROOT/'docs/report4/ode-insight/generative-fid.csv'
    with prior_doc.open() as f:
        archived={r['model']:float(r['fid10k']) for r in csv.DictReader(f) if int(r['outer_steps'])==50}
    observed={}
    canonical_stream=[]
    for label in EPOCH:
        for form in (('original',) if label=='native' else ('original','replacement')):
            name=f'fid-{label}-{form}.json'
            if partial and not (raw/name).exists():
                continue
            r=take(name)
            blocks=5 if form=='original' and label in ('native','M4') else 1
            stream=r['stream']
            require(len(stream)==math.ceil(10000*blocks/256),'FID RNG batches')
            require(stream[0]['start']==r['cuda_rng_start_sha256'] and r['seed']==0,'seed')
            require(all(s['end']==v['start'] for s,v in zip(stream,stream[1:])),'uninterrupted noise')
            common=min(len(stream),len(canonical_stream))
            require(stream[:common]==canonical_stream[:common],'cross-model noise digests')
            if len(stream)>len(canonical_stream):
                canonical_stream=stream
            require([(s['block'],s['first'],s['stop']) for s in r['scores']]==
                    [(i,10000*i,10000*(i+1)) for i in range(blocks)],'disjoint blocks')
            scores=[s['fid10k'] for s in r['scores']]
            observed[label,form]=scores[0]
            exp='E1' if label in LINEAR else 'E2'
            if label!='native':
                add(label,exp,'FID10k',scores[0],scope='block',block=0,form=form,n=10000)
            if blocks==5:
                for i,v in enumerate(scores):
                    add(label,'E6','FID10k',v,scope='block',form=form,block=i,first=i*10000,stop=(i+1)*10000,n=10000)
                for name,value in [('mean_FID10k',statistics.mean(scores)),('sample_sd_FID10k',statistics.stdev(scores)),
                                   ('twice_sample_sd_FID10k',2*statistics.stdev(scores)),
                                   ('archived_block0_FID10k',archived[label]),
                                   ('block0_minus_archived_FID10k',scores[0]-archived[label])]:
                    add(label,'E6',name,value,scope='five_blocks' if name.startswith(('mean','sample','twice')) else 'block0')
        if (label,'replacement') in observed:
            add(label,'E1' if label in LINEAR else 'E2','replacement_minus_original_FID10k',
                observed[label,'replacement']-observed[label,'original'],scope='block0')
    return rows,spectra,required


def table_bytes(rows):
    buffer=io.StringIO()
    writer=csv.DictWriter(buffer,fieldnames=FIELDS,lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['export','verify'])
    ap.add_argument('--raw',type=Path,default=OUT)
    ap.add_argument('--tables',type=Path,default=OUT/'curated')
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    rows,spectra,raw_hashes=raw_tables(args.raw,args.partial)
    table=table_bytes(rows)
    path=args.tables/'function.csv'
    manifest=args.tables/'function.json'
    if args.action=='export':
        args.tables.mkdir(parents=True,exist_ok=True)
        path.write_bytes(table)
        ids=[(args.raw/'probe.job').read_text().strip()]
        ids.extend(read(p)['job'] for p in sorted(args.raw.glob('*.job.json')))
        previous={read(p)['job']:record(read(p)['job']) for p in sorted((args.raw/'recovery/prior-jobs').glob('*.job.json'))}
        ledger={i:record(i) for i in ids}
        require(all(v['account']==ACCOUNT and ('gres/gpu=1' in v['allocation'] or
                    (int(v['seconds'])==0 and (args.partial or v['job'] in previous)))
                    for v in [*ledger.values(),*previous.values()]),'Slurm accounting')
        extra={p.name:sha(p) for p in [args.raw/'budget.json',args.raw/'probe.json',*sorted(args.raw.glob('identity-*.json'))]}
        for item in sorted((args.raw/'recovery').rglob('*')):
            if item.is_file():
                extra[str(item.relative_to(args.raw))]=sha(item)
        sources=[*Path(__file__).parent.glob('*.py'),Path(__file__).with_name('job.sh'),
                 ROOT/'docs/report4/ode-properties/protocol.md',ROOT/'docs/report4/ode-insight/generative-fid.csv',
                 ROOT/'docs/report4/ode-insight/results.json',ROOT/'ffn.py',ROOT/'engine_jit.py',ROOT/'denoiser.py',
                 ROOT/'model_jit.py',ROOT/'util/midpoint_eval.py',*sorted((ROOT/'studies/ode_insight_20261202').glob('*.py'))]
        doc=dict(status='partial' if args.partial else 'complete',raw_directory=str(args.raw),jobs=ledger,
                 previous_attempts=previous,gpu_seconds=sum(int(v['seconds']) for v in [*ledger.values(),*previous.values()]),gpu='NVIDIA H100 80GB HBM3',
                 budget=read(args.raw/'budget.json'),identity={k:read(args.raw/f'identity-{k}.json') for k in EPOCH},
                 source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
                 spectrum_order='ascending singular values on the fitted space',fit_spectra=spectra,
                 raw_sha256={**raw_hashes,**extra},csv_sha256=sha(path),rows=len(rows))
        manifest.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    else:
        doc=read(manifest)
        require(path.read_bytes()==table,'Raw replay differs from function.csv')
        require(doc['csv_sha256']==sha(path) and doc['rows']==len(rows),'CSV binding')
        require(doc['fit_spectra']==spectra,'singular spectra')
        require(all(sha(args.raw/k)==v for k,v in doc['raw_sha256'].items()),'raw checksums')
        require(all(sha(ROOT/k)==v for k,v in doc['source_sha256'].items()),'source checksums')
        require(doc['gpu_seconds']<=6*3600,'actual budget')
        if not args.partial:
            require(all(v['state']=='COMPLETED' and v['exit']=='0:0' for v in doc['jobs'].values()),'failed jobs')
            require(len(doc['jobs'])==13,'job count')
    print(f'{args.action.upper()} {len(rows)} rows, {len(raw_hashes)} raw artifacts, {len(spectra)*24} spectra')


if __name__=='__main__':
    main()
