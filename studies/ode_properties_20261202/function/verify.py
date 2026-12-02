"""Independently recompute tabulated medians, differences and the inputs to each reading."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[3]
DEST=ROOT/'docs/report4/ode-properties'


def verify(dest, raw=None):
    manifest=json.loads((dest/'function.json').read_text())
    path=dest/'function.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['csv_sha256']
    with path.open() as inp:
        rows=list(csv.DictReader(inp))
    assert len(rows)==manifest['rows']
    def select(label,metric,**filters):
        return [r for r in rows if r['model']==label and r['metric']==metric
                and all(r[k]==v for k,v in filters.items())]
    def one(label,metric,**filters):
        row,=select(label,metric,**filters)
        return float(row['value'])
    def close(x,y):
        assert math.isclose(x,y,rel_tol=2e-13,abs_tol=1e-14),(x,y)
    def receipt(name):
        p=raw/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==manifest['raw_sha256'][name],name
        return json.loads(p.read_text())
    partial=manifest['status']=='partial'
    complete_e1=complete_e2=complete_e6=checked_fid=0
    for label in ('R1','T','T2','K1','M4','native'):
        if select(label,'replacement_minus_original_FID10k'):
            changed=one(label,'FID10k',form='replacement')
            orig,=(float(r['value']) for r in select(label,'FID10k',form='original')
                    if r['experiment']!='E6')
            if raw:
                for form,observed in [('replacement',changed),('original',orig)]:
                    fid=receipt(f'fid-{label}-{form}.json')
                    close(fid['scores'][0]['fid10k'],observed)
            close(changed-orig,one(label,'replacement_minus_original_FID10k'))
            checked_fid+=1
        if select(label,'mean_FID10k'):
            block_rows=[r for r in select(label,'FID10k') if r['experiment']=='E6']
            values=[float(v['value']) for v in block_rows]
            assert [(int(v['first']),int(v['stop'])) for v in block_rows]==[(i,i+10000) for i in range(0,50000,10000)]
            if raw:
                ref=receipt(f'fid-{label}-original.json')
                assert values==[v['fid10k'] for v in ref['scores']]
            close(sum(values)/5,one(label,'mean_FID10k'))
            mean=sum(values)/5
            sd=math.sqrt(sum((x-mean)**2 for x in values)/4)
            close(sd,one(label,'sample_sd_FID10k'))
            close(2*sd,one(label,'twice_sample_sd_FID10k'))
            close(values[0]-one(label,'archived_block0_FID10k'),one(label,'block0_minus_archived_FID10k'))
            complete_e6+=1
        if select(label,'max_relative_velocity'):
            w={'T':3071,'R1':1200,'T2':2048}[label]
            for form in ('original','collapsed'):
                extra={'T':2*w,'T2':4*w*192,'R1':2*w*w}[label] if form=='original' else 0
                close(2*768*w+extra,one(label,'parameters',form=form))
            complete_e1+=1
        if select(label,'test_residual'):
            flow_rows=select(label,'test_residual',scope='flow')
            details=receipt(f'e2-{label}.json') if raw else {}
            for method in {r['form'] for r in flow_rows}:
                vs=[v for v in flow_rows if v['form']==method]
                assert {(int(r['block']),int(r['flow'])) for r in vs}=={(b,f) for b in range(12) for f in (1,2)}
                res=[]
                for row in vs:
                    b,f=int(row['block']),int(row['flow'])
                    if raw:
                        parts=[r for r in details['residual'] if (r['block'],r['flow'],r['method'])==(b,f,method)]
                        assert len(parts)==5
                        err,base=(sum(r[k] for r in parts) for k in ('diff_sq','base_sq'))
                    else:
                        err,base=map(float,[row['diff_sq'],row['base_sq']])
                    res.append(math.sqrt(err/base))
                    close(res[-1],float(row['value']))
                close(statistics.median(res),one(label,'median_test_residual',form=method))
                close(math.sqrt(sum(float(v['diff_sq']) for v in vs)/sum(float(v['base_sq']) for v in vs)),
                      one(label,'test_residual',form=method,scope='pooled'))
            for s in manifest['fit_spectra'][label]:
                key=dict(block=str(s['block']),flow=str(s['flow']))
                sig=s['singular_values']
                assert sig==sorted(sig) and sig[-1]>0
                for cut in (1e-5,1e-6,1e-7):
                    kept=[v for v in sig if v>(cut*sig[-1] if s['flow']==2 else 0)]
                    close(len(kept),one(label,'rank',cutoff=str(cut),**key))
                    close(sig[-1]/kept[0],one(label,'condition_retained',cutoff=str(cut),**key))
            complete_e2+=1
        for row in select(label,'relative_velocity'):
            close(math.sqrt(float(row['diff_sq'])/float(row['base_sq'])),float(row['value']))
            if raw:
                details=receipt(f'{row["experiment"].lower()}-{label}.json')
                cut=float(row['cutoff']) if row['cutoff'] else None
                source=[r for r in details['velocity'] if r['precision']==row['precision'] and r['cutoff']==cut]
                assert len(source)==5
                sums=[sum(sum(r[k]) for r in source) for k in ('diff_sq','base_sq')]
                close(math.sqrt(sums[0]/sums[1]),float(row['value']))
                if row['experiment']=='E1':
                    ratios=[math.sqrt(x/y) for r in source for x,y in zip(r['diff_sq'],r['base_sq'],strict=True)]
                    close(max(ratios),one(label,'max_relative_velocity',precision=row['precision']))
    if not partial:
        assert (complete_e1,complete_e2,complete_e6,checked_fid)==(3,2,2,5)
    print(f'PASS {len(rows)} rows; {complete_e1} E1 velocity, {complete_e2} E2 fit, {complete_e6} E6 block tables, {checked_fid} FID pairs')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tables',type=Path,default=DEST)
    ap.add_argument('--raw',type=Path)
    a=ap.parse_args()
    verify(a.tables,a.raw)
