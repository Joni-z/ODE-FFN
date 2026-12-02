"""Refuse incomplete or mixed receipts. Export the registered quantities without interpreting them."""
import csv
import json
import math
import re
import sys
from pathlib import Path

from common import ARMS, OPS, SRC, TIMES, file_hash, read, publish

B_EPOCHS={m:([100,120] if m=='T2' else [100,120,160] if m=='W2' else [100,160]) for m in ARMS}
REASON='N/A — run ended at epoch 120'


def require(ok,why):
    if not ok:
        raise ValueError(why)


def require_eager(receipt):
    require(receipt.get('compiled') is False and receipt.get('autocast')=='cuda-bfloat16',
            f"Unexpected inference path in job {receipt.get('job')}")


def table(path,rows):
    cols=list(dict.fromkeys(c for row in rows for c in row))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def collect_operators(receipt):
    operator_rows=[]
    by_epoch={}
    for model in ARMS:
        a=receipt(f'A-{model}.json')
        epochs=set(range(0,(120 if model=='T2' else 160)+1,20))
        flows=['1=2'] if model=='W1' else ['1','2']
        ids=a['checkpoints']
        require({r['epoch'] for r in ids}==epochs and len(ids)==len(epochs),f'{model}: checkpoint inventory')
        for item in ids:
            require(len(item['sha256'])==64 and item['model']==model,'checkpoint identity')
            by_epoch[model,item['epoch']]=item
        target={(e,b,f) for e in epochs for b in range(12) for f in flows}
        require(len(a['rows'])==len(target) and {(r['epoch'],r['block'],r['flow']) for r in a['rows']}==target,'operator rows '+model)
        for r in a['rows']:
            require(r['model']==model and r['spectral_norm']>0 and r['stable_rank']>0,'invalid P norm or identity')
            require(r['epoch'] or r['relative_change']==0,'nonzero initial drift')
            operator_rows.append(dict(r,checkpoint_sha256=by_epoch[model,r['epoch']]['sha256']))
    return operator_rows,by_epoch


def collect(partial=False):
    flow_rows,consistency=[],[]
    rawhash={}
    def receipt(name):
        path=OPS/'raw'/name
        rawhash[name]=file_hash(path)
        return read(path)
    operator_rows,by_epoch=collect_operators(receipt)
    if partial:
        export_at_stop(operator_rows,by_epoch,rawhash)
        return
    bank=read(OPS/'bank/manifest.json')
    require(file_hash(OPS/'bank/bank.pt')==bank['sha256'] and len(bank['samples'])==2048,'input bank')
    historical=read(OPS/'at-stop/results.json')
    require(historical['raw_A_sha256']==rawhash,'Part A receipts changed since round 2')
    jobs=read(OPS/'accounting-r3.json')
    require(all(j['state']=='COMPLETED' and j['exit']=='0:0' and j['account']=='torch_pr_637_tandon_advanced'
                for j in jobs.values()),'Round 3 accounting')
    def paired_receipt(name, job_name):
        record=receipt(name)
        require_eager(record)
        require(record['job']==jobs[job_name]['job'],'Receipt and ledger job differ: '+name)
        return record
    for model in ARMS:
        for epoch in B_EPOCHS[model]:
            b=paired_receipt(f'B-{model}-{epoch}.json',f'B-{model}-{epoch}')
            require(b['identity']==by_epoch[model,epoch] and b['bank_sha256']==bank['sha256'] and b['images']==2048,'B binding')
            target={(t,i,f) for t in (*TIMES,'pooled') for i in range(12) for f in (1,2)}
            require(len(b['rows'])==len(target) and {(r['t'],r['block'],r['flow']) for r in b['rows']}==target,'B rows')
            role='scheduled'
            if epoch==120:
                role='matched W2 comparison at twin endpoint' if model=='W2' else 'last available milestone after registered screen'
            for r in b['rows']:
                require(r['r_p90']>=r['r_median']>=0 and r['abs_gt1_count']<=r['entries'],'invalid activation statistics')
                if r['t']!='pooled':
                    require(r['tokens']%2048==0 and r['median_abs_y']>=0,'invalid exact median or token count')
                flow_rows.append(dict(model=model,epoch=epoch,epoch_role=role,checkpoint_sha256=b['identity']['sha256'],**r))
    flow_rows.append(dict(model='T2',epoch=160,epoch_role=REASON))
    for model in ('K1','W3'):
        c=paired_receipt(f'C-{model}.json',f'C-{model}-160')
        require(c['identity']==by_epoch[model,160] and c['bank_sha256']==bank['sha256'] and c['images']==2048,'C binding')
        methods=[('euler',k) for k in (1,2,4,8)]+[('rk4',8)]
        target={(t,m,k,i) for t in TIMES for m,k in methods for i in [*range(12),None]}
        require(len(c['rows'])==len(target) and {(r['t'],r['method'],r['steps'],r['block']) for r in c['rows']}==target,'C rows')
        for r in c['rows']:
            require(math.isclose(r['relative_l2'],math.sqrt(r['difference_squared_sum']/r['base_squared_sum']),rel_tol=2e-15),'relative L2')
            require(r['steps']!=1 or r['max_abs']==r['relative_l2']==0,'K=1 did not reproduce stored model')
            consistency.append(dict(model=model,epoch=160,checkpoint_sha256=c['identity']['sha256'],**r))
        for method,steps in methods:
            for i in [*range(12),None]:
                group=[r for r in c['rows'] if (r['method'],r['steps'],r['block'])==(method,steps,i)]
                base=sum(r['base_squared_sum'] for r in group)
                err=sum(r['difference_squared_sum'] for r in group)
                consistency.append(dict(model=model,epoch=160,checkpoint_sha256=c['identity']['sha256'],t='pooled',
                        method=method,steps=steps,output=group[0]['output'],block=i,relative_l2=math.sqrt(err/base),
                        base_squared_sum=base,difference_squared_sum=err,max_abs=max(r['max_abs'] for r in group)))
    pilot=paired_receipt('pilot-FID-1.json','pilot-FID-1')
    require(pilot.get('uncompiled_k1_bitwise') is True,'Eager K=1 sampler check')
    fid_pair={}
    for k in (1,8):
        f=paired_receipt(f'FID-{k}.json',f'FID-{k}')
        require(f['steps']==k,'FID solver identity')
        fid_pair[str(k)]=f
        require(f['identity']==by_epoch['K1',160] and (f['images'],f['seed'],f['batch'],f['sampler'])==
                (10000,0,256,'single-branch Heun50') and math.isfinite(f['fid10k']),'FID binding')
        consistency.append(dict(model='K1',epoch=160,checkpoint_sha256=f['identity']['sha256'],
                                method='euler',steps=k,output='FID10k',fid10k=f['fid10k']))
    for key in ('identity','seed','batch','images','sampler','reference','gpu','autocast','compiled','cuda_rng_start_sha256'):
        require(fid_pair['1'][key]==fid_pair['8'][key], f'Unmatched FID10k input or runtime: {key}')
    reading_inputs=[]
    for model,epochs in B_EPOCHS.items():
        for epoch in epochs:
            for t in (*TIMES,'pooled'):
                cells=[r for r in flow_rows if (r['model'],r['epoch'],r.get('t'))==(model,epoch,t)]
                reading_inputs.append(dict(model=model,epoch=epoch,t=t,flows=len(cells),
                        flows_with_median_r_below_01=sum(r['r_median']<.1 for r in cells),
                        flows_with_abs_gt1_fraction_below_01=sum(r['fraction_abs_gt1']<.1 for r in cells),
                        flows_with_q_relative_below_01=sum(r['q_minus_y_over_y']<.1 for r in cells),
                        flows_meeting_both_h2_thresholds=sum(r['q_minus_y_over_y']<.1 and r['fraction_abs_gt1']<.1 for r in cells)))
    # Validate every row before creating the deliverables.
    dest=OPS/'curated'
    dest.mkdir(exist_ok=True)
    for name,rows in [('operators',operator_rows),('flow',flow_rows),('consistency',consistency)]:
        table(dest/(name+'.csv'),rows)
    sources=[*Path(__file__).parent.glob('*.py'),Path(__file__).parent/'job.sh',*SRC.glob('*.py'),
             *(SRC/'util').rglob('*.py'),SRC/'scripts/activate_torch.sh']
    require(file_hash(dest/'operators.csv')==historical['operator_table_sha256'],'Part A table changed')
    publish(dest/'results.json',dict(status='PASS',commit=(OPS/'base-commit.txt').read_text().strip(),raw_workspace=str(OPS),
            source_sha256={str(p.relative_to(SRC)):file_hash(p) for p in sorted(sources)},raw_receipt_sha256=rawhash,
            table_sha256={p.name:file_hash(p) for p in dest.glob('*.csv')},
            round2=dict(record_path=str(OPS/'at-stop/results.json'),record_sha256=file_hash(OPS/'at-stop/results.json'),
                        jobs=historical['jobs'],source_sha256=historical['source_sha256'],k1_check=historical['k1_check']),
            jobs=jobs,fid10k=fid_pair,
            initial_check=read(OPS/'probe.json')['initial'],checkpoints=list(by_epoch.values()),reading_inputs=reading_inputs,
            input_bank=dict(manifest_path=str(OPS/'bank/manifest.json'),manifest_sha256=file_hash(OPS/'bank/manifest.json'),**bank),
            config=dict(ema=.9999,seed=0,times=TIMES,images=2048,b_epochs=B_EPOCHS,unavailable={'T2/160':REASON},
                        solver_modes=methods,gen_seed=0,gen_images=10000,gen_batch=256,outer='single-branch Heun50',
                        compiled=False,fid_comparison='within-study eager FID10k only',op_dtype='float64',autocast='cuda bfloat16',block_index='zero based'),counts=dict(
                        operators=len(operator_rows),flow=len(flow_rows),consistency=len(consistency))))
    print('PASS',len(operator_rows),'A rows,',len(flow_rows),'B rows including N/A,',len(consistency),'C rows')

def export_at_stop(rows, identities, hashes):
    from watch import snapshot
    jobs=snapshot(historical=True)
    require(all(j['state']=='COMPLETED' or j['state'].startswith(('FAILED','CANCELLED')) for j in jobs.values()),'jobs still active')
    for m in ARMS:
        require(jobs['A-'+m]['state']=='COMPLETED' and jobs['A-'+m]['exit']=='0:0','A allocation')
    failed=jobs['pilot-FID-1']
    log=OPS/f"in1-pilot-FID-1-{failed['job']}.out"
    message=log.read_text()
    mismatch=re.search(r'ValueError: Compiled K=1 velocity differs: ([0-9.]+)',message)
    require(failed['state']=='FAILED' and mismatch and float(mismatch[1])>0,'missing K=1 failure evidence')
    probe=read(OPS/'probe.json')
    dest=OPS/'at-stop'
    dest.mkdir(exist_ok=True)
    table(dest/'operators.csv',rows)
    scripts=Path(__file__).parent
    sources=[*scripts.glob('*.py'),scripts/'job.sh',*SRC.glob('*.py'),*(SRC/'util').rglob('*.py'),SRC/'scripts/activate_torch.sh']
    docs=sorted((SRC/'docs').rglob('*.json'))
    publish(dest/'results.json',dict(status='BLOCKED',commit=(OPS/'base-commit.txt').read_text().strip(),raw_workspace=str(OPS),
        counts=dict(operator_rows=len(rows),training_checkpoints=sum(e>0 for _,e in identities),
                    initial_operator_sets=sum(e==0 for _,e in identities),full_flow_rows=0,full_consistency_rows=0,FID10k=0),
        config=dict(operators_dtype='float64',milestone_weights='model_ema1',ema=.9999,model_seed=0,blocks='zero based',
                    planned_b_epochs=B_EPOCHS,unavailable={'T2/160':REASON},planned_times=TIMES,planned_images=2048),
        checkpoints=list(identities.values()),initial_check=probe['initial'],raw_A_sha256=hashes,
        source_sha256={str(p.relative_to(SRC)):file_hash(p) for p in sorted(sources)},
        evidence_sha256={str(p.relative_to(SRC)):file_hash(p) for p in docs},
        operator_table_sha256=file_hash(dest/'operators.csv'),jobs=jobs,
        k1_check=dict(eager_probe={m:probe[m] for m in ('K1','W3')},eager_job=probe['job'],eager_batch=32,
                      probe_sha256=file_hash(OPS/'probe.json'),compiled_job=failed['job'],compiled_model='K1',
                      epoch=160,model_ema_sha_source=probe['K1']['identity']['sha256'],compiled_batch=8,t=.5,
                      max_abs_velocity_difference=float(mismatch[1]),log=str(log),log_sha256=file_hash(log),
                      recompile_limit_warning='hit config.recompile_limit' in message)))
    print(f'PARTIAL PASS: {len(rows)} A rows; {len(identities)} model/epoch identities; compiled K=1 max abs {mismatch[1]}')


if __name__=='__main__':
    collect('--at-stop' in sys.argv)
