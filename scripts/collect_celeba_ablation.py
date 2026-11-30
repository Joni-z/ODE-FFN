"""Collect the M0 receipts and the 160-epoch results from Torch."""
import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from util.ablation_proof import eval_hashes, source_hashes
from util.celeba_ablation import ABLATION, COUNTS, OPS, STUDIES
from util.midpoint_eval import atomic_json

DOC = CODE / 'docs/celeba128-ablation-20261130'


def remote(*args):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','torch',*map(str,args)],text=True)


def receipt(name, ops=OPS):
    return json.loads(remote('cat', ops/name))


def elapsed(job):
    if not str(job).isdigit():
        raise ValueError(job)
    row = remote('sacct','-X','-nP','-j',job,'-o','JobID,State,ExitCode,ElapsedRaw').strip().split('|')
    if row[:3] != [str(job),'COMPLETED','0:0']:
        raise ValueError(f'Job is not complete: {row}')
    return int(row[3])


def calibration():
    historical = CODE/'docs/report4/celeba128-midpoint'
    jobs = json.loads((historical/'detached-launch.json').read_text())['jobs']
    pairs = json.loads((historical/'paired-results.json').read_text())
    rows = []
    for pair in pairs:
        if pair.get('network_forwards_per_batch') != 99:
            continue
        epoch = pair['epoch']
        job = next(j['job_id'] for j in jobs if j['phase']=='fid' and j['target']==epoch)
        wall = elapsed(job)
        batches = sum(pair['results'][k]['median_batch_seconds'] for k in ('midpoint2','midpoint4'))
        # Two full FID50k evaluations in that allocation; subtract their sampling time.
        rows.append(dict(gpu=pair['gpu'], epoch=epoch, job_id=job, wall_seconds=wall,
                         paired_batch_seconds=batches, overhead_per_fid_seconds=(wall-196*batches)/2))
    return rows


def preflight(study=ABLATION):
    doc = study.docs(CODE)
    cpu = json.loads((doc/'cpu.json').read_text())
    hashes = source_hashes(CODE, study.name)
    if cpu['status']!='PASS' or hashes!=cpu['source_sha256']:
        raise ValueError('CPU proof mismatch')
    cuda = {}
    for arm, params in study.counts.items():
        row = receipt(f'preflight/{arm}.json', study.ops)
        if (row['arm']!=arm or row['status']!='PASS' or row['source_sha256']!=hashes or
                row['params']!=params or row['batch']!=256 or not 0<row['optimizer_steps']<=50):
            raise ValueError(f'Preflight mismatch: {arm}')
        row['wall_seconds'] = elapsed(row['job_id'])
        cuda[arm] = row
    atomic_json(doc/'readiness.json',dict(status='PASS',cpu=cpu,cuda=cuda))
    overhead = calibration()
    io = json.loads((CODE/'docs/celeba128-20261112/local-io-probe-w4.json').read_text())
    io_epoch = 635*256/io['images_per_second']
    arms = {}
    for arm, row in cuda.items():
        available = [x['overhead_per_fid_seconds'] for x in overhead if x['gpu']==row['gpu']]
        # For a new card use the largest observed overhead until an on-card FID exists.
        overhead_s = statistics.median(available) if available else max(x['overhead_per_fid_seconds'] for x in overhead)
        sampler_s = row['sampler']['median_batch_seconds']
        fid_s = 196*sampler_s + overhead_s
        # Include the observed preflight allocation overhead once per train stage.
        startup = max(0,row['wall_seconds']-len(row['sampler']['batch_seconds'])*sampler_s
                      -(row['optimizer_steps']-1)*row['steady_step_seconds'])
        train_s = 20*max(io_epoch,635*row['steady_step_seconds']) + startup
        hours = 8*(train_s+fid_s)/3600
        arms[arm] = dict(gpu=row['gpu'],steady_step_seconds=row['steady_step_seconds'],
                         peak_training_bytes=row['peak_training_bytes'],peak_bytes=row['peak_bytes'],
                         heun50_batch_seconds=sampler_s,setup_seconds=startup,
                         fid_overhead_seconds=overhead_s,train_stage_seconds=train_s,fid_stage_seconds=fid_s,
                         train_limit_minutes=math.ceil(train_s*1.5/60),fid_limit_minutes=math.ceil(fid_s*1.5/60),
                         projected_gpu_hours=hours)
    atomic_json(doc/'timing.json',dict(arms=arms,updates_per_epoch=635,data_epoch_seconds=io_epoch,
        io_calibration='docs/celeba128-20261112/local-io-probe-w4.json',fid_calibration=overhead))
    print({a:round(t['projected_gpu_hours'],3) for a,t in arms.items()})
    if any(row['projected_gpu_hours']>15 for row in arms.values()):
        raise ValueError('PI stop: projected cost exceeds 15 GPU-h')


def e0(study=ABLATION):
    expected = {'swiglu':24.30356788635254,'isru_d':27.788681030273438}
    rows = {}
    for arm, ref in expected.items():
        row = receipt(f'e0/{arm}/fid.json', study.ops)
        if (row['epoch']!=160 or row['arm']!=arm or row['seed']!=0 or row['ema']!=.9999
                or row['num_images']!=50000 or row['source_sha256']!=eval_hashes(CODE, study.name)):
            raise ValueError(f'E0 protocol mismatch: {arm}')
        row.update(wall_seconds=elapsed(row['job_id']),reference=ref,delta=row['fid']-ref)
        rows[arm] = row
    passed = all(abs(r['delta'])<=.3 for r in rows.values())
    atomic_json(study.docs(CODE)/'E0.json',dict(status='PASS' if passed else 'FAIL',arms=rows))
    print({a:r['fid'] for a,r in rows.items()})
    if not passed:
        raise ValueError('PI stop: E0 outside tolerance')


MARGIN = 1.0  # FID, fixed in refine-logs/EXPERIMENT_PLAN.md before any result
JUDGED = (120, 140, 160)


def verdict(delta):
    """The plan's rule: judged on the 120, 140 and 160 milestones together."""
    if all(abs(delta[e]) < MARGIN for e in JUDGED):
        return 'negligible'
    if abs(delta[160]) >= MARGIN and all((delta[e] > 0) == (delta[160] > 0) for e in (120, 140)):
        return 'difference'
    return 'inconclusive'


def results():
    """Collect the 160-epoch receipts and apply the plan's decision rule."""
    commit = '9bb73f5158a5070182e33eedd8f42e279aad94d9'
    ledger = receipt('training/launch.json')
    if ledger['source_commit'] != commit or len(ledger['jobs']) != 32:
        raise ValueError('Unexpected launch ledger')
    ids = [j['job_id'] for j in ledger['jobs']]
    rows = remote('sacct', '-X', '-nP', '-j', ','.join(ids),
                  '-o', 'JobID,State,ExitCode,ElapsedRaw,NodeList').split()
    sacct = {r[0]: dict(state=r[1], exit=r[2], elapsed_seconds=int(r[3]), node=r[4])
             for r in (x.split('|') for x in rows)}
    if sorted(sacct) != sorted(ids) or any((s['state'], s['exit']) != ('COMPLETED', '0:0') for s in sacct.values()):
        raise ValueError('Not every job completed')
    hashes = eval_hashes(CODE)
    arms = {}
    for arm in COUNTS:
        if arm == 'swiglu':
            continue
        jobs = [dict(j, **sacct[j['job_id']]) for j in ledger['jobs'] if j['arm'] == arm]
        for j in jobs:
            j.pop('command')
        fid = {}
        for j in (j for j in jobs if j['phase'] == 'fid'):
            row = json.loads(remote('cat', Path(j['output']) / 'fid.json'))
            if (row['arm'] != arm or row['epoch'] != j['target'] or row['job_id'] != j['job_id']
                    or row['seed'] != 0 or row['ema'] != .9999 or row['num_images'] != 50000
                    or row['batch'] != 256 or row['sampler'] != 'single-branch Heun50'
                    or row['source_sha256'] != hashes):
                raise ValueError(f'FID receipt mismatch: {arm} {j["target"]}')
            row.pop('source_sha256')
            fid[row['epoch']] = row
        run = Path(jobs[0]['output'])
        epochs = [json.loads(x) for x in remote('cat', run / 'epochs.jsonl').splitlines()]
        progress = json.loads(remote('cat', run / 'progress.json'))
        if ([e['epoch'] for e in epochs] != list(range(1, 161)) or progress['status'] != 'complete'
                or progress['completed_epochs'] != 160 or sorted(fid) != list(range(20, 161, 20))):
            raise ValueError(f'Incomplete run: {arm}')
        arms[arm] = dict(run=str(run), params=COUNTS[arm], fid=fid, jobs=jobs,
                         final_epoch=epochs[-1], progress=progress)
    with open(CODE/'docs/celeba128-wide-20261114/continuation-160/matched-FID.csv') as f:
        ref = {int(r['epoch']): r for r in csv.DictReader(f)}
    base = {e: float(ref[e]['baseline']) for e in ref}
    k1 = {e: float(ref[e]['K1']) for e in ref}
    r1 = {e: arms['linear_shell']['fid'][e]['fid'] for e in ref}
    r4 = {e: arms['swiglu_narrow']['fid'][e]['fid'] for e in ref}
    q1 = {e: r1[e] - k1[e] for e in ref}
    a = {e: r4[e] - base[e] for e in ref}
    d = {e: k1[e] - base[e] for e in ref}
    decision = dict(
        margin=MARGIN, judged_epochs=list(JUDGED), screen_epoch=100,
        Q1=dict(contrast='R1 - K1', delta=q1, verdict=verdict(q1)),
        Q2=dict(contrast='A = R4 - baseline', A=a, D_K1_minus_baseline=d,
                A_over_D={e: a[e] / d[e] for e in ref}, verdict=verdict(a),
                half_gap_at_160=a[160] >= d[160] / 2))
    atomic_json(DOC/'results.json', dict(
        source_commit=commit, plan='refine-logs/EXPERIMENT_PLAN.md',
        references=dict(file='docs/celeba128-wide-20261114/continuation-160/matched-FID.csv',
                        baseline=base, K1=k1),
        arms=arms, decision=decision))
    with open(DOC/'results.csv', 'w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['epoch', 'baseline', 'K1', 'R1', 'R4'])
        for e in range(20, 161, 20):
            out.writerow([e, base.get(e, ''), k1.get(e, ''),
                          arms['linear_shell']['fid'][e]['fid'], arms['swiglu_narrow']['fid'][e]['fid']])
    print({q: decision[q]['verdict'] for q in ('Q1', 'Q2')}, 'A >= D/2 at 160:', decision['Q2']['half_gap_at_160'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','e0','results'))
    parser.add_argument('--study', choices=STUDIES, default='ablation')
    args = parser.parse_args()
    if args.phase == 'results':
        if args.study != 'ablation':
            parser.error('results is bound to the completed R1/R4 study')
        results()
    else:
        {'preflight': preflight, 'e0': e0}[args.phase](STUDIES[args.study])
