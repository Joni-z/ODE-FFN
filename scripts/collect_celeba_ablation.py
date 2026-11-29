"""Collect completed M0 receipts from Torch into the review worktree."""
import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from util.ablation_proof import eval_hashes, source_hashes
from util.celeba_ablation import COUNTS, OPS
from util.midpoint_eval import atomic_json

DOC = CODE / 'docs/celeba128-ablation-20261130'


def remote(*args):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','torch',*map(str,args)],text=True)


def receipt(name):
    return json.loads(remote('cat', OPS/name))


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


def preflight():
    cpu = json.loads((DOC/'cpu.json').read_text())
    hashes = source_hashes(CODE)
    if cpu['status']!='PASS' or hashes!=cpu['source_sha256']:
        raise ValueError('CPU proof mismatch')
    cuda = {}
    for arm, params in COUNTS.items():
        row = receipt(f'preflight/{arm}.json')
        if (row['arm']!=arm or row['status']!='PASS' or row['source_sha256']!=hashes or
                row['params']!=params or row['batch']!=256 or not 0<row['optimizer_steps']<=50):
            raise ValueError(f'Preflight mismatch: {arm}')
        row['wall_seconds'] = elapsed(row['job_id'])
        cuda[arm] = row
    atomic_json(DOC/'readiness.json',dict(status='PASS',cpu=cpu,cuda=cuda))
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
    atomic_json(DOC/'timing.json',dict(arms=arms,updates_per_epoch=635,data_epoch_seconds=io_epoch,
        io_calibration='docs/celeba128-20261112/local-io-probe-w4.json',fid_calibration=overhead))
    print({a:round(t['projected_gpu_hours'],3) for a,t in arms.items()})
    if any(row['projected_gpu_hours']>15 for row in arms.values()):
        raise ValueError('PI stop: projected cost exceeds 15 GPU-h')


def e0():
    expected = {'swiglu':24.30356788635254,'isru_d':27.788681030273438}
    rows = {}
    for arm, ref in expected.items():
        row = receipt(f'e0/{arm}/fid.json')
        if (row['epoch']!=160 or row['arm']!=arm or row['seed']!=0 or row['ema']!=.9999
                or row['num_images']!=50000 or row['source_sha256']!=eval_hashes(CODE)):
            raise ValueError(f'E0 protocol mismatch: {arm}')
        row.update(wall_seconds=elapsed(row['job_id']),reference=ref,delta=row['fid']-ref)
        rows[arm] = row
    passed = all(abs(r['delta'])<=.3 for r in rows.values())
    atomic_json(DOC/'E0.json',dict(status='PASS' if passed else 'FAIL',arms=rows))
    print({a:r['fid'] for a,r in rows.items()})
    if not passed:
        raise ValueError('PI stop: E0 outside tolerance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','e0'))
    args = parser.parse_args()
    (preflight if args.phase=='preflight' else e0)()
