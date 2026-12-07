"""Collect the M0 receipts and the 160-epoch results from Torch."""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from util.ablation_proof import eval_hashes, launch_eval_hashes, source_hashes, validate_gate_probe, validate_preflight_losses, validate_screen_cost
from util.celeba_ablation import ABLATION, GATE, LRCONTROLS, N1, OPS, OVERPARAM, STUDIES, WIDTH, NATIVE_FID_CSV, N1I_4X_REF, lr_screen_targets, lr_screen_decision
from scripts.submit_celeba_ablation import schedule
from util.midpoint_eval import atomic_json

REF = NATIVE_FID_CSV
MILESTONES = tuple(range(20, 161, 20))
# JiT-B/16 on 128px: net.pos_embed is its sole frozen parameter (model_jit.JiT).
FROZEN_POSITION_PARAMS = (128 // 16) ** 2 * 768
COMMITS = {'ablation': '9bb73f5158a5070182e33eedd8f42e279aad94d9',
           'width': 'b038c8a49cd5dd7fccc78cce223a9bf183181991',
           'twin': '65dab59c608215b0dc6026606cd57a9b8f63a812',
           'twin2': '2911e0dc58211390f4df273448929f8b86922de7', 'gate': '8937d3a3bc025bcd2d330d1099959699b25623ac',
           'n1': 'e420d620653374869fa7c48f2cc025eda226f535', 'overparam': '4be8ddf3286446b92dd75baca0fcf13297d082c6',
           'lrcontrols': '9f51f9d8e83e84644740e63045dae06b0111efe2', 'k14x': 'edbbb63559084f6c9fdec5eec2e90dff5ed4a6fe',
           'steplr': '653e9e06549f03c797f4fe0dd18149b85d5cdb41'}
WIDTH_LABELS = {'shared_flow': 'W1', 'lowrank_flow': 'W2', 'diag_flow': 'W3'}
FAILURES = {'FAILED', 'TIMEOUT', 'CANCELLED', 'NODE_FAIL', 'OUT_OF_MEMORY'}


def remote(*args, input=None):
    command = shlex.join(str(arg) for arg in args)
    return subprocess.check_output(['ssh', '-o', 'BatchMode=yes', 'torch', command], input=input, text=True)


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


def empirical_screen(cuda, study=OVERPARAM):
    """Scale completed epoch-100 allocations by separate train/sampler preflight ratios."""
    n1 = json.loads((N1.docs(CODE)/'results.json').read_text())
    gate = json.loads((GATE.docs(CODE)/'results-g2.json').read_text())
    controls = {}
    for historical, arm, jobs in [(N1, 'mlp', n1['arms']['mlp']['jobs']),
                             (GATE, 'swiglu_ode2', gate['jobs'])]:
        receipt = json.loads((historical.docs(CODE)/'readiness.json').read_text())['cuda'][arm]
        stages = {}
        for phase in ('train', 'fid'):
            by_name = {j['name']: j for j in jobs}
            rows = [by_name[f'{arm}-{phase}-{e}'] for e in range(20, 101, 20)]
            if any((j['state'], j['exit']) != ('COMPLETED', '0:0') or j['elapsed_seconds'] <= 0 for j in rows):
                raise ValueError(f'Invalid calibration allocation for {arm}')
            stages[phase] = dict(seconds=sum(j['elapsed_seconds'] for j in rows),
                                 jobs=[dict(id=j['job_id'], seconds=j['elapsed_seconds'], node=j['node']) for j in rows])
        controls[arm] = dict(study=historical.name, gpu=receipt['gpu'], preflight_job=receipt['job_id'],
                             train_speed=receipt['steady_step_seconds'], fid_speed=receipt['sampler']['median_batch_seconds'],
                             allocations=stages)
    arms = {}
    for arm, row in cuda.items():
        candidates = ['swiglu_ode2'] if arm in ('swiglu_linear', 'swiglu_4x') else ['mlp']
        matched = [a for a in candidates if controls[a]['gpu'] == row['gpu']]
        stages = {}
        for phase, speed in [('train', row['steady_step_seconds']), ('fid', row['sampler']['median_batch_seconds'])]:
            key = phase + '_speed'
            source = max(matched or candidates, key=lambda a: controls[a][key])
            control = controls[source]
            ratio = speed / control[key]
            stages[phase] = dict(control=source, matched_gpu=bool(matched), speed_ratio=ratio,
                                 seconds=control['allocations'][phase]['seconds'] * ratio)
        arms[arm] = dict(gpu=row['gpu'], stages=stages,
                         projected_gpu_hours=sum(v['seconds'] for v in stages.values()) / 3600)
    return dict(controls=controls, arms=arms, total_gpu_hours=sum(v['projected_gpu_hours'] for v in arms.values()),
                gate_gpu_hours=study.screen_gate_gpu_hours, allocation_cap_gpu_hours=study.screen_cap_gpu_hours)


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
        if study.name == 'gate':
            validate_gate_probe(row)
        if study.screen_gate_gpu_hours or study.name == 'steplr':
            validate_preflight_losses(row)
        if study.name == 'steplr':
            validate_steplr_rates(arm, row)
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
    timing = dict(arms=arms, updates_per_epoch=635, data_epoch_seconds=io_epoch,
                  io_calibration='docs/celeba128-20261112/local-io-probe-w4.json', fid_calibration=overhead)
    if study.name == 'steplr':
        timing['n1i_4x_reuse'] = steplr_timing(arms)
    if study.screen_gate_gpu_hours:
        timing['inherited_estimate'] = dict(epochs=160, use='per-job limits and 15 GPU-h per-arm ceiling to 160',
                                            screen_gpu_hours=sum(row['projected_gpu_hours'] * 5 / 8 for row in arms.values()))
        timing['empirical_screen'] = empirical_screen(cuda, study)
    atomic_json(doc/'timing.json', timing)
    if study.screen_gate_gpu_hours:
        validate_screen_cost(timing, study.arms, study.screen_gate_gpu_hours)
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
    if abs(delta[160]) >= MARGIN and all(delta[e] * delta[160] > 0 for e in (120, 140)):
        return 'difference'
    return 'inconclusive'


# Both snippets run on the login node with Python's standard library and open files read-only.
LEDGER_QUERY = """\
import json, subprocess, sys
from pathlib import Path
ledger = json.loads(Path(sys.argv[1]).read_text())
ids = ','.join(job['job_id'] for job in ledger['jobs'])
rows = subprocess.check_output(['sacct', '-X', '-nP', '-j', ids, '-o',
                               'JobID,State,ExitCode,ElapsedRaw,NodeList,Account'], text=True)
print(json.dumps([ledger, rows]))
"""

RUN_QUERY = """\
import hashlib, json, re, sys
from pathlib import Path
request = json.loads(sys.argv[1])
arms = {}
for arm, spec in request.items():
    run = Path(spec['run'])
    progress_file = run / 'progress.json'
    progress = json.loads(progress_file.read_text()) if progress_file.is_file() else {}
    epoch_file = run / 'epochs.jsonl'
    epochs = []
    if epoch_file.is_file():
        with epoch_file.open() as stream:
            epochs = [json.loads(line) for line in stream if line.endswith('\\n') or spec['full']]
    fids = {}
    for target, folder in spec['fid'].items():
        file = Path(folder) / 'fid.json'
        if file.is_file():
            fids[target] = json.loads(file.read_text())
    row = dict(progress=progress, epochs=epochs, fid=fids)
    if 'train_log' in spec:
        log = Path(spec['train_log'])
        with log.open() as stream:
            for line in stream:
                match = re.search(r'Number of trainable parameters: (\\d+)\\.(\\d{6})M', line)
                if match:
                    row['trainable_params'] = int(''.join(match.groups()))
                    break
            else:
                raise ValueError(f'Missing parameter count in {log}')
    if spec.get('operators'):
        operators = run / spec['operators']
        digest = hashlib.sha256()
        with operators.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        row['operators_0000'] = dict(path=str(operators), size_bytes=operators.stat().st_size,
                                     sha256=digest.hexdigest())
    arms[arm] = row
print(json.dumps(arms))
"""


# SHA-256 of sorted, compact JSON for each complete launch ledger, before and
# after Addendum 10. This pins the screen prefix, all sbatch arguments and
# dependencies, and each of the six specific new IDs in submission order.
ADDENDUM10_LEDGERS = {
    'k14x': ('f5fc007d99b37b0aca07d37c0950946720ce05212569c926ea8bdcf9a996cce2',
             '9af29e0cc32c9ca0d6a2b02ecfa2615d4fbe301e9a22a681c42ac7f6260329e0'),
    'lrcontrols': ('170acafa3c7148a87f5d32cbbf7b4eb36d53658b7a9969ffd4b5051a6dec1125',
                   '4aaad6336acf12e137ce4e5be0e44716c5e434bff7fc6dfd990f405fc01ef1e4'),
}
ADDENDUM10_ARMS = {'k14x': 'isru_d_4x', 'lrcontrols': 'linear_shell_4x'}


def ledger_digest(ledger):
    return hashlib.sha256(json.dumps(ledger, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def ledger_jobs(study):
    if COMMITS[study.name] is None:
        raise ValueError(f'{study.name} launch commit is not registered; status and results are unavailable')
    ledger, accounting = json.loads(remote('python3', '-B', '-', study.ops/'training/launch.json', input=LEDGER_QUERY))
    if study.name in ADDENDUM10_LEDGERS and ledger_digest(ledger) not in ADDENDUM10_LEDGERS[study.name]:
        raise ValueError(f'Unexpected {study.name} ledger: differs from both the frozen screen and Addendum 10')
    jobs = ledger['jobs']
    planned = list(schedule(study))
    if study.screen_gate_gpu_hours:
        for arm in study.arms:
            if any(j['arm'] == arm and j['target'] > 100 for j in jobs):
                planned.extend(schedule(study, arm))
    expected = {name: (arm, phase, epoch, str(path)) for name, _, arm, phase, epoch, path in planned}
    if (ledger['source_commit'] != COMMITS[study.name] or len(jobs) != len(expected)
            or {j['name'] for j in jobs} != expected.keys()
            or len({j['job_id'] for j in jobs}) != len(jobs)):
        raise ValueError(f'Unexpected {study.name} launch ledger (expected {len(expected)} jobs at {COMMITS[study.name]})')
    states = {}
    for line in accounting.splitlines():
        job_id, state, exit_code, seconds, node, account = line.split('|')
        if job_id in states:
            raise ValueError(f'Duplicate accounting row for job {job_id}')
        states[job_id] = dict(state=state.split()[0].rstrip('+'), exit=exit_code,
                              elapsed_seconds=int(seconds), node=node, account=account)
    for job in jobs:
        if (not job['job_id'].isdigit() or expected[job['name']] !=
                (job['arm'], job['phase'], job['target'], job['output'])):
            raise ValueError(f'Ledger job mismatch: {job["name"]}')
        job.pop('command', None)
        job.update(states.pop(job['job_id'], {'state': 'UNKNOWN'}))
    if states:
        raise ValueError(f'Unexpected accounting IDs: {list(states)}')
    return ledger


def run_files(study, jobs, full):
    request = {}
    for arm in study.arms:
        train = next(j for j in jobs if (j['arm'], j['phase'], j['target']) == (arm, 'train', 20))
        request[arm] = dict(run=train['output'], full=full, fid={
            j['target']: j['output'] for j in jobs if j['arm'] == arm and j['phase'] == 'fid'})
        if full and study.name != 'ablation':
            if study.name not in ('gate', 'n1', 'overparam', 'lrcontrols', 'steplr'):
                request[arm]['operators'] = 'operators/epoch-0000.pth' if study.name == 'k14x' else 'operators-0000.pt'
            request[arm]['train_log'] = str(study.ops / f"{train['name']}-{train['job_id']}.out")
    return json.loads(remote('python3', '-B', '-', json.dumps(request), input=RUN_QUERY))


def checked_fids(arm, jobs, raw, hashes):
    run = Path(next(j['output'] for j in jobs if j['phase'] == 'train'))
    fid = {}
    for job in jobs:
        epoch = job['target']
        if job['phase'] != 'fid' or str(epoch) not in raw:
            continue
        row = raw[str(epoch)]
        expected = dict(arm=arm, epoch=epoch, job_id=job['job_id'], seed=0, ema=.9999,
                        num_images=50000, batch=256, sampler='single-branch Heun50',
                        source_sha256=hashes, checkpoint=str(run/f'checkpoint-{epoch:04d}.pth'))
        for key, value in expected.items():
            if row.get(key) != value:
                raise ValueError(f'FID receipt mismatch: {arm} epoch {epoch}, {key}')
        if (not re.fullmatch('[0-9a-f]{64}', row.get('checkpoint_sha256', ''))
                or not math.isfinite(row['fid']) or not row['gpu']):
            raise ValueError(f'Invalid FID or checkpoint receipt: {arm} epoch {epoch}')
        fid[epoch] = row
    return fid


def references():
    with (CODE/REF).open() as f:
        rows = list(csv.DictReader(f))
    if [int(r['epoch']) for r in rows] != [100, *JUDGED]:
        raise ValueError('Incomplete historical FID reference')
    return {key: {int(r['epoch']): float(r[key]) for r in rows} for key in ('baseline', 'K1')}


def control_rows(study):
    with (study.docs(CODE)/'results.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [int(r['epoch']) for r in rows] != list(MILESTONES):
        raise ValueError(f'Incomplete {study.name} reference')
    return rows


# Each twin changes one response in its own width-matched parent.
TWIN_CONTRASTS = {'twin': ('W3', 'T', 'J', 'G'), 'twin2': ('W2', 'T2', 'J2', 'G2')}


def width_reference(label):
    return {int(r['epoch']): float(r[label]) for r in control_rows(WIDTH)}


def r1_reference():
    return {int(row['epoch']): float(row['R1']) for row in control_rows(ABLATION)}


K1_SCREEN_CSV = 'docs/celeba128-wide-20261114/FID-curve.csv'


def k1_reference(late):
    with (CODE / K1_SCREEN_CSV).open() as stream:
        early = {int(r['epoch']): float(r['FID50k']) for r in csv.DictReader(stream) if r['order'] == '1'}
    if set(early) != set(range(20, 101, 20)) or early[100] != late[100]:
        raise ValueError('Incomplete or inconsistent K1 reference')
    return {**early, **late}


def mlp_reference_at_screen_and_late(target, continued):
    ref = {100: target}
    if continued:
        mlp = {int(r['epoch']): float(r['N1i-4x']) for r in control_rows(OVERPARAM)}
        if mlp[100] != target:
            raise ValueError('N1i-4x history disagrees with the pinned screen receipt')
        ref.update({e: mlp[e] for e in JUDGED})
    return ref


def addendum10_evidence(study, arms, native, mlp):
    """Bind the joint budget and contrasts to the two frozen ledgers and FID receipts."""
    peer_name, = ADDENDUM10_ARMS.keys() - {study.name}
    peer = STUDIES[peer_name]
    ledger = ledger_jobs(peer)
    peer_arm = ADDENDUM10_ARMS[peer_name]
    peer_jobs = [j for j in ledger['jobs'] if j['arm'] == peer_arm]
    raw = run_files(peer, ledger['jobs'], full=False)[peer_arm]['fid']
    peer_fids = checked_fids(peer_arm, peer_jobs, raw, launch_eval_hashes(CODE, ledger['source_commit'], peer_name))
    arm = ADDENDUM10_ARMS[study.name]
    records = {study.name: (arms[arm]['jobs'], arms[arm]['fid']), peer_name: (peer_jobs, peer_fids)}
    late_jobs = [j for jobs, _ in records.values() for j in jobs if j['target'] in JUDGED]
    if len(late_jobs) != 12 or any((j['state'], j.get('exit'), j.get('account')) !=
                                   ('COMPLETED', '0:0', 'torch_pr_637_tandon_advanced') for j in late_jobs):
        raise ValueError('Incomplete Addendum 10 allocations')
    ids = [j['job_id'] for j in late_jobs]
    allocation = remote('sacct', '-X', '-nP', '-j', ','.join(ids), '-o', 'JobID,Partition,AllocTRES')
    partitions = {}
    for line in allocation.splitlines():
        job_id, partition, resources = line.split('|')
        if job_id in partitions or 'gres/gpu=1' not in resources.split(',') or partition != 'a100_tandon':
            raise ValueError(f'Unexpected Addendum 10 GPU allocation: {line}')
        partitions[job_id] = partition
    if partitions.keys() != set(ids):
        raise ValueError('Missing or unexpected Addendum 10 allocation IDs')
    scores = {'native': native, 'N1i-4x': mlp}
    hours = {}
    for name in ADDENDUM10_ARMS:
        jobs, fids = records[name]
        label = labels(STUDIES[name])[ADDENDUM10_ARMS[name]]
        if not all(e in fids for e in (100, *JUDGED)):
            raise ValueError(f'Incomplete Addendum 10 FID receipts: {label}')
        scores[label] = {e: fids[e]['fid'] for e in (100, *JUDGED)}
        hours[label] = sum(j['elapsed_seconds'] for j in jobs if j['target'] in JUDGED) / 3600
        for j in jobs:
            if j['target'] in JUDGED:
                if 'A100' not in fids[j['target']]['gpu']:
                    raise ValueError(f"FID device disagrees with its allocation: {j['name']}")
                j.update(partition=partitions[j['job_id']], gpu_type='A100', gpu_hours=j['elapsed_seconds'] / 3600)
    contrasts = {}
    for a, b in [('K1-4x', 'R1-4x'), ('K1-4x', 'N1i-4x'), ('K1-4x', 'native'),
                 ('R1-4x', 'N1i-4x'), ('R1-4x', 'native')]:
        delta = {e: scores[a][e] - scores[b][e] for e in (100, *JUDGED)}
        rule = verdict(delta)
        contrasts[a + ' - ' + b] = dict(delta=delta, verdict=rule,
                                         better=(a if delta[160] < 0 else b) if rule == 'difference' else None)
    return dict(deviation='Both arms continued after their epoch-100 stop decisions. The hypothesis followed the screens.',
                launcher='scripts/continue_after_deviation.py',
                submission_log=str(study.ops.parent / 'addendum10-20261205/submit.log'),
                launch_ledgers={n: str(STUDIES[n].ops / 'training/launch.json') for n in ADDENDUM10_ARMS},
                screen_backups='training/launch.before-addendum10.json',
                budget=dict(original_cap_gpu_hours=3.5, amended_cap_gpu_hours=5.0,
                            amendment_time='2026-12-05T04:55:00+08:00',
                            timing='After 7 jobs and 3.518 GPU-h, before any post-screen FID was read.',
                            jobs=len(late_jobs), by_arm_gpu_hours=hours,
                            gpu_hours=sum(j['elapsed_seconds'] for j in late_jobs) / 3600),
                contrasts=contrasts)


# Addendum 11: each arm's registered contrast at the matched effective rate, then
# the descriptive contrast with N1i-4x. All three references cover epochs 20-160.
STEPLR_CONTRASTS = {'mlp_init_12x': ('D', 'R1-4x'), 'mlp_init_3x': ('E', 'R1')}
STEPLR_CAP_GPU_HOURS = 14
STEPLR_REFERENCE_FILES = {'R1': str(ABLATION.docs(Path('.'))/'results.csv'),
                          'R1-4x': str(LRCONTROLS.docs(Path('.'))/'results.csv'),
                          'N1i-4x': str(OVERPARAM.docs(Path('.'))/'results.csv')}


def steplr_references():
    r1_4x = {int(r['epoch']): float(r['R1-4x']) for r in control_rows(LRCONTROLS)}
    n1i_4x = {int(r['epoch']): float(r['N1i-4x']) for r in control_rows(OVERPARAM)}
    return {'R1': r1_reference(), 'R1-4x': r1_4x, 'N1i-4x': n1i_4x}


def validate_steplr_rates(arm, row):
    scale = {'mlp_init_3x': 3, 'mlp_init_12x': 12}[arm]
    groups = [(g['lr'], g['lr_scale'], g['tensors']) for g in row['group_lrs']]
    if groups != [(5e-5, 1, 90), (5e-5, 1, 44), (5e-5 * scale, scale, 24)]:
        raise ValueError(f'Preflight rates mismatch: {arm} {groups}')


def steplr_timing(arms):
    """Reuse N1i-4x's stage seconds for an arm whose H200 speeds agree within 10 %."""
    source = OVERPARAM.docs(CODE)
    ref = json.loads((source/'timing.json').read_text())['arms']['mlp_init_4x']
    jobs = json.loads((source/'results.json').read_text())['arms']['mlp_init_4x']['jobs']
    if len(jobs) != 16 or any((j['state'], j['exit']) != ('COMPLETED', '0:0') for j in jobs):
        raise ValueError('Incomplete N1i-4x allocation record')
    measured = sum(j['elapsed_seconds'] for j in jobs) / 3600
    derived = ('train_stage_seconds', 'fid_stage_seconds', 'train_limit_minutes', 'fid_limit_minutes',
               'projected_gpu_hours')
    rows = {}
    for arm, row in arms.items():
        ratios = dict(train=row['steady_step_seconds'] / ref['steady_step_seconds'],
                      fid=row['heun50_batch_seconds'] / ref['heun50_batch_seconds'])
        reused = row['gpu'] == ref['gpu'] and all(abs(r - 1) <= .1 for r in ratios.values())
        rows[arm] = dict(gpu=row['gpu'], speed_ratios=ratios, reused=reused,
                         computed={k: row[k] for k in derived})
        if reused:
            row.update({k: ref[k] for k in derived}, stage_seconds_source='N1i-4x')
    return dict(source=str((source/'timing.json').relative_to(CODE)), reference_gpu=ref['gpu'],
                reference_steady_step_seconds=ref['steady_step_seconds'],
                reference_heun50_batch_seconds=ref['heun50_batch_seconds'], tolerance=.1, arms=rows,
                n1i_4x_allocations=dict(file=str((source/'results.json').relative_to(CODE)), jobs=len(jobs),
                                        epochs='20-160', gpu_hours=measured),
                projected_gpu_hours=measured * len(arms), cap_gpu_hours=STEPLR_CAP_GPU_HOURS)


def labels(study):
    if study.name == 'steplr':
        return {'mlp_init_3x': 'N1i-3x', 'mlp_init_12x': 'N1i-12x'}
    if study.name == 'k14x':
        return {'isru_d_4x': 'K1-4x'}
    if study.name == 'lrcontrols':
        return {'swiglu_4x': 'S4', 'linear_shell_4x': 'R1-4x'}
    if study.name == 'overparam':
        return {'mlp_init': 'N1i', 'mlp_init_2x': 'N1i-2x', 'mlp_init_4x': 'N1i-4x', 'swiglu_linear': 'N2'}
    if study.name == 'n1':
        return {'mlp': 'N1'}
    if study.name in TWIN_CONTRASTS:
        arm, = study.arms
        return {arm: TWIN_CONTRASTS[study.name][1]}
    if study.name == 'gate':
        return {'swiglu_ode2': 'G2', 'swiglu_exp': 'Gexp'}
    return WIDTH_LABELS


def screen_decision(arm, fids, ref):
    required = (100,) if arm == 'swiglu_linear' else (80, 100)
    if not all(e in fids for e in required):
        return 'pending'
    limit = -MARGIN if arm == 'swiglu_linear' else MARGIN
    return 'continue' if all(fids[e]['fid'] - ref[e] <= limit for e in required) else 'stop'


def status(study):
    ledger = ledger_jobs(study)
    hashes = launch_eval_hashes(CODE, ledger['source_commit'], study.name)
    runs = run_files(study, ledger['jobs'], full=False)
    ref = references()
    control = TWIN_CONTRASTS[study.name][0] if study.name in TWIN_CONTRASTS else 'K1'
    comparator = ref['K1'] if control == 'K1' else width_reference(control)
    if study.name == 'gate':
        comparator = {}
    term = 'T2' if study.name == 'twin2' else 'X'
    secondary_name, secondary = 'native', ref['baseline']
    if study.name == 'n1':
        term, control, comparator = 'N1', 'R1', r1_reference()
        secondary_name, secondary = 'K1', ref['K1']
    if study.name == 'overparam':
        n1 = {int(r['epoch']): float(r['N1']) for r in control_rows(N1)}
        r1 = r1_reference()
    if study.name in ('lrcontrols', 'k14x'):
        r1 = r1_reference()
        targets = lr_screen_targets(CODE)
        continued = any(j['target'] > 100 for j in ledger['jobs'])
        mlp = mlp_reference_at_screen_and_late(targets[ADDENDUM10_ARMS[study.name]], continued)
    if study.screen_gate_gpu_hours:
        seconds = sum(j.get('elapsed_seconds', 0) for j in ledger['jobs'] if j['state'] != 'PENDING')
        missing = sum(j['state'] == 'UNKNOWN' for j in ledger['jobs'])
        print(f'Slurm screen/continuation allocations so far: {seconds/3600:.3f} GPU-h; unknown jobs: {missing}')
    if study.name == 'steplr':
        controls = steplr_references()
        comparator, secondary = {}, {}
        seconds = sum(j.get('elapsed_seconds', 0) for j in ledger['jobs'] if j['state'] != 'PENDING')
        missing = sum(j['state'] == 'UNKNOWN' for j in ledger['jobs'])
        print(f'Slurm allocations so far: {seconds/3600:.3f} of {STEPLR_CAP_GPU_HOURS} GPU-h; unknown jobs: {missing}')
    failed = []
    for arm, label in labels(study).items():
        jobs = [j for j in ledger['jobs'] if j['arm'] == arm]
        counts = Counter(j['state'] for j in jobs)
        row = runs[arm]
        epoch = max([row['progress'].get('completed_epochs', 0), *(e['epoch'] for e in row['epochs'])])
        target = max(j['target'] for j in jobs)
        if study.name == 'overparam':
            if arm == 'swiglu_linear':
                control, comparator, secondary = 'native', {100: ref['baseline'][100]}, {}
            else:
                control, comparator, secondary_name, secondary = 'R1', r1, 'N1', n1
            term = label
        if study.name == 'k14x':
            term, control, comparator = label, 'K1', k1_reference(ref['K1'])
            secondary_name, secondary = 'R1', r1
        if study.name == 'lrcontrols':
            term = label
            if arm == 'swiglu_4x':
                control, comparator, secondary = 'native', ref['baseline'], {}
            else:
                control, comparator = 'R1', r1
                secondary_name, secondary = 'N1i-4x', mlp
        print(f"{label} {arm}: {epoch}/{target} epochs | " + ', '.join(f'{k}={v}' for k, v in sorted(counts.items())))
        failed.extend(j for j in jobs if j['state'] in FAILURES)
        fids = checked_fids(arm, jobs, row['fid'], hashes)
        if not fids:
            print('  No FID receipts yet.')
        for e, receipt in sorted(fids.items()):
            value = receipt['fid']
            line = f"  epoch {e}: FID {value:.3f} ({receipt['gpu']})"
            if e in comparator:
                line += f" | {term} - {control} {value-comparator[e]:+.3f}"
            if e in secondary:
                separator = ', ' if e in comparator else ' | '
                line += f"{separator}{term} - {secondary_name} {value-secondary[e]:+.3f}"
                if study.name == 'gate' and e == 100:
                    line += ' (continue)' if value-ref['baseline'][e] <= -MARGIN else ' (stop)'
            if study.name == 'k14x' and e in mlp:
                line += f", {label} - N1i-4x {value - mlp[e]:+.3f}"
            if study.name == 'steplr':
                key, name = STEPLR_CONTRASTS[arm]
                line += (f' | {key} = {label} - {name} {value - controls[name][e]:+.3f}'
                         f", {label} - N1i-4x {value - controls['N1i-4x'][e]:+.3f}")
            print(line)
        if study.name == 'steplr' and all(e in fids for e in JUDGED):
            key, name = STEPLR_CONTRASTS[arm]
            delta = {e: fids[e]['fid'] - controls[name][e] for e in JUDGED}
            print(f'  {key} = {label} - {name}: {verdict(delta)}')
        if study.name == 'overparam':
            print('  Epoch-100 screen:', screen_decision(arm, fids, comparator))
        if study.name in ('lrcontrols', 'k14x'):
            decision = lr_screen_decision(fids[100]['fid'], targets[arm]) if 100 in fids else 'pending'
            print('  Epoch-100 screen:', decision)
            if target > 100:
                late = [j for j in jobs if j['target'] > 100]
                used = sum(j.get('elapsed_seconds', 0) for j in late) / 3600
                print(f'  Addendum 10 continuation: {len(late)} jobs, {used:.3f} GPU-h; joint cap 3.5 amended to 5.0')
    for job in failed:
        print(f"{job['state']}: {job['name']} (job {job['job_id']})")
    return 3 if failed else 0


def results(study=ABLATION):
    ledger = ledger_jobs(study)
    commit = ledger['source_commit']
    hashes = launch_eval_hashes(CODE, commit, study.name)
    pending = Counter(j['state'] for j in ledger['jobs'] if (j['state'], j.get('exit')) != ('COMPLETED', '0:0'))
    if pending:
        raise ValueError('Not every job completed with exit 0:0: ' + ', '.join(f'{k}={v}' for k,v in sorted(pending.items())))
    runs = run_files(study, ledger['jobs'], full=True)
    arms = {}
    for arm in study.arms:
        jobs = [j for j in ledger['jobs'] if j['arm'] == arm]
        row = runs[arm]
        fid = checked_fids(arm, jobs, row['fid'], hashes)
        epochs, progress = row['epochs'], row['progress']
        target = max(j['target'] for j in jobs)
        if (sorted(fid) != list(range(20, target + 1, 20)) or [e['epoch'] for e in epochs] != list(range(1, target + 1))
                or any(e['ffn'] != arm for e in epochs)
                or progress.get('status') != 'complete' or progress.get('completed_epochs') != target):
            raise ValueError(f'Incomplete run or FID milestones: {arm}')
        run = next(j['output'] for j in jobs if j['phase'] == 'train')
        params = study.counts[arm]
        if study.name == 'ablation':
            for j in jobs:
                j.pop('account')
            for r in fid.values():
                r.pop('source_sha256')
        elif (row['trainable_params'] + FROZEN_POSITION_PARAMS != params
              or (study.name not in ('gate', 'n1', 'overparam', 'lrcontrols', 'steplr') and row['operators_0000']['size_bytes'] <= 0)):
            raise ValueError(f'Parameter count or initial operator file mismatch: {arm}')
        arms[arm] = dict(run=run, params=params, fid=fid, jobs=jobs, final_epoch=epochs[-1], progress=progress)
        if study.name != 'ablation':
            arms[arm].update(trainable_params=row['trainable_params'], frozen_position_params=FROZEN_POSITION_PARAMS)
            if study.name not in ('gate', 'n1', 'overparam', 'lrcontrols', 'steplr'):
                arms[arm]['operators_0000'] = row['operators_0000']

    ref = references()
    base, k1 = ref['baseline'], ref['K1']
    report = dict(source_commit=commit, plan='refine-logs/EXPERIMENT_PLAN.md',
                  references=dict(file=REF, **ref), arms=arms)
    decision = dict(margin=MARGIN, judged_epochs=list(JUDGED), screen_epoch=100)
    report['decision'] = decision
    table = {e: dict(epoch=e, baseline=base.get(e, ''), K1=k1.get(e, '')) for e in MILESTONES}
    if study.name == 'ablation':
        for e, r in table.items():
            r.update(R1=arms['linear_shell']['fid'][e]['fid'], R4=arms['swiglu_narrow']['fid'][e]['fid'])
        q1 = {e: table[e]['R1'] - k1[e] for e in base}
        a = {e: table[e]['R4'] - base[e] for e in base}
        d = {e: k1[e] - base[e] for e in base}
        decision.update(Q1=dict(contrast='R1 - K1', delta=q1, verdict=verdict(q1)),
                        Q2=dict(contrast='A = R4 - baseline', A=a, D_K1_minus_baseline=d,
                                A_over_D={e: a[e] / d[e] for e in base}, verdict=verdict(a),
                                half_gap_at_160=a[160] >= d[160] / 2))
    else:
        accounts = {j['account'] for j in ledger['jobs']}
        if accounts != {'torch_pr_637_tandon_advanced'}:
            raise ValueError(f'Unexpected {study.name}-study accounts: {accounts}')
        report['account'] = accounts.pop()
        native_key = 'G'
        if study.name in TWIN_CONTRASTS:
            control, _, key, native_key = TWIN_CONTRASTS[study.name]
            parent = width_reference(control)
            report['references'] = dict(file=REF, baseline=base)
            report['references'][control+'_file'] = str((WIDTH.docs(CODE)/'results.csv').relative_to(CODE))
            report['references'][control] = parent
            table = {e: {'epoch': e, 'baseline': base.get(e, ''), control: parent[e]} for e in MILESTONES}
            comparisons = [(key, control, parent)]
        elif study.name == 'n1':
            r1 = r1_reference()
            report['references'] = dict(file=REF, K1=k1, R1=r1,
                                        R1_file=str((ABLATION.docs(CODE)/'results.csv').relative_to(CODE)))
            table = {e: dict(epoch=e, R1=r1[e], K1=k1.get(e, '')) for e in MILESTONES}
            decision.pop('screen_epoch')
            comparisons = [('D', 'R1', r1), ('N1_minus_K1', 'K1', k1)]
        elif study.name in ('lrcontrols', 'k14x'):
            r1 = r1_reference()
            targets = lr_screen_targets(CODE)
            epochs = sorted({e for row in arms.values() for e in row['fid']})
            continued = 160 in epochs
            n1i = mlp_reference_at_screen_and_late(targets[ADDENDUM10_ARMS[study.name]], continued)
            if continued:
                report['addendum10'] = addendum10_evidence(study, arms, base, n1i)
            report['references'] = dict(R1=r1, R1_file=str((ABLATION.docs(CODE)/'results.csv').relative_to(CODE)),
                                        N1i_4x=n1i, N1i_4x_file=str(N1I_4X_REF))
            if continued:
                report['references']['N1i_4x_late_file'] = str((OVERPARAM.docs(CODE)/'results.csv').relative_to(CODE))
            if study.name == 'k14x':
                k1 = k1_reference(k1)
                report['references'].update(K1=k1, K1_screen_file=K1_SCREEN_CSV, K1_late_file=REF)
                table = {e: dict(epoch=e, K1=k1[e], R1=r1[e], N1i_4x=n1i.get(e, '')) for e in epochs}
            else:
                report['references'].update(native=base, native_file=REF)
                table = {e: dict(epoch=e, native=base.get(e, ''), R1=r1[e], N1i_4x=n1i.get(e, '')) for e in epochs}
            comparisons = []
        elif study.name == 'overparam':
            r1 = r1_reference()
            n1 = {int(r['epoch']): float(r['N1']) for r in control_rows(N1)}
            report['references'] = dict(native_file=REF, native=base, R1=r1, N1=n1,
                                        R1_file=str((ABLATION.docs(CODE)/'results.csv').relative_to(CODE)),
                                        N1_file=str((N1.docs(CODE)/'results.csv').relative_to(CODE)))
            all_epochs = sorted({e for row in arms.values() for e in row['fid']})
            table = {e: dict(epoch=e, native=base.get(e, ''), R1=r1[e], N1=n1[e]) for e in all_epochs}
            comparisons = []
        elif study.name == 'steplr':
            controls = steplr_references()
            report['references'] = dict(**controls, files=STEPLR_REFERENCE_FILES)
            table = {e: {'epoch': e, **{name: controls[name][e] for name in controls}} for e in MILESTONES}
            decision.pop('screen_epoch')
            comparisons = []
        elif study.name == 'gate':
            report['references'] = dict(file=REF, baseline=base)
            table = {e: dict(epoch=e, baseline=base.get(e, '')) for e in MILESTONES}
            comparisons = []
        else:
            old = ABLATION.docs(CODE)/'results.csv'
            report['references']['R1_R4_file'] = str(old.relative_to(CODE))
            for r in control_rows(ABLATION):
                table[int(r['epoch'])].update(R1=float(r['R1']), R4=float(r['R4']))
            comparisons = [('I', 'K1', k1)]
        if study.name not in ('n1', 'overparam', 'lrcontrols', 'k14x', 'steplr'):
            comparisons.append((native_key, 'native', base))
        for arm, label in labels(study).items():
            fid = arms[arm]['fid']
            for e in table:
                table[e][label] = fid[e]['fid'] if e in fid else ''
            if study.screen_gate_gpu_hours:
                if study.name in ('lrcontrols', 'k14x'):
                    if study.name == 'k14x':
                        controls = {'K1': k1, 'R1': r1, 'N1i-4x': n1i}
                    else:
                        controls = {'native': base} if arm == 'swiglu_4x' else {'R1': r1, 'N1i-4x': n1i}
                    screen = lr_screen_decision(fid[100]['fid'], targets[arm])
                else:
                    controls = {'native': base} if arm == 'swiglu_linear' else {'R1': r1, 'N1': n1}
                    screen = screen_decision(arm, fid, next(iter(controls.values())))
                entry = dict(screen_at_100=screen)
                for key, reference in controls.items():
                    delta = {e: row['fid'] - reference[e] for e, row in fid.items() if e in reference}
                    entry[key] = dict(delta=delta)
                    if all(e in delta for e in JUDGED):
                        entry[key]['verdict'] = verdict(delta)
                decision[label] = entry
                continue
            contrasts = {}
            if study.name == 'steplr':
                comparisons = [(*STEPLR_CONTRASTS[arm], controls[STEPLR_CONTRASTS[arm][1]]),
                               ('versus_N1i-4x', 'N1i-4x', controls['N1i-4x'])]
            for key, name, control in comparisons:
                delta = {e: table[e][label] - c for e, c in control.items()}
                sign = 'negative' if delta[160] < 0 else 'positive' if delta[160] > 0 else 'zero'
                contrasts[key] = dict(contrast=f'{label} - {name}', delta=delta,
                                      verdict=verdict(delta), sign_at_160=sign)
            if study.name == 'gate':
                contrasts['G']['screen_at_100'] = 'continue' if contrasts['G']['delta'][100] <= -MARGIN else 'stop'
            decision[label] = contrasts

    if 'addendum10' in report:
        jobs = arms[ADDENDUM10_ARMS[study.name]]['jobs']
        for epoch, row in table.items():
            for phase in ('train', 'fid'):
                allocation = next((j for j in jobs if j['target'] == epoch and j['phase'] == phase and epoch in JUDGED), {})
                for key in ('job_id', 'gpu_type', 'gpu_hours'):
                    row[f'{phase}_{key}'] = allocation.get(key, '')

    doc = study.docs(CODE)
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf, fieldnames=list(table[20]))
    writer.writeheader()
    writer.writerows(table.values())
    outputs = {'results.json': (json.dumps(report, indent=2, allow_nan=False) + '\n').encode(),
               'results.csv': buf.getvalue().encode()}
    changed = {name: data for name, data in outputs.items()
               if not (doc/name).is_file() or (doc/name).read_bytes() != data}
    if study.name == 'ablation' and any((doc/name).exists() for name in changed):
        raise ValueError('R1/R4 reproduction differs from published bytes: ' + ', '.join(changed))
    if changed:
        with tempfile.TemporaryDirectory(dir=doc) as stage:
            for name, data in changed.items():
                (Path(stage)/name).write_bytes(data)
            for name in changed:
                (Path(stage)/name).replace(doc/name)
    if study.name == 'ablation':
        print({q: decision[q]['verdict'] for q in ('Q1', 'Q2')}, 'A >= D/2 at 160:', decision['Q2']['half_gap_at_160'])
    else:
        print(f"{study.name}: verified {len(ledger['jobs'])} jobs, {sum(len(r['fid']) for r in arms.values())} FIDs; {doc}/results.{{csv,json}}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','e0','results','status'))
    parser.add_argument('--study', choices=STUDIES, default='ablation')
    args = parser.parse_args()
    study = STUDIES[args.study]
    if args.phase == 'status':
        if study == ABLATION:
            parser.error('status requires a study other than ablation')
        try:
            sys.exit(status(study))
        except ValueError as exc:
            sys.exit(str(exc))
    if args.phase == 'results':
        try:
            results(study)
        except ValueError as exc:
            sys.exit(str(exc))
    else:
        {'preflight': preflight, 'e0': e0}[args.phase](study)
