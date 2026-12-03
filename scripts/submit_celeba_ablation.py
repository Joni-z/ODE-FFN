"""Print the selected study's schedule; submit only when --submit is explicit and M0 passed."""
import argparse
import fcntl
import json
import math
import subprocess
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from util.ablation_proof import eval_hashes, source_hashes, validate_gate_probe, validate_screen_cost, validate_preflight_losses
from util.celeba_ablation import ABLATION, COUNTS, RUNS, STUDIES, lr_screen_targets, lr_screen_decision


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=CODE, text=True).strip()


def validate(study=ABLATION):
    doc = study.docs(CODE)
    if git('rev-parse','--show-toplevel') != str(CODE) or git('status','--porcelain'):
        raise ValueError('Submission requires a clean committed checkout')
    ready, e0, times = (read(doc / name) for name in ('readiness.json','E0.json','timing.json'))
    hashes = source_hashes(CODE, study.name)
    for path in [*hashes, *(str((doc / name).relative_to(CODE)) for name in ('readiness.json','E0.json','timing.json'))]:
        git('ls-files','--error-unmatch','--',path)
    if (ready['status'] != 'PASS' or ready['cpu']['status'] != 'PASS'
            or ready['cpu']['source_sha256'] != hashes or set(ready['cuda']) != set(study.counts)):
        raise ValueError('CPU/CUDA readiness missing or source changed')
    for arm, count in study.counts.items():
        proof = ready['cuda'][arm]
        if proof['status'] != 'PASS' or proof['source_sha256'] != hashes or proof['params'] != count:
            raise ValueError(f'CUDA readiness mismatch for {arm}')
        if study.name == 'gate':
            validate_gate_probe(proof)
        if study.screen_gate_gpu_hours:
            validate_preflight_losses(proof)
        if not 0 < times['arms'][arm]['projected_gpu_hours'] <= 15:
            raise ValueError(f'Timing outside budget for {arm}')
    if study.screen_gate_gpu_hours:
        validate_screen_cost(times, study.arms, study.screen_gate_gpu_hours)
    if e0['status'] != 'PASS':
        raise ValueError('E0 has not passed')
    for arm, ref in [('swiglu',24.304),('isru_d',27.789)]:
        row = e0['arms'][arm]
        if (row['source_sha256'] != eval_hashes(CODE, study.name) or row['num_images'] != 50000 or
                row['epoch'] != 160 or not abs(row['fid']-ref) <= .3):
            raise ValueError(f'E0 mismatch for {arm}')
    return git('rev-parse','HEAD'), times


def schedule(study=ABLATION, continue_arm=None):
    if continue_arm is not None and (not study.screen_gate_gpu_hours or continue_arm not in study.arms):
        raise ValueError('Continuation requires one registered screen arm')
    start = 120 if continue_arm else 20
    end = 100 if study.screen_gate_gpu_hours and not continue_arm else 160
    for arm in ([continue_arm] if continue_arm else study.arms):
        run = RUNS / study.run_name(arm)
        previous = f'{arm}-train-100' if continue_arm else None
        for epoch in range(start, end + 1, 20):
            train = f'{arm}-train-{epoch}'
            yield train, previous, arm, 'train', epoch, run
            yield f'{arm}-fid-{epoch}', train, arm, 'fid', epoch, run/'fid'/f'epoch-{epoch:04d}'
            previous = train


def continuation_dependency(job, run):
    """Slurm purges finished jobs, making their afterok dependencies invalid."""
    query = subprocess.run(['scontrol', 'show', 'job', job], capture_output=True, text=True)
    if query.returncode == 0:
        return job
    if 'invalid job id' not in (query.stdout + query.stderr).lower():
        query.check_returncode()
    row = subprocess.check_output(['sacct', '-X', '-nP', '-j', job, '-o', 'JobID,State,ExitCode'],
                                  text=True).strip().split('|')
    if row != [job, 'COMPLETED', '0:0']:
        raise ValueError(f'Purged parent lacks successful accounting: {row}')
    for name in ('checkpoint-0100.pth', 'checkpoint-last.pth'):
        if not (run / name).is_file():
            raise FileNotFoundError(run / name)
    return None


def submit(study, continue_arm=None):
    commit, timing = validate(study)
    ops = study.ops / 'training'
    ops.mkdir(parents=True, exist_ok=True)
    path = ops/'launch.json'
    with (ops/'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = read(path) if path.exists() else dict(source_commit=commit,jobs=[])
        if record['source_commit'] != commit or record.get('pending_submission'):
            raise ValueError('Resolve outstanding submission or source mismatch before continuing')
        ids = {j['name']:j['job_id'] for j in record['jobs']}
        jobs = list(schedule(study, continue_arm))
        if continue_arm:
            run = RUNS / study.run_name(continue_arm)
            if not all(name in ids for name, *_ in schedule(study)):
                raise ValueError('Continuation needs the original complete screen ledger')
            for epoch in ((100,) if study.name in ('lrcontrols', 'k14x') else (80, 100)):
                receipt = read(run/'fid'/f'epoch-{epoch:04d}'/'fid.json')
                if (receipt['arm'] != continue_arm or receipt['epoch'] != epoch or
                        receipt['job_id'] != ids[f'{continue_arm}-fid-{epoch}'] or not math.isfinite(receipt['fid'])):
                    raise ValueError(f'Invalid screen receipt for {continue_arm} epoch {epoch}')
            if study.name in ('lrcontrols', 'k14x'):
                target = lr_screen_targets(CODE)[continue_arm]
                if lr_screen_decision(receipt['fid'], target) != 'continue':
                    raise ValueError(f'{continue_arm} did not pass the epoch-100 screen')
        for arm in dict.fromkeys(row[2] for row in jobs):
            run = RUNS / study.run_name(arm)
            stamp = run/'source-commit.txt'
            if run.exists():
                if not stamp.is_file() or stamp.read_text().strip()!=commit:
                    raise ValueError(f'Existing run has different provenance: {run}')
            else:
                run.mkdir()
                stamp.write_text(commit+'\n')
        for name, dependency, arm, phase, epoch, output in jobs:
            if name in ids:
                continue
            seconds = timing['arms'][arm][f'{phase}_stage_seconds']
            minutes = math.ceil(1.5 * seconds / 60)
            if minutes < 1:
                raise ValueError('Invalid time limit')
            cmd = ['sbatch','--parsable','--kill-on-invalid-dep=yes',f'--time={minutes}',
                   f'--job-name={name}',f'--export=ALL,ODE_FFN_CODE={CODE},ODE_FFN_COMMIT={commit}']
            afterok = ids[dependency] if dependency else None
            if continue_arm and phase == 'train' and epoch == 120:
                afterok = continuation_dependency(afterok, RUNS / study.run_name(arm))
            if afterok:
                cmd.append('--dependency=afterok:' + afterok)
            cmd.extend([str(study.wrapper(CODE)),phase,arm,str(epoch)])
            record['pending_submission'] = dict(name=name, command=cmd)
            save(path,record)
            job = subprocess.check_output(cmd,text=True).strip().split(';')[0]
            if not job.isdigit():
                raise RuntimeError(f'Invalid sbatch response: {job}')
            ids[name] = job
            record['jobs'].append(dict(name=name,job_id=job,arm=arm,phase=phase,target=epoch,output=str(output),
                                       afterok=afterok,time_minutes=minutes,command=cmd))
            del record['pending_submission']
            save(path,record)
        monitor = [sys.executable, str(CODE/'scripts/monitor_slurm.py'), '--launch',str(path)]
        pid = record.get('monitor_pid')
        try:
            alive = pid and str(path) in subprocess.check_output(['ps','-p',str(pid),'-o','args='],text=True)
        except subprocess.CalledProcessError:
            alive = False
        if not alive:
            with (ops/'monitor.log').open('a') as log:
                proc = subprocess.Popen(monitor,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            record['monitor_pid'] = proc.pid
            save(path,record)
    print(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--submit', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    parser.add_argument('--study', choices=STUDIES, default='ablation')
    parser.add_argument('--continue-arm', metavar='ARM',
                        help='Add epochs 120/140/160 for this screened arm only')
    args = parser.parse_args()
    study = STUDIES[args.study]
    if args.continue_arm and (not study.screen_gate_gpu_hours or args.continue_arm not in study.arms):
        parser.error('--continue-arm requires a screened arm in the selected study')
    if args.submit:
        submit(study, args.continue_arm)
    else:
        jobs = list(schedule(study, args.continue_arm))
        for name, dependency, arm, phase, epoch, output in jobs:
            print(f'{name}  afterok={dependency or "none"}  output={output}')
        n = len(jobs) // 2
        print(f'{n} training allocations, {n} FID50k allocations; dry run')
