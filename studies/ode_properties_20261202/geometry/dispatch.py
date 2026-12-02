"""Plan and submit disjoint stages. Run on the login node with Python 3."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

OUT = Path('/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/geometry')
SCRIPT = OUT/'src/studies/ode_properties_20261202/geometry/job.sh'
ACCOUNT = 'torch_pr_637_tandon_advanced'
REPLAYS = [(name, epoch) for name in ('K1', 'M4') for epoch in (0, 160)]


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with path.open('x') as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write('\n')


def budget():
    p = read(OUT/'probe.json')
    probe_job = (OUT/'probe.job').read_text().strip()
    if probe_job != p['job'] or 'H100' not in p['gpu']:
        raise ValueError('Unexpected probe job or GPU')
    acct = subprocess.check_output(['sacct','-XnP','-j',probe_job,'-o','State,ElapsedRaw,Account'], text=True).strip().split('|')
    if acct[0] != 'COMPLETED' or acct[2] != ACCOUNT:
        raise ValueError(f'Probe job not complete: {acct}')
    probe_s = int(acct[1])
    t = p['timings']
    hist = read(OUT/'src/docs/report4/ode-insight/results.json')['part2']['budget']['estimates']
    # Dense K1 and M4 were timed on this H100. Scale conservatively for the
    # wider W1 and W2 captures; W2 determinant work uses rank 192.
    fields = {l:max(t[l]['forward32'])*320 for l in t}
    fields['W1'] = 1.7*fields['K1']
    fields['W2'] = 1.7*fields['K1']
    dets = {l:max(t[l]['determinant8'])*24*32 for l in t}
    dets['W1'] = dets['K1']*(1536/1200)**3
    dets['W2'] = dets['K1']
    startup = max(15., probe_s - sum(3*max(v) for v in t['K1']['order32'].values()))
    estimates = {}
    for l in fields:
        estimates['e3-'+l] = startup + 1.2*fields[l] + dets[l]
    for l in t:
        estimates['e4-'+l] = startup + 2*(2.4*fields[l]+dets[l])
        estimates['fid-'+l] = hist[f'fid-{l}-50']['seconds']
    o = t['K1']['order32']
    # Eight 32-image batches at each of five times, eight early and sixteen late flow calls.
    integration = 40*(8*max(o['64'])+16*max(o['96']))
    estimates['e5'] = startup+integration+max(fields.values())/8
    total = probe_s + sum(9*estimates['e3-'+l] for l in fields)
    total += sum(estimates['e4-'+l] + 2*estimates['fid-'+l] for l in t) + 4*estimates['e5']
    result = dict(gpu=p['gpu'], probe_job=probe_job, probe_seconds=probe_s, fields=fields, dets=dets,
                  fixed_seconds_per_cell=startup, estimates=estimates, projected_hours=total/3600, cap_hours=8)
    write(OUT/'budget.json', result)
    print(json.dumps(result), flush=True)


def start(stage):
    b = read(OUT/'budget.json')
    if b['projected_hours'] > 8:
        raise ValueError('Stop: projected total exceeds 8 GPU-hours')
    est = b['estimates']
    if stage != 'replay':
        for l,e in REPLAYS:
            r = read(OUT/f'e3-{l}-{e}.json')['reproduction']
            if r['tokens'] != 6144 or r['sign_mismatches'] or r['max_abs_log_error'] > 1e-8:
                raise ValueError('Historical reproduction incomplete')
    jobs = []
    if stage == 'replay':
        for l,e in REPLAYS:
            jobs.append((f'replay-{l}-{e}', est['e3-'+l], ['reproduce', l, e]))
    elif stage == 'main':
        for l in ('K1','M4','W1','W2'):
            epochs = [e for e in range(0,161,20) if (l,e) not in REPLAYS]
            for i in range(0,len(epochs),3):
                group = epochs[i:i+3]
                jobs.append((f'e3-{l}-from{group[0]}', len(group)*est['e3-'+l], ['measurements','e3',l,*group]))
        for l in ('K1','M4'):
            jobs.append((f'e4-{l}',est['e4-'+l],['measurements','e4',l,160]))
            for e in (0,160):
                jobs.append((f'e5-{l}-{e}',est['e5'],['measurements','e5',l,e]))
            for arm in ('remove','only'):
                jobs.append((f'fid-{l}-{arm}', est['fid-'+l],['fid',l,arm]))
    for name, seconds, args in jobs:
        path = OUT/f'{name}.job.json'
        if path.exists():
            continue
        cmd=['sbatch','--parsable',f'--time={max(4,math.ceil(1.5*seconds/60))}',f'--job-name=geo-{name}',
             f'--output={OUT}/%x-%j.out',str(SCRIPT),*map(str,args)]
        job = subprocess.check_output(cmd, env={**os.environ, 'SBATCH_ACCOUNT':ACCOUNT}, text=True).strip()
        write(path, dict(job=job, command=cmd, estimate_seconds=seconds))
        print(name, job, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['budget','replay','main'])
    stage = parser.parse_args().stage
    budget() if stage == 'budget' else start(stage)
