"""Project all seven cells from the probe and cap the sum of the allocations."""
import argparse
import json
import math
import os
import subprocess
from pathlib import Path

from precision_export import ACCOUNT, OPS, job_records, read

OUT = OPS / 'controls'
SRC = OUT / 'src'
WRAPPER = 'studies/ode_insight_20261202/controls_job.sh'


def save(path, data):
    with path.open('x') as fd:
        json.dump(data, fd, indent=2, allow_nan=False)
        fd.write('\n')


def plan():
    pilot = read(OUT / 'probe.json')
    job = (OUT / 'probe.job').read_text().strip()
    rec = job_records([job])[job]
    if pilot['job'] != job or rec['account'] != ACCOUNT or (rec['state'], rec['exit']) != ('COMPLETED', '0:0'):
        raise ValueError(f'Incomplete probe: {rec}')
    # Fixed overhead per cell includes Python startup, hashing and loading, identity,
    # NPZ/JSON writes and shutdown. Use at least the entire probe wall time.
    overhead = max(45, int(rec['seconds']))
    seconds = {}
    for name, sample in pilot['timings'].items():
        label, _ = name.split('-')
        calls = 24 if label == 'R1' else 24 * 256 // sample['jacobian_batch']
        jac = max(sample['jacobian_batch_seconds'], default=0.0)
        seconds[name] = overhead + 320 * max(sample['field_batch_seconds']) + calls * jac
    probe_seconds = int(rec['seconds'])
    projected = (probe_seconds + sum(seconds.values())) / 3600
    budget = dict(probe=rec, gpu=pilot['gpu'], fixed_seconds_per_cell=overhead, projected_seconds=seconds,
                  projected_hours=projected, cap_hours=2)
    if projected <= 2:
        # Leave some queue runtime margin but never request over two hours in aggregate.
        remaining = (7200 - probe_seconds) // 60
        factor = min(1.5, (remaining - len(seconds)) * 60 / sum(seconds.values()))
        if factor < 1:
            raise ValueError('Rounded-up time limits do not fit the two-hour cap')
        minutes = {k: math.ceil(factor * s / 60) for k, s in seconds.items()}
        assert sum(minutes.values()) <= remaining
        budget['minutes'] = minutes
    save(OUT / 'budget.json', budget)
    print(json.dumps(budget, indent=2))


def launch():
    budget = read(OUT / 'budget.json')
    if budget['projected_hours'] > 2 or 60 * sum(budget['minutes'].values()) + int(budget['probe']['seconds']) > 7200:
        raise RuntimeError('GPU-hour gate exceeded')
    feature = 'h100' if 'H100' in budget['gpu'] else 'a100'
    if feature.upper() not in budget['gpu']:
        raise ValueError('Expected the measured A100 or H100 type')
    for name, minutes in budget['minutes'].items():
        ledger = OUT / (name + '.job.json')
        if ledger.exists():
            continue
        label, epoch = name.split('-')
        cmd = ['sbatch', '--parsable', '--constraint=' + feature, '--time=' + str(minutes),
               '--job-name=ins3-' + name, '--output=' + str(OUT / '%x-%j.out'), WRAPPER, 'cell', label, epoch]
        with ledger.open('x') as fd:
            job = subprocess.check_output(cmd, cwd=SRC, env={**os.environ, 'SBATCH_ACCOUNT': ACCOUNT}, text=True).strip()
            json.dump(dict(job=job, cmd=cmd), fd, indent=2)
        print(name, job, minutes, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['plan', 'launch'])
    if parser.parse_args().phase == 'plan':
        plan()
    else:
        launch()
