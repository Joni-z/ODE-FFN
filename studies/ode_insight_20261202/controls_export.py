"""Export the registered controls and their reading inputs, without classifying results."""
import csv
import json
import math
import statistics
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from precision_export import ACCOUNT, OPS, job_records, read, sha

OUT = OPS / 'controls'
SRC = Path(__file__).resolve().parents[2]
DOC = SRC / 'docs/report4/ode-insight'
TARGET = OUT / 'curated'
STUDY = 'studies/ode_insight_20261202/'
FILES = ('control_maps.py', 'controls_measure.py', 'controls_queue.py', 'controls_job.sh',
         'controls_export.py', 'verify_export.py')
FIELDS = ('control', 'model', 'input_epoch', 'p_epoch', 'metric', 'scope', 'block', 'flow', 't', 'image', 'token',
          'n', 'difference_sq', 'base_sq', 'middle_low', 'middle_high', 'sign', 'token_count', 'negative_count', 'negative_fraction', 'value')


def cell_table(label, epoch, raw):
    rows = []
    def add(control, metric, scope, value, p_epoch=epoch, **extra):
        rows.append(dict(control=control, model=label, input_epoch=epoch, p_epoch=p_epoch,
                         metric=metric, scope=scope, value=value, **extra))

    groups = defaultdict(list)
    for r in raw['solver_rows']:
        d = dict(r)
        metric = d.pop('metric')
        value = math.sqrt(d['difference_sq'] / d['base_sq'])
        add(1, metric, 'time', value, n=2048 * (64 if d['block'] < 4 else 96), **d)
        groups[d['p_epoch'], metric, d['block'], d['flow']].append(r)
    for (op_epoch, metric, b, f), parts in groups.items():
        err, base = (math.fsum(p[k] for p in parts) for k in ('difference_sq', 'base_sq'))
        add(1, metric, 'flow', math.sqrt(err/base), p_epoch=op_epoch, block=b, flow=f,
            difference_sq=err, base_sq=base, n=5*2048*(64 if b < 4 else 96))

    if raw['activity_files']:
        metric = 'displacement' if label == 'M4' else 'update_size'
        with ExitStack() as stack:
            files = [stack.enter_context(np.load(OUT / r['file'])) for r in raw['activity_files']]
            for b in range(12):
                for f in (1, 2):
                    data = np.concatenate([z[f'b{b}f{f}'] for z in files])
                    if not np.isfinite(data).all():
                        raise ValueError('Undefined activity ratio')
                    k = len(data) // 2
                    data.partition([k-1,k])
                    lo, hi = map(float, data[k-1:k+1])
                    add(2, metric, 'flow', (lo+hi)/2, block=b, flow=f, n=len(data), middle_low=lo, middle_high=hi)

    logs = defaultdict(list)
    for r in raw['volume_rows']:
        v = r['logabs']
        key = (r['block'], r['flow'])
        logs[key].append((v, r['sign']))
        add(3, 'logabsdet', 'token', v, **{k:s for k,s in r.items() if k != 'logabs'})
    for (b, f), items in logs.items():
        negative = sum(sign < 0 for _, sign in items)
        add(3, 'logabsdet', 'flow', statistics.median(x for x,_ in items), block=b, flow=f, n=len(items),
            token_count=len(items), negative_count=negative, negative_fraction=negative/len(items))

    aggregate = defaultdict(list)
    for r in rows:
        if r['scope'] == 'flow':
            aggregate[r['control'], r['p_epoch'], r['metric']].append(r)
    for (control, op_epoch, metric), flows in aggregate.items():
        extra = {}
        if control == 3:
            total = sum(r['n'] for r in flows)
            negative = sum(r['negative_count'] for r in flows)
            extra = dict(token_count=total, negative_count=negative, negative_fraction=negative/total)
        add(control, metric, 'model', statistics.median(r['value'] for r in flows), p_epoch=op_epoch, n=len(flows), **extra)
    return rows


def main():
    parent = read(DOC / 'results.json')
    pilot, budget = (read(OUT / n) for n in ('probe.json', 'budget.json'))
    ledger = {n: read(OUT / (n + '.job.json')) for n in pilot['checks']}
    jobs = job_records([pilot['job'], *(v['job'] for v in ledger.values())])
    if len(jobs) != 8 or any(r['state'] != 'COMPLETED' or r['exit'] != '0:0' or r['account'] != ACCOUNT
                             or 'gres/gpu=1' not in r['allocation'] for r in jobs.values()):
        raise ValueError(f'Incomplete allocations: {jobs}')
    rows = []
    raw_sha = {n: sha(OUT/n) for n in ('registration.md','probe.json','budget.json')}
    for name, check in pilot['checks'].items():
        label, ep = name.split('-')
        path = OUT / (name+'.json')
        rec = read(path)
        assert rec['job'] == ledger[name]['job'] and rec['gpu'] == pilot['gpu']
        assert all(rec[k] == v for k,v in check.items()) and rec['bank_sha256'] == parent['input_bank']['sha256']
        assert all(rec[k] is False for k in ('compiled','autocast','matmul_tf32','cudnn_tf32'))
        raw_sha[path.name] = sha(path)
        for item in rec['activity_files']:
            digest = sha(OUT / item['file'])
            assert digest == item['sha256']
            raw_sha[item['file']] = digest
        rows.extend(cell_table(label, int(ep), rec))
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        staged = Path(tmp) / 'curated'
        staged.mkdir()
        path = staged / 'controls.csv'
        with path.open('x', newline='') as fd:
            writer = csv.DictWriter(fd, fieldnames=FIELDS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        parent['table_sha256'][path.name] = sha(path)
        old_verifier = parent['source_sha256'][STUDY+'verify_export.py']
        for name in FILES:
            parent['source_sha256'][STUDY+name] = sha(SRC/STUDY/name)
        parent['controls'] = dict(parent_manifest_sha256=sha(DOC/'results.json'), parent_verifier_sha256=old_verifier,
            registered_protocol_sha256=sha(OUT/'registration.md'), clarification_commit='ff453bdc01afe8dc277741924118049617f87bcf',
            amendment3_sha256=sha(DOC/'protocol.md'), raw_directory=str(OUT), raw_sha256=raw_sha, row_count=len(rows),
            bank_sha256=pilot['bank_sha256'], images=2048, batch=32, times=parent['config']['times'], tokens_per_flow=256,
            token_selection_seed=20261202, probe=pilot, budget=budget, jobs=jobs, ledger=ledger,
            actual_gpu_hours=sum(int(r['seconds']) for r in jobs.values())/3600,
            reading_inputs=[{k:r[k] for k in ('control','model','input_epoch','p_epoch','metric','value')}
                            for r in rows if r['scope']=='model'])
        with (staged/'results.json').open('x') as fd:
            json.dump(parent, fd, indent=2, allow_nan=False)
            fd.write('\n')
        if TARGET.exists():
            for name in ('controls.csv', 'results.json'):
                if sha(TARGET/name) != sha(staged/name):
                    raise FileExistsError(f'Existing export differs: {TARGET/name}')
        else:
            staged.rename(TARGET)
    print('Exported', len(rows), 'rows to', TARGET)


if __name__ == '__main__':
    main()
