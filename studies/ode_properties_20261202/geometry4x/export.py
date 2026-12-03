"""Build paired K1/K1-4x rows, using the original E3 raw records for K1."""
import csv
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path

from evidence import E3, EPOCHS, FLOWS, OUT, ROOT, RUN_RECORD, historical, keyed, read, sha

METRICS = ('folded_tokens', 'folded_flows', 'norm', 'h_norm', 'median_norm', 'largest_norm')
FIELDS = ['scope', 'epoch', 'block', 'flow', 'tokens']
FIELDS += [f'{arm}_{metric}' for metric in METRICS for arm in ('k1', 'k14x')]


def totals(raw, prefix):
    tokens = keyed(raw)
    counts = Counter(k[:2] for k, r in tokens.items() if r['sign'] < 0)
    if prefix == 'k1':
        norms = {(r['block'], r['flow']): r['spectral_norm'] for r in raw['norms']}
    else:
        norms = {(r['block'], r['flow']): max(r['singular_values']) for r in raw['spectra']}
    if set(norms) != FLOWS:
        raise ValueError('Expected one norm per call site')
    rows = {k: {'folded_tokens': counts[k], 'norm': norms[k], 'h_norm': 1.0 * norms[k]}
            for k in FLOWS}
    rows['epoch'] = dict(folded_tokens=sum(counts.values()), folded_flows=len(counts),
                         median_norm=statistics.median(norms.values()), largest_norm=max(norms.values()))
    return {key: {f'{prefix}_{k}': v for k, v in values.items()} for key, values in rows.items()}


def main():
    target = OUT / 'curated'
    target.mkdir(exist_ok=True)
    e3 = read(E3)
    rows, hashes, checkpoints = [], {}, []
    probe = read(OUT / 'probe.json')
    job = probe['job']
    for epoch in EPOCHS:
        reference = historical(epoch)
        new_path = OUT / f'K1-4x-{epoch}.json'
        measured = read(new_path)
        if (measured['job'], measured['bank_sha256']) != (job, e3['bank_sha256']):
            raise ValueError(f'Unexpected job or bank at epoch {epoch}')
        for source, raw in [(Path(e3['raw_path']) / f'e3-K1-{epoch}.json', reference), (new_path, measured)]:
            hashes[str(source)] = sha(source)
            checkpoints.append(raw['identity'])
        old = totals(reference, 'k1')
        new = totals(measured, 'k14x')
        for b, f in sorted(FLOWS):
            rows.append(dict(scope='flow', epoch=epoch, block=b, flow=f, tokens=256,
                             **old[b, f], **new[b, f]))
        rows.append(dict(scope='epoch', epoch=epoch, tokens=6144, **old['epoch'], **new['epoch']))
    table = target / 'geometry-k14x.csv'
    with table.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for name in ('probe.json', 'reproduction.json', 'replay-K1-100.json'):
        hashes[str(OUT / name)] = sha(OUT / name)
    line = subprocess.check_output(
        ['sacct', '-XnP', '-j', job, '-o', 'JobIDRaw,Account,State,ExitCode,ElapsedRaw,AllocTRES'],
        text=True).strip()
    actual_id, account, state, code, seconds, resources = line.split('|')
    if ((actual_id, account, state, code) != (job, 'torch_pr_637_tandon_advanced', 'COMPLETED', '0:0')
            or 'gres/gpu=1' not in resources.split(',') or int(seconds) > 3600):
        raise ValueError(f'Unexpected accounting: {line}')
    source_files = sorted((ROOT / 'studies/ode_properties_20261202/geometry4x').glob('*.py'))
    source_files.append(ROOT / 'studies/ode_properties_20261202/geometry4x/job.sh')
    metadata = dict(base_commit=(OUT / 'base-commit.txt').read_text().strip(), raw_directory=str(OUT),
                    raw_sha256=hashes, source_sha256={str(p.relative_to(ROOT)): sha(p) for p in source_files},
                    input_sha256={str(p.relative_to(ROOT)): sha(p) for p in (E3, E3.with_suffix('.csv'), RUN_RECORD)},
                    bank_sha256=e3['bank_sha256'], token_seed=e3['token_seed'], h=1,
                    sampling={k: e3['sampling'][k] for k in ('bank_images', 'times', 'tokens_per_flow',
                                                              'bank_forward', 'jacobians')},
                    operator_weights='model_ema1', ema_decay=0.9999, norm_method='FP64 dense SVD (gesvd)',
                    csv_sha256=sha(table), rows=len(rows), checkpoints=checkpoints,
                    probe=probe, reproduction=read(OUT / 'reproduction.json'), gpu=probe['gpu'],
                    slurm=dict(job_id=job, account=account, state=state, exit_code=code,
                               elapsed_seconds=int(seconds), allocated=resources),
                    gpu_hours=int(seconds)/3600)
    (target / 'geometry-k14x.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')
    print(f'Exported {len(rows)} paired rows; {job}: {seconds} GPU seconds')


if __name__ == '__main__':
    main()
