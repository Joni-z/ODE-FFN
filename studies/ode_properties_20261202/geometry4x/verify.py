"""Verify the curated table directly against per-token signs and per-flow spectra."""
import argparse
import csv
import math
from pathlib import Path

from evidence import E3, EPOCHS, FLOWS, OUT, ROOT, RUN_RECORD, historical, keyed, read, replay_check, sha


def require(condition, info):
    if not condition:
        raise ValueError(info)


def check_spectra(raw):
    rows = raw['spectra']
    norms = {}
    for r in rows:
        values = r['singular_values']
        require(len(values) == 1200 and all(math.isfinite(v) and v >= 0 for v in values),
                'Invalid singular spectrum')
        require(all(v >= w for v, w in zip(values, values[1:])), 'Unsorted singular spectrum')
        norms[r['block'], r['flow']] = values[0]
    require(len(rows) == 24 and norms.keys() == FLOWS, 'Invalid spectrum keys')
    return norms


def verify(curated):
    manifest = read(curated / 'geometry-k14x.json')
    table = curated / 'geometry-k14x.csv'
    require(sha(table) == manifest['csv_sha256'], 'CSV digest')
    for key in ('source_sha256', 'input_sha256', 'raw_sha256'):
        for path, digest in manifest[key].items():
            require(sha(ROOT / path) == digest, path)
    e3 = read(E3)
    arm = read(RUN_RECORD)['arms']['isru_d_4x']
    expected_raw = {str(OUT / name) for name in ('probe.json', 'replay-K1-100.json', 'reproduction.json')}
    expected_raw.update(str(OUT / f'K1-4x-{e}.json') for e in EPOCHS)
    expected_raw.update(str(Path(e3['raw_path']) / f'e3-K1-{e}.json') for e in EPOCHS)
    require(manifest['raw_sha256'].keys() == expected_raw, 'Incomplete raw evidence')
    probe = read(OUT / 'probe.json')
    replay = read(OUT / 'replay-K1-100.json')
    ref100 = historical(100)
    check = replay_check(replay, ref100)
    proof = read(OUT / 'reproduction.json')
    require(all(proof[k] == v for k, v in check.items()), 'Reproduction receipt')
    require(probe == manifest['probe'] and proof == manifest['reproduction'], 'Gate receipts')
    per_cell = 1.5 * (probe['load_s'] + sum(n * max(probe['timings_s'][name]) for n, name in
                     [(322, 'forward32'), (768, 'determinant8'), (24, 'svd')])) + 15
    require(math.isclose(per_cell, probe['cell_estimate_s'], rel_tol=1e-14), 'Probe cell projection')
    require(math.isclose(probe['projected_gpu_hours'], (probe['elapsed_s'] + 6 * per_cell) / 3600)
            and math.isclose(proof['projected_gpu_hours'], (proof['elapsed_s'] + 5*(1.5*proof['full_cell_s']+15))/3600)
            and max(probe['projected_gpu_hours'], proof['projected_gpu_hours']) <= probe['cap_gpu_hours'] == 1,
            'One GPU-hour budget')
    job = manifest['slurm']
    require(job['job_id'] == probe['job'] == replay['job'] and job['elapsed_seconds']/3600 == manifest['gpu_hours']
            and job['elapsed_seconds'] <= 3600 and job['exit_code'] == '0:0' and job['state'] == 'COMPLETED'
            and job['account'] == 'torch_pr_637_tandon_advanced' and 'gres/gpu=1' in job['allocated'].split(','),
            'Slurm allocation')
    replay_norms = check_spectra(replay)
    norm_gap = max(abs(replay_norms[r['block'], r['flow']] - r['spectral_norm']) for r in ref100['norms'])
    require(norm_gap <= 1e-8, 'K1 replay spectral norms differ from E3')
    require(manifest['h'] == 1 and manifest['operator_weights'] == 'model_ema1'
            and manifest['ema_decay'] == .9999 and manifest['bank_sha256'] == e3['bank_sha256']
            and manifest['token_seed'] == e3['token_seed']
            and all(e3['sampling'][k] == v for k, v in manifest['sampling'].items()), 'E3 conventions')
    columns = {'scope', 'epoch', 'block', 'flow', 'tokens'}
    flow_fields = {'folded_tokens', 'norm', 'h_norm'}
    epoch_fields = {'folded_tokens', 'folded_flows', 'median_norm', 'largest_norm'}
    columns.update(f'{arm}_{k}' for arm in ('k1', 'k14x') for k in flow_fields | epoch_fields)
    with table.open() as stream:
        reader = csv.DictReader(stream)
        require(set(reader.fieldnames) == columns and len(reader.fieldnames) == len(columns), 'CSV columns')
        ordered = list(reader)
    rows = {(int(r['epoch']), r['block'], r['flow']): r for r in ordered}
    require(len(rows) == len(ordered) == manifest['rows'] == 125, 'CSV coverage')
    with E3.with_suffix('.csv').open() as stream:
        original = {(int(r['epoch']), r['block'], r['flow']): r for r in csv.DictReader(stream)
                    if r['experiment'] == 'E3' and r['model'] == 'K1' and r['scope'] in ('model', 'flow')}
    checkpoints = []
    for epoch in EPOCHS:
        ref = historical(epoch)
        new = read(OUT / f'K1-4x-{epoch}.json')
        receipt = arm['fid'][str(epoch)]
        identity = new['identity']
        require(identity == dict(model='K1-4x', epoch=epoch, seed=0, path=receipt['checkpoint'],
                                 sha256=receipt['checkpoint_sha256'], weights='model_ema1', ema=.9999,
                                 ffn='isru_d_4x', ode_order=1), 'K1-4x checkpoint')
        require(new['job'] == job['job_id'] and new['gpu'] == probe['gpu'] == replay['gpu'] == manifest['gpu']
                and new['bank_sha256'] == e3['bank_sha256'], 'K1-4x inputs')
        checkpoints.extend([ref['identity'], identity])
        tokens = keyed(new)
        require(tokens.keys() == keyed(ref).keys() == keyed(ref100).keys(), 'E3 paired positions')
        for prefix, raw in [('k1', ref), ('k14x', new)]:
            norms = (check_spectra(raw) if prefix == 'k14x' else
                     {(r['block'], r['flow']): r['spectral_norm'] for r in raw['norms']})
            folded = [r for r in raw['tokens'] if r['step_signs'][0] == -1]
            for b, f in sorted(FLOWS):
                key = epoch, str(b), str(f)
                row = rows[key]
                count = sum((r['block'], r['flow']) == (b, f) for r in folded)
                require(row['scope'] == 'flow' and int(row['tokens']) == 256, key)
                require(int(row[f'{prefix}_folded_tokens']) == count and
                        float(row[f'{prefix}_norm']) == norms[b, f] == float(row[f'{prefix}_h_norm']), key)
                require(not count or norms[b, f] >= 1, ('P3', key))
                require(all(row[f'{prefix}_{k}'] == '' for k in epoch_fields - flow_fields), key)
                if prefix == 'k1':
                    require(norms[b, f] == float(original[key]['norm']) and
                            count == int(original[key]['negative_step_tokens']), ('original E3', key))
            values = sorted(norms.values())
            key = epoch, '', ''
            row = rows[key]
            flows = len({(r['block'], r['flow']) for r in folded})
            require(row['scope'] == 'epoch' and int(row['tokens']) == len(raw['tokens']) == 6144, key)
            require(int(row[f'{prefix}_folded_flows']) == flows and
                    int(row[f'{prefix}_folded_tokens']) == len(folded) and
                    float(row[f'{prefix}_median_norm']) == (values[11] + values[12])/2 and
                    float(row[f'{prefix}_largest_norm']) == values[-1], key)
            require(all(row[f'{prefix}_{k}'] == '' for k in flow_fields - epoch_fields), key)
            if prefix == 'k1':
                require(flows == int(original[key]['negative_step_flows'])
                        and len(folded) == int(original[key]['negative_step_tokens']), ('original E3', key))
    require(manifest['checkpoints'] == checkpoints, 'Checkpoint manifest')
    print(f"PASS K1 replay: {check['tokens']} token keys, {check['folded_flows']} folded flows, "
          f"{check['folded_tokens']} folded tokens, {check['sign_mismatches']} sign mismatches, "
          f"max logdet error {check['max_abs_logdet_error']:.3g}, max norm error {norm_gap:.3g}")
    print('PASS 125 paired CSV rows, 61440 historical and measured token signs, '
          '240 flow norms, 10 epoch summaries and both budget checks')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--curated', type=Path, default=OUT / 'curated')
    verify(parser.parse_args().curated)
