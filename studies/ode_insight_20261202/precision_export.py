"""Submit the two calibrated control jobs or export their results against accepted Part C."""
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2]
OPS = Path('/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202')
DEST = OPS/'round4'
ACCOUNT = 'torch_pr_637_tandon_advanced'
MODELS = ('K1', 'W3')
METHODS = (('euler', 1), ('euler', 2), ('euler', 4), ('euler', 8), ('rk4', 8), ('bf16_native', 1))
TIMES = ('0.1', '0.3', '0.5', '0.7', '0.9')
STUDY = 'studies/ode_insight_20261202/'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def denominator_gap(measured, accepted, gpu, location):
    require(math.isfinite(accepted) and accepted > 0 and math.isfinite(measured) and measured > 0,
            f'Invalid BF16 squared norm at {location}')
    rel = abs(measured - accepted) / accepted
    limit = 0.0 if 'A100' in gpu.upper() else 1e-2
    require(rel <= limit, f'{location}, {gpu}: BF16 denominator difference {rel:.17g} exceeds {limit}')
    return rel


def job_records(ids):
    fields = ('job', 'state', 'exit', 'seconds', 'node', 'account', 'allocation')
    raw = subprocess.check_output(['sacct', '-X', '-n', '-P', '-j', ','.join(ids),
                                   '-o', 'JobIDRaw,State,ExitCode,ElapsedRaw,NodeList,Account,AllocTRES'], text=True)
    return {d['job']: d for line in raw.splitlines() if line.strip()
            for d in [dict(zip(fields, line.strip().split('|'), strict=True))]}


def submit():
    pilot = read(DEST/'pilot.json')
    require(pilot['job'] == (DEST/'pilot.job').read_text().strip(), 'Pilot ID')
    start = job_records([pilot['job']])[pilot['job']]
    require(start['state'] == 'COMPLETED' and start['exit'] == '0:0', 'Pilot must finish successfully')
    overhead = int(start['seconds']) - sum(sum(c['batch_seconds']) for c in pilot['cells'].values())
    for model in MODELS:
        cell = pilot['cells'][model]
        require(len(cell['batch_seconds']) == 3 and cell['batch'] == 32, 'Three-batch pilot required')
        seconds = overhead + max(cell['batch_seconds'][1:]) * 320
        slow_card_seconds = 1.6 * seconds
        minutes = math.ceil(1.5 * slow_card_seconds / 60)
        cmd = ['sbatch', '--parsable', '--constraint=a100|h100|h200|l40s|rtx6000|b200', f'--time={minutes}',
               f'--job-name=in4-C-{model}', f'--output={DEST}/%x-%j.out',
               STUDY+'job.sh', 'precision', model]
        with (DEST/f'{model}.job.json').open('x') as file:
            job = subprocess.check_output(cmd, cwd=SRC, env={**os.environ, 'SBATCH_ACCOUNT': ACCOUNT},
                                          text=True).strip()
            json.dump(dict(job=job, a100_projected_seconds=seconds, projected_seconds=slow_card_seconds, slow_card_factor=1.6, minutes=minutes, command=cmd), file, indent=2)
        print(model, job, minutes, 'minutes')


def export():
    old = OPS/'curated'
    manifest = read(old/'results.json')
    csv_path = old/'consistency.csv'
    require(sha(csv_path) == manifest['table_sha256'][csv_path.name], 'BF16 table digest')
    with csv_path.open() as file:
        bf = {(r['model'], r['t'], r['method'], int(r['steps']), r['output'], r['block']): r
              for r in csv.DictReader(file) if r['output'] != 'FID10k'}
    pilot = read(DEST/'pilot.json')
    launches = {m: read(DEST/f'{m}.job.json') for m in MODELS}
    ids = [pilot['job'], *(r['job'] for r in launches.values())]
    jobs = job_records(ids)
    require(set(jobs) == set(ids) and all(j['state']=='COMPLETED' and j['exit']=='0:0' and
            j['account']==ACCOUNT and 'gres/gpu=1' in j['allocation'] for j in jobs.values()), 'Slurm accounting')
    ids_by_model = {r['model']: r for r in manifest['checkpoints'] if r['epoch']==160}
    cancelled = {}
    for path in sorted(DEST.glob('*.cancelled-*.job.json')):
        entry = read(path)
        jid = entry['job']
        state = job_records([jid])[jid]
        require(state['state'].startswith('CANCELLED') and state['seconds']=='0', f'Cancelled ledger {jid}')
        cancelled[jid] = dict(ledger=str(path), ledger_sha256=sha(path), submission=entry, accounting=state,
                              reason='Pending A100-only allocation replaced to allow six GPU types')
    rows, runtimes, denominator_checks = [], {}, {}
    for model in MODELS:
        rec = read(DEST/f'C-{model}.json')
        require(rec['identity'] == ids_by_model[model] and rec['job'] == launches[model]['job'], 'EMA / job')
        require(rec['bank_sha256'] == manifest['input_bank']['sha256'] and rec['images'] == 2048
                and rec['batch']==32 and rec['batches']==320, 'Fixed inputs')
        require(all(rec[k] is False for k in ('compiled','fp32_matmul_tf32','fp32_cudnn_tf32','fp32_autocast'))
                and rec['bf16_autocast']=='cuda-bfloat16', 'Backend')
        runtimes[model] = {k:v for k,v in rec.items() if k not in ('rows','batch_seconds')}
        accepted_path = OPS/'raw'/f'C-{model}.json'
        require(sha(accepted_path)==manifest['raw_receipt_sha256'][accepted_path.name],
                'Accepted BF16 receipt digest')
        reference = read(accepted_path)
        require('A100' in reference['gpu'].upper() and reference['identity']==rec['identity'] and
                reference['bank_sha256']==rec['bank_sha256'], 'Accepted Part C reference')
        limit = 0.0 if 'A100' in rec['gpu'].upper() else 1e-2
        summary = dict(accepted_bf16_gpu=reference['gpu'], control_gpu=rec['gpu'],
                       accepted_job=reference['job'], control_job=rec['job'],
                       tolerance=limit, compared=0, max_relative_difference=-1.)
        cells = {(str(r['t']), r['method'], r['steps'], r['block']): r for r in rec['rows']}
        require(len(cells)==len(rec['rows'])==5*6*13, 'Control grid')
        for method, k in METHODS:
            for block in [*range(12), None]:
                block_id = '' if block is None else str(block)
                output = 'velocity' if block is None else 'FFN'
                samples = [cells[t,method,k,block] for t in TIMES]
                pooled = {key: sum(r[key] for r in samples) for key in (
                    'base_squared_sum','difference_squared_sum','bf16_base_squared_sum')}
                pooled['max_abs'] = max(r['max_abs'] for r in samples)
                for t, r in zip((*TIMES, 'pooled'), [*samples, pooled], strict=True):
                    control = method=='bf16_native'
                    accepted = bf[model,t,'euler' if control else method,k,output,block_id]
                    ref_energy = float(accepted['base_squared_sum'])
                    gap = denominator_gap(r['bf16_base_squared_sum'], ref_energy, rec['gpu'], (model,t,output,block))
                    if control:
                        if t != 'pooled':
                            require(r['bf16_denominator_relative_difference']==gap,'Measurement / export difference')
                        summary['compared'] += 1
                        if gap > summary['max_relative_difference']:
                            summary.update(max_relative_difference=gap, location=dict(t=t,output=output,block=block))
                    require(r.get('output',output)==output, 'Output identity')
                    norm, err = r['base_squared_sum'], r['difference_squared_sum']
                    rel = math.sqrt(err / norm)
                    require(all(map(math.isfinite,(rel,norm,err,r['max_abs']))), 'Nonfinite comparison')
                    if method=='euler' and k==1:
                        require(err==r['max_abs']==0, 'FP32 K=1 exactness')
                    rows.append(dict(model=model, epoch=160, checkpoint_sha256=rec['identity']['sha256'],
                        t=t, method=method, steps=k, output=output, block=block_id,
                        accepted_bf16_gpu=reference['gpu'], control_gpu=rec['gpu'], control_job=rec['job'],
                        accepted_bf16_base_squared_sum=ref_energy, bf16_denominator_relative_difference=gap,
                        comparison='precision_only' if control else 'solver',
                        bf16_relative_l2='' if control else accepted['relative_l2'],
                        fp32_relative_l2='' if control else rel, bf16_vs_fp32_relative_l2=rel if control else '',
                        fp32_base_squared_sum=norm, difference_squared_sum=err, max_abs=r['max_abs'],
                        bf16_base_squared_sum=r['bf16_base_squared_sum']))
        require(summary['compared']==78, 'Expected 65 time/output denominators and 13 pooled')
        denominator_checks[model] = summary
    with (DEST/'consistency-fp32.csv').open('x', newline='') as file:
        writer=csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    source = manifest['source_sha256']
    verifier = STUDY+'verify_export.py'
    previous_verifier = source[verifier]
    source.update({STUDY+name:sha(SRC/STUDY/name) for name in ('precision.py','precision_export.py','verify_export.py')})
    manifest['table_sha256']['consistency-fp32.csv'] = sha(DEST/'consistency-fp32.csv')
    manifest['counts']['consistency_fp32'] = len(rows)
    manifest['precision_control'] = dict(parent_manifest_sha256=sha(old/'results.json'),
        round3_verifier_sha256=previous_verifier, raw_workspace=str(DEST), models=runtimes, jobs=jobs,
        launches=launches, cancelled=cancelled, denominator_checks=denominator_checks,
        denominator_check='abs(replayed BF16 squared norm - accepted BF16 squared norm) / accepted BF16 squared norm',
        pilot_source_sha256={p.name:sha(p) for p in sorted((DEST/'a100-pilot-source').glob('*.py'))},
        compute_import_sha256=sha(DEST/'payload-precision_export.py'), raw_sha256={p.name:sha(p) for p in (DEST/'pilot.json',*(DEST/f'C-{m}.json' for m in MODELS))},
        denominator='FP32 native for FP32 solver and BF16-vs-FP32 native comparisons; BF16 native for accepted BF16 solver values',
        images=2048, times=list(map(float,TIMES)), pooled='ratio of pooled L2 norms')
    with (DEST/'results.json').open('x') as file:
        json.dump(manifest,file,indent=2,allow_nan=False)
        file.write('\n')
    print(f'PASS {len(rows)} comparisons, BF16 denominator checks passed, both FP32 one-step models exact')


if __name__=='__main__':
    {'submit': submit, 'collect': export}[sys.argv[1]]()
