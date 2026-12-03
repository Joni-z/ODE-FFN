"""Probe, reproduce K1, then measure the five registered K1-4x EMAs on one GPU."""
import os
import time
from pathlib import Path

import torch

from bank import batches
from common import TIMES, publish, timed
from controls_measure import check_forward, layers, volume_rows
from folds import capture, logdets
from precision import strict_fp32
from runtime import PARENT, flow_inputs, inputs, model_for
from util.celeba_ablation import recipe
from util.midpoint_eval import ema_model

from evidence import EPOCHS, OUT, RUN_RECORD, historical, keyed, read, replay_check, sha


def load_4x(epoch):
    record = read(RUN_RECORD)
    arm = record['arms']['isru_d_4x']
    ref = arm['fid'][str(epoch)]
    run = Path(arm['run'])
    path = run / f'checkpoint-{epoch:04d}.pth'
    digest = sha(path)
    if (str(path), digest, epoch, 0, .9999, 'isru_d_4x') != tuple(
            ref[k] for k in ('checkpoint', 'checkpoint_sha256', 'epoch', 'seed', 'ema', 'arm')):
        raise ValueError(f'Checkpoint receipt mismatch: {path}')
    if (run / 'source-commit.txt').read_text().strip() != record['source_commit']:
        raise ValueError('K1-4x training source differs')
    args = recipe('isru_d_4x')
    model = ema_model(path, epoch, args.ffn, 'cuda', args, single_branch=True).requires_grad_(False)
    return model, dict(model='K1-4x', epoch=epoch, path=str(path), sha256=digest, seed=args.seed,
                       weights='model_ema1', ema=args.ema_decay1, ffn=args.ffn, ode_order=args.ode_order)


def spectrum(layer):
    if layer.orders != 1 or layer.proj.weight.shape != (1200, 1200):
        raise ValueError('Expected a width-1200 first-order dense flow')
    return torch.linalg.svdvals(layer.proj.weight.double(), driver='gesvd')


def scan(model, identity, bank):
    check = check_forward(model, 'K1', bank)
    samples, _ = capture(model, bank)
    tokens = volume_rows(model, 'K1', samples)
    for r in tokens:
        r['step_signs'] = [r['sign']]  # Exactly one Euler step.
    spectra = [dict(block=b, flow=f, singular_values=spectrum(layer).tolist())
               for b, f, layer in layers(model)]
    data = dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
                bank_sha256=PARENT['input_bank']['sha256'], identity=identity, forward=check,
                tokens=tokens, spectra=spectra)
    keyed(data)
    return data


def probe(model, bank, start_wall, load_seconds):
    batch = next(batches(bank, TIMES[0], 32, 32))
    layer = model.net.blocks[0].mlp.ode1
    sample = []
    def take(b, f, mod, y):
        if (b, f) == (0, 1):
            sample.append(y[0, :8].double())
    with flow_inputs(model, take):
        model._forward_sample(*batch)
    def forward():
        return model._forward_sample(*batch)
    def determinant():
        return logdets('K1', sample[0], layer)
    times = {}
    for name, fn in [('forward32', forward), ('determinant8', determinant), ('svd', lambda: spectrum(layer))]:
        fn()
        times[name] = [timed(fn)[1] for _ in range(3)]
    elapsed = time.time() - start_wall
    # Two extra forwards for native checking. Allow 50% timing slack and 15 s of I/O per cell.
    cell = 1.5 * (load_seconds + 322 * max(times['forward32'])
                  + 768 * max(times['determinant8']) + 24 * max(times['svd'])) + 15
    projected = (elapsed + 6 * cell) / 3600
    result = dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(), timings_s=times,
                  load_s=load_seconds, elapsed_s=elapsed, cell_estimate_s=cell,
                  projected_gpu_hours=projected, cap_gpu_hours=1)
    publish(OUT / 'probe.json', result)
    print('Probe', result, flush=True)
    if projected > 1:
        raise ValueError('Projected total exceeds 1 GPU-hour')


@torch.inference_mode()
def main():
    start_wall = int(os.environ['E3B_START'])
    if ('H100' not in torch.cuda.get_device_name() or torch.cuda.device_count() != 1
            or os.environ['SLURM_JOB_ACCOUNT'] != 'torch_pr_637_tandon_advanced'):
        raise ValueError('Unexpected allocation')
    bank = inputs()
    with strict_fp32():
        (model, identity), load_seconds = timed(lambda: model_for('K1', 100))
        probe(model, bank, start_wall, load_seconds)
        started = time.monotonic()
        replay = scan(model, identity, bank)
        reference = historical(100)
        publish(OUT / 'replay-K1-100.json', replay)
        check = replay_check(replay, reference)
        # Use the measured whole-cell runtime as a second check before loading K1-4x.
        cell_s = time.monotonic() - started + load_seconds
        elapsed = time.time() - start_wall
        check.update(full_cell_s=cell_s, elapsed_s=elapsed,
                     projected_gpu_hours=(elapsed + 5 * (cell_s * 1.5 + 15)) / 3600)
        publish(OUT / 'reproduction.json', check)
        print('K1 epoch 100', check, flush=True)
        if check['projected_gpu_hours'] > 1:
            raise ValueError('Revised projection exceeds 1 GPU-hour')
        del model
        reference_keys = keyed(reference).keys()
        for epoch in EPOCHS:
            model, identity = load_4x(epoch)
            result = scan(model, identity, bank)
            if keyed(result).keys() != reference_keys:
                raise ValueError('E3b token positions differ from E3')
            publish(OUT / f'K1-4x-{epoch}.json', result)
            print('K1-4x', epoch, 'complete', flush=True)
            del model, result


if __name__ == '__main__':
    main()
