"""Part C precision control. The denominator for every comparison is FP32 native."""
import contextlib
import math
import os
import sys
import time

import torch
from bank import bank_sha256, batches, load_bank
from common import OPS, TIMES, eager_metadata, load_model, publish, read, solver
from consistency import outputs
from precision_export import denominator_gap

MODES = (('euler', 1), ('euler', 2), ('euler', 4), ('euler', 8), ('rk4', 8))
CONTROL = ('bf16_native', 1)
DEST = OPS / 'round4'


@contextlib.contextmanager
def strict_fp32():
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    old = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32 = cudnn.allow_tf32 = False
        with torch.autocast('cuda', enabled=False):
            if torch.is_autocast_enabled('cuda') or torch.get_float32_matmul_precision() != 'highest':
                raise RuntimeError('Strict FP32 was not enabled')
            yield
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = old


def accumulate(stats, ref64, prediction):
    for i, (ref, actual) in enumerate(zip(ref64, prediction, strict=True)):
        diff = actual.double() - ref
        stats[i, 0] += diff.square().sum()
        stats[i, 1] = torch.maximum(stats[i, 1], diff.abs().amax())


def measure_time(model, bank, t, count):
    methods = (*MODES, CONTROL)
    base = torch.zeros(13, dtype=torch.float64, device='cuda')
    bf16_base = torch.zeros_like(base)
    diff = base.new_zeros(len(methods), 13, 2)
    durations = []
    for z, ts, labels in batches(bank, t, count=count, batch=32):
        tick = time.monotonic()
        with strict_fp32():
            native = outputs(model, z, ts, labels)
            if any(x.dtype != torch.float32 for x in native):
                raise ValueError('Expected FP32 FFN outputs and velocity')
            ref64 = [x.double() for x in native]
            base += torch.stack([x.square().sum() for x in ref64])
            for i, (method, k) in enumerate(MODES):
                with solver(model, method, k):
                    pred = outputs(model, z, ts, labels)
                if any(x.dtype != torch.float32 for x in pred):
                    raise ValueError('Solver output dtype differs from FP32')
                accumulate(diff[i], ref64, pred)
                if k == 1 and diff[i, :, 1].amax().item() != 0:
                    raise ValueError(f'FP32 K=1 differs from stored model at t={t}')
        # Restore the round-3 backend defaults for this single BF16 reference forward.
        with torch.autocast('cuda', dtype=torch.bfloat16):
            bf16 = outputs(model, z, ts, labels)
        accumulate(diff[-1], ref64, bf16)
        bf16_base += torch.stack([x.double().square().sum() for x in bf16])
        torch.cuda.synchronize()
        durations.append(time.monotonic() - tick)
    rows = []
    for (method, k), stats in zip(methods, diff.tolist()):
        for i, ((err, peak), norm, bf_norm) in enumerate(zip(stats, base.tolist(), bf16_base.tolist())):
            if not (norm > 0 and math.isfinite(norm) and math.isfinite(err) and math.isfinite(peak)):
                raise ValueError('Undefined output norm or difference')
            rows.append(dict(t=t, method=method, steps=k, output='velocity' if i==12 else 'FFN',
                             block=None if i==12 else i, base_squared_sum=norm,
                             difference_squared_sum=err, max_abs=peak, bf16_base_squared_sum=bf_norm))
    return rows, durations


@torch.inference_mode()
def measure(label, bank, pilot):
    start = time.monotonic()
    model, identity = load_model(label, 160)
    old = read(OPS / 'raw' / f'C-{label}.json')
    if identity != old['identity'] or bank_sha256() != old['bank_sha256']:
        raise ValueError('Model or inputs differ from accepted Part C')
    if any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError('Expected FP32 checkpoint parameters')
    old_energy = {(r['t'], r['block']): r['base_squared_sum'] for r in old['rows'] if r['steps'] == 1}
    count = 96 if pilot else 2048
    rows, durations = [], []
    for t in TIMES[:1] if pilot else TIMES:
        chunk, seconds = measure_time(model, bank, t, count)
        if not pilot:
            for r in chunk:
                if r['method'] == 'bf16_native':
                    r['bf16_denominator_relative_difference'] = denominator_gap(
                        r['bf16_base_squared_sum'], old_energy[t, r['block']], torch.cuda.get_device_name(),
                        (label, t, r['block']))
        rows.extend(chunk)
        durations.extend(seconds)
        print(label, t, count, 'images in', round(sum(seconds), 3), 'seconds', flush=True)
    return dict(model=label, epoch=160, identity=identity, bank_sha256=bank_sha256(),
                images=count, rows=rows, batch=32, batches=len(durations),
                batch_seconds=durations, elapsed_s=time.monotonic()-start)


def main(arg):
    eager_metadata()
    if os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1':
        raise RuntimeError('Environment forces TF32 GEMMs')
    bank = load_bank()
    runtime = dict(compiled=False, fp32_autocast=False, fp32_matmul_tf32=False, fp32_cudnn_tf32=False,
                   bf16_autocast='cuda-bfloat16', bf16_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                   bf16_cudnn_tf32=torch.backends.cudnn.allow_tf32, gpu=torch.cuda.get_device_name(),
                   torch_version=str(torch.__version__), job=os.environ['SLURM_JOB_ID'])
    if arg == 'pilot':
        cells = {}
        for label in ('K1', 'W3'):
            cell = measure(label, bank, True)
            cell.pop('rows')
            cells[label] = cell
        publish(DEST/'pilot.json', dict(**runtime, cells=cells))
    elif arg in ('K1', 'W3'):
        publish(DEST/f'C-{arg}.json', dict(**runtime, **measure(arg, bank, False)))
    else:
        raise ValueError(arg)


if __name__ == '__main__':
    main(sys.argv[1])
