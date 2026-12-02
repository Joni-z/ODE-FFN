"""Time representative existing K1/M4 inputs before releasing measurement cells."""
import time

import torch

from bank import batches
from common import TIMES, timed
from controls_measure import check_forward
from precision import strict_fp32
from folds import logdets
from order import errors
from runtime import PARENT, flow_inputs, inputs, model_for, save


@torch.inference_mode()
def main():
    started = time.monotonic()
    bank = inputs()
    timings = {}
    with strict_fp32():
        for label in ('K1', 'M4'):
            model, identity = model_for(label, 160)
            check = check_forward(model, label, bank)
            if dict(identity=identity, forward=check) != PARENT['controls']['probe']['checks'][f'{label}-160']:
                raise ValueError(f'{label} forward identity differs from Amendment 3')
            batch = next(batches(bank, TIMES[0], 32, 32))
            samples = {}
            def sample(b, f, layer, y):
                if b in (0, 4) and f == 1:
                    samples[b] = y.double()
            with flow_inputs(model, sample):
                model._forward_sample(*batch)
            forward = [timed(lambda:model._forward_sample(*batch))[1] for _ in range(3)]
            layer = model.net.blocks[0].mlp.ode1
            y = samples[0][0, :8]
            logdets(label, y, layer)
            jac = [timed(lambda:logdets(label, y, layer))[1] for _ in range(3)]
            order = {}
            if label == 'K1':
                for b, real in samples.items():
                    w = model.net.blocks[b].mlp.ode1.proj.weight.double()
                    errors(real, w)
                    order[str(real.shape[1])] = [timed(lambda:errors(real,w))[1] for _ in range(2)]
            timings[label] = dict(forward32=forward, determinant8=jac, order32=order)
            print(label, timings[label], flush=True)
            del model
    save('probe', elapsed_s=time.monotonic()-started, timings=timings)


if __name__ == '__main__':
    main()
