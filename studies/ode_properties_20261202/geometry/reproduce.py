"""Recompute Amendment 3 token rows and compare all 24,576 positions."""
import sys
import time

import torch

from common import timed
from controls_measure import check_forward
from precision import strict_fp32
from folds import measure, reproduce
from runtime import OUT, PARENT, REPLAYS, inputs, model_for, read, save


@torch.inference_mode()
def main(label, epoch):
    if (label, epoch) not in REPLAYS or read(OUT/'budget.json')['projected_hours'] > 8:
        raise ValueError('Unregistered replay or over budget')
    start = time.monotonic()
    bank = inputs()
    with strict_fp32():
        model, identity = model_for(label, epoch)
        forward = check_forward(model, label, bank)
        if dict(identity=identity, forward=forward) != PARENT['controls']['probe']['checks'][f'{label}-{epoch}']:
            raise ValueError('Historical setup or native forward mismatch')
        result, seconds = timed(lambda:measure(model, bank, label, epoch, identity))
        comparison = reproduce(label, epoch, result)
    save(f'e3-{label}-{epoch}', identity=identity, reproduction=comparison, field_seconds=seconds,
         elapsed_s=time.monotonic()-start, **result)
    print(label, epoch, comparison, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
