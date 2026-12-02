"""E3 scan, E4 interventions and E5 pooled-error inputs."""
import argparse
import copy
import time

import torch

from controls_measure import layers
from precision import strict_fp32
from folds import measure as measure_geometry
from gate import open_gate
from order import measure as measure_order
from runtime import REPLAYS, inputs, model_for, norms, save


def intervene(model, mode):
    if mode not in ('remove', 'only'):
        raise ValueError('Unsupported intervention')
    for _, _, layer in layers(model):
        p = layer.proj.weight
        diagonal = p.diagonal()
        if mode == 'remove':
            diagonal.zero_()
        else:
            p.copy_(diagonal.diag())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['e3','e4','e5'])
    parser.add_argument('label', choices=['K1','M4','W1','W2'])
    parser.add_argument('epochs', type=int, nargs='+', choices=range(0,161,20))
    args = parser.parse_args()
    open_gate()
    bank = inputs()
    with strict_fp32():
        for epoch in args.epochs:
            start = time.monotonic()
            label = args.label
            model, identity = model_for(label, epoch)
            if args.mode == 'e3':
                if (label, epoch) in REPLAYS:
                    raise ValueError('Replay cells are already measured')
                result = measure_geometry(model, bank, label, epoch, identity, check_full=(label, epoch)==('W2',160))
                save(f'e3-{label}-{epoch}', identity=identity, elapsed_s=time.monotonic()-start, **result)
            elif args.mode == 'e4' and (label, epoch) in REPLAYS and epoch == 160:
                for arm in ('remove','only'):
                    copy_model = copy.deepcopy(model)
                    intervene(copy_model, arm)
                    for (_,_,native), (_,_,changed) in zip(layers(model), layers(copy_model), strict=True):
                        p, new = native.proj.weight, changed.proj.weight
                        diag = p.diagonal().diag()
                        if not torch.equal(new, diag if arm=='only' else p-diag):
                            raise ValueError('Inference intervention differs from prescription')
                    result = measure_geometry(copy_model, bank, label, epoch, identity, reference=model)
                    save(f'e4-{label}-{arm}', identity=identity, mode=arm, elapsed_s=time.monotonic()-start, **result)
                    del copy_model
            elif args.mode == 'e5' and (label, epoch) in REPLAYS:
                result = measure_order(model, bank)
                spectral = norms(label, epoch, identity)
                save(f'e5-{label}-{epoch}', identity=identity, rows=result, elapsed_s=time.monotonic()-start,
                     norms=[dict(block=b, flow=f, spectral_norm=n) for (b,f),n in sorted(spectral.items())])
            else:
                raise ValueError('Unregistered cell')
            del model
            print('Complete', args.mode, label, epoch, flush=True)


if __name__ == '__main__':
    main()
