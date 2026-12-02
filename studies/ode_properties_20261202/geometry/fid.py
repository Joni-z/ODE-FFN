"""FID10k of the four inference interventions using the Part 2 evaluator."""
import argparse

import torch

from common import eager_metadata
from generative import fid, load
from gate import open_gate
from measurements import intervene
from runtime import PARENT, save


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('label', choices=['K1','M4'])
    parser.add_argument('arm', choices=['remove','only'])
    cli = parser.parse_args()
    open_gate()
    eager_metadata()
    model, args, identity = load(cli.label)
    original = PARENT['part2']['fid_receipts'][cli.label]['50']
    if identity != original['identity'] or torch.cuda.get_device_name() != original['gpu']:
        raise ValueError('Original FID checkpoint or GPU mismatch')
    intervene(model, cli.arm)
    result = fid(model, args, 50)
    for key in ('seed','images','outer_steps','batch','precision','compiled','reference','sampler','cuda_rng_start_sha256'):
        if result[key] != original[key]:
            raise ValueError(f'FID pairing mismatch for {key}')
    save(f'fid-{cli.label}-{cli.arm}', identity=identity, mode=cli.arm, original=original, **result)


if __name__ == '__main__':
    main()
