"""Use the author sampler/PNG writer; cut the uninterrupted E6 stream after generation."""
import argparse
import contextlib
import csv
import hashlib
import math
import os
from pathlib import Path
import tempfile
import time
from functools import partial

import numpy as np
import torch
import torch_fidelity
from torchvision import transforms
from engine_jit import evaluate
from util.crop import center_crop_arr
from util.datasets import ImageOnlyDataset, celeba_train
from bank import bank_sha256
from common import eager_metadata, file_hash, publish, read
from generative import DOC, digest_tensor
from measure import verified
from models import EPOCH, OUT, collapse, replaced


@contextlib.contextmanager
def record_noise_stream(model):
    # The author generate() draws exactly one [256,3,128,128] CUDA tensor.
    # Fork a generator from each actual starting state and verify its ending
    # state against the real call. Hash the entire draw, including batch tails.
    seeds=[]
    original=model.generate
    def generate(labels):
        state=torch.cuda.get_rng_state()
        replica=torch.Generator(device='cuda')
        replica.set_state(state)
        noise=torch.randn(len(labels),3,128,128,device='cuda',generator=replica)
        row=dict(batch=len(seeds),start=digest_tensor(state),noise_sha256=digest_tensor(noise))
        del noise
        out=original(labels)
        end=torch.cuda.get_rng_state()
        if not torch.equal(replica.get_state(),end):
            raise ValueError('Actual sampler advanced the seed stream differently from one native draw')
        row['end']=digest_tensor(end)
        seeds.append(row)
        return out
    model.generate=generate
    try:
        yield seeds
    finally:
        del model.generate


def score(model,args,label,form,blocks):
    ref=read(DOC/'results.json')['fid10k']['1']
    args.num_images=blocks*10000
    args.data_path=os.environ['INSIGHT_DATA']
    torch.backends.cudnn.benchmark=True
    torch.manual_seed(0)
    np.random.seed(0)
    seed_start=digest_tensor(torch.cuda.get_rng_state())
    if seed_start!=ref['cuda_rng_start_sha256']:
        raise ValueError('Seed-0 initial CUDA state differs from the insight FID10k')
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as tmp:
        args.output_dir=tmp
        with record_noise_stream(model) as stream:
            evaluate(model,args,EPOCH[label],batch_size=256,log_writer=None,preloaded_ema=True)
        folder,=(p for p in Path(tmp).iterdir() if p.is_dir())
        if len(list(folder.glob('*.png')))!=args.num_images:
            raise ValueError('Generated PNG count differs from requested stream')
        reference=ImageOnlyDataset(celeba_train(args.data_path,transforms.Compose([
            transforms.Lambda(partial(center_crop_arr,image_size=args.img_size)),transforms.PILToTensor()])))
        scores=[]
        for block in range(blocks):
            first=block*10000
            last=first+10000
            target=Path(tmp)/f'block-{block}'
            target.mkdir()
            png_digest=hashlib.sha256()
            for i in range(first,last):
                img=folder/f'{i:05}.png'
                png_digest.update(bytes.fromhex(file_hash(img)))
                img.rename(target/img.name)
            value=torch_fidelity.calculate_metrics(
                input1=str(target),input2=reference,datasets_root=args.data_path,
                fid_statistics_file=None,cuda=True,batch_size=64,isc=True,fid=True,
                kid=False,prc=False,verbose=False)['frechet_inception_distance']
            if not math.isfinite(value):
                raise ValueError(f'Nonfinite FID: {label} {form} block {block}')
            scores.append(dict(block=block,first=first,stop=last,fid10k=float(value),
                               ordered_png_digest=png_digest.hexdigest()))
            print(label,form,first,last,'FID',value,flush=True)
        if len(stream)!=math.ceil(args.num_images/256) or any(x['end']!=y['start'] for x,y in zip(stream,stream[1:])):
            raise ValueError('Wrong CUDA stream length or discontinuous batches')
    return dict(form=form,seed=0,stream=stream,requested_images=args.num_images,
                cuda_rng_start_sha256=seed_start,scores=scores,reference=ref['reference'])


def prior(label):
    with (DOC/'generative-fid.csv').open() as f:
        matches=[r for r in csv.DictReader(f) if r['model']==label and int(r['outer_steps'])==50]
    return float(matches[0]['fid10k']) if matches else None


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('label',choices=tuple(EPOCH))
    ap.add_argument('phase',choices=('e1','e2','e6'))
    args=ap.parse_args()
    eager_metadata()
    start=time.monotonic()
    label=args.label
    model,cfg,identity=verified(label)
    base=dict(**identity,bank_sha256=bank_sha256(),job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name())
    def run(form,blocks):
        result=score(model,cfg,label,form,blocks)
        receipt=dict(**base,**result,elapsed_s=time.monotonic()-start)
        publish(OUT/f'fid-{label}-{form}.json',receipt)
        return receipt
    if args.phase=='e6':
        orig=run('original',5)
    elif label=='M4' or (OUT/f'fid-{label}-original.json').exists():
        orig=read(OUT/f'fid-{label}-original.json')
        if any(orig[k]!=v for k,v in identity.items()) or orig['gpu']!=base['gpu']:
            raise ValueError('Original FID checkpoint or GPU identity changed')
    else:
        orig=run('original',1)
    before=orig['scores'][0]['fid10k']
    previous=prior(label)
    if previous is not None and abs(before-previous)>.1:
        raise ValueError(f'{label} first block FID {before} differs from archived {previous} by more than 0.1')
    if args.phase=='e6':
        return
    if args.phase=='e2':
        raw=read(OUT/f'e2-{label}.json')
        path=Path(raw['map_path'])
        if file_hash(path)!=raw['map_sha256']:
            raise ValueError('Fitted map hash')
        maps=torch.load(path,map_location='cuda',weights_only=True)
        modules=collapse(model,maps)
    else:
        read(OUT/f'e1-{label}.json')
        modules=collapse(model)
    with replaced(model,modules):
        changed=run('replacement',1)
    if changed['stream']!=orig['stream'][:len(changed['stream'])]:
        raise ValueError('Replacement and original used different CUDA noise')
    delta=changed['scores'][0]['fid10k']-before
    print(label,'paired FID10k difference',delta,flush=True)
    if args.phase=='e1' and abs(delta)>.1:
        raise ValueError(f'{label} E1 FID10k difference {delta} outside the registered 0.1 tolerance')


if __name__=='__main__':
    main()
