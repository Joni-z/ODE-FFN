"""FID10k with the historical single-branch Heun50 evaluation and reference."""
import contextlib
import hashlib
import os
import math
import tempfile
import sys
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from engine_jit import evaluate
from common import eager_metadata, OPS,load_model,cfg,publish,solver,timed


@torch.inference_mode()
def main(k,pilot):
    runtime=eager_metadata()
    start=time.monotonic()
    model, identity=load_model('K1',160)
    args=cfg('K1')
    args.num_images=10000
    args.data_path=os.environ.get('INSIGHT_DATA',args.data_path)
    torch.backends.cudnn.benchmark=True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_digest=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest()
    out=OPS/'raw'
    out.mkdir(exist_ok=True)
    with contextlib.ExitStack() as stack:
        if k!=1:
            stack.enter_context(solver(model,'euler',k))
        if pilot:
            labels=torch.zeros(args.gen_bsz,dtype=torch.long,device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                _,cold=timed(lambda:model.generate(labels))
                _,warm=timed(lambda:model.generate(labels))
                if k==1:
                    z=torch.randn(8,3,128,128,device='cuda')
                    t=torch.full((8,1,1,1),.5,device='cuda')
                    ref=model._forward_sample(z,t,labels[:8])
                    with solver(model,'euler',1):
                        replay=model._forward_sample(z,t,labels[:8])
                    if not torch.equal(replay,ref):
                        raise ValueError(f'Uncompiled K=1 velocity differs: {(ref-replay).abs().max().item()}')
            score=dict(cold_batch_s=cold,warm_batch_s=warm,uncompiled_k1_bitwise=True if k==1 else None)
        else:
            args.output_dir=stack.enter_context(tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')))
            with SummaryWriter(args.output_dir) as writer:
                value=evaluate(model,args,160,batch_size=args.gen_bsz,log_writer=writer,preloaded_ema=True)
            if not math.isfinite(value):
                raise ValueError('Nonfinite FID10k')
            score=dict(fid10k=value)
    publish(out/f'{"pilot-" if pilot else ""}FID-{k}.json',dict(model='K1',epoch=160,steps=k,
            identity=identity,cuda_rng_start_sha256=rng_digest,seed=args.seed,images=10000,batch=args.gen_bsz,sampler='single-branch Heun50',
            reference='official CelebA train split, deterministic 128px center crop',**score,
            gpu=torch.cuda.get_device_name(),elapsed_s=time.monotonic()-start,**runtime,job=os.environ['SLURM_JOB_ID']))


if __name__=='__main__':
    main(int(sys.argv[1]),'pilot' in sys.argv)
