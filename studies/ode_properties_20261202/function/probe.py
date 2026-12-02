"""Time the project sampler and check all native forwards before any replacement."""
import os
import statistics
import time
import torch
from bank import bank_sha256, batches, load_bank
from common import TIMES, eager_metadata, publish, read, timed
from generative import DOC
from models import EPOCH, OUT, archived_activation, checkpoint_check, collapse, load, replaced, velocity_errors
from precision import strict_fp32


@torch.inference_mode()
def main():
    eager_metadata()
    torch.backends.cudnn.benchmark=True
    start=time.monotonic()
    bank=load_bank()
    if bank_sha256() != read(DOC/'results.json')['input_bank']['sha256']:
        raise ValueError('Part B bank identity failed')
    meta=dict(job=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(), bank_sha256=bank_sha256())
    for label in EPOCH:
        model,args,identity=load(label)
        direct=checkpoint_check(model,label,bank)
        archived=archived_activation(model,label,bank)
        publish(OUT/f'identity-{label}.json',dict(**meta,**identity,forward=direct,archived=archived))
        print('PASS',label,direct,'archived maximum relative difference',archived['max_relative_difference'],flush=True)
        del model
    measures={}
    sample=next(batches(bank,TIMES[0],32,32))
    labels=torch.zeros(256,dtype=torch.long,device='cuda')
    z=bank['noise'][:256].cuda()*.5
    t=torch.full((256,1,1,1),.5,device='cuda')
    for label in EPOCH:
        model,_,_=load(label)
        mods=collapse(model) if label!='native' else None
        timing={}
        for kind in (['original','collapsed'] if mods else ['original']):
            import contextlib
            with replaced(model,mods) if kind=='collapsed' else contextlib.nullcontext():
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    model._heun_step(z,t,t+.02,labels)
                    timing[kind]=[timed(lambda:model._heun_step(z,t,t+.02,labels))[1] for _ in range(3)]
        if label in ('R1','T','T2'):
            for prec in ('fp32','bf16'):
                diff,base=velocity_errors(model,mods,sample,prec)
                maximum=(diff/base).sqrt().max().item()
                print(label,prec,'probe max rel L2',maximum, flush=True)
                timing[prec+'_max']=maximum
                if prec=='fp32' and maximum >= 1e-4:
                    raise ValueError(f'{label} collapsed velocity exceeds 1e-4 in strict FP32: {maximum}')
        if label in ('K1','M4'):
            # Time full-sized per-flow FP64 sufficient-statistic accumulation.
            from controls_measure import observe
            grams={}
            def accumulate(b,f,layer,y,out):
                x=y.flatten(0,1).double()
                yout=out.flatten(0,1).double()
                if (b,f) not in grams:
                    grams[b,f]=[x.new_zeros(1200,1200),x.new_zeros(1200,1200)]
                g,h=grams[b,f]
                g.addmm_(x.T,x)
                h.addmm_(x.T,yout)
            with strict_fp32(), observe(model,accumulate):
                model._forward_sample(*sample)
                timing['fit_batch_seconds']=[timed(lambda:model._forward_sample(*sample))[1] for _ in range(3)]
            del grams
        measures[label]=timing
        print(label,timing,flush=True)
        del model,mods
    publish(OUT/'probe.json',dict(**meta,timings=measures,elapsed_s=time.monotonic()-start))


if __name__=='__main__':
    main()
