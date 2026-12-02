"""One probe, then registered Part 2 measurement cells. Inference only."""
import argparse
import os
import time

import numpy as np
import torch

from bank import batches, bank_sha256, load_bank
from common import TIMES, eager_metadata, publish, read, timed
from consistency import outputs
from generative import BATCH, DOC, MODELS, OUT, OUTER, digest_tensor, fid, initial_samples, load, record, trajectory
from m4_paths import hidden_arrays, hidden_time, observed, roundtrip, select_tokens
from operators import operator, statistics
from util.midpoint_eval import file_hash


def write_npz(path, data):
    with path.open('xb') as f:
        np.savez(f,**data)
    return file_hash(path)


@torch.inference_mode()
def hidden_exact(model,bank):
    z,t,labels=next(batches(bank,TIMES[0],32,32))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        expected=outputs(model,z,t,labels)
        def check(b,f,mod,y,half,ends):
            if not torch.equal(ends[-1],mod.solve(y)):
                raise ValueError(f'M4 flow does not reproduce block {b} flow {f}')
        with observed(model,check):
            measured=outputs(model,z,t,labels)
    if any(not torch.equal(x,y) for x,y in zip(expected,measured,strict=True)):
        raise ValueError('Instrumented M4 FFNs/velocity differ from native')


def probe():
    bank=load_bank()
    z=initial_samples()[:BATCH]
    exact={}
    for label in MODELS:
        model,_,identity=load(label)
        trajectory(model,z,0,verify=True)
        if label=='M4':
            hidden_exact(model,bank)
        exact[label]=identity
        print('PASS native trajectory and differentiable velocity',label, flush=True)
    timings={}
    for label in MODELS:
        model,_,identity=load(label)
        _,trajectory_time=timed(lambda: trajectory(model,z,0,count=4))
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            v=torch.randn(256,3,128,128,device='cuda')*.5
            labels=torch.zeros(256,dtype=torch.long,device='cuda')
            t=torch.full((256,1,1,1),.5,device='cuda')
            model._heun_step(v,t,t+.02,labels)
            heun=[timed(lambda:model._heun_step(v,t,t+.02,labels))[1] for _ in range(3)]
            euler=[timed(lambda:model._euler_step(v,t,t+.02,labels))[1] for _ in range(3)]
        timings[label]=dict(trajectory_four_steps_s=trajectory_time,heun=heun,euler=euler)
    with torch.inference_mode():
        picks=select_tokens(model)
        _,hidden_s=timed(lambda:hidden_arrays(hidden_time(model,bank,TIMES[0],picks,count=64)[0]))
        weight=model.net.blocks[0].mlp.ode1.proj.weight.double()
        _,operator_s=timed(lambda:statistics((weight,),weight))
        _,round_s=timed(lambda:[roundtrip(weight[:3],weight,k) for k in (4,16,64)])
    return dict(identities=exact,timings=timings,operator_s=operator_s,hidden_64_s=hidden_s,
                roundtrip_three_tokens_s=round_s,bank_sha256=bank_sha256(),trajectory_latents_sha256=digest_tensor(initial_samples()))


def op_table():
    path=record('M4',20)[0].parent/'operators/epoch-0000.pth'
    init=torch.load(path,map_location='cpu',weights_only=True)
    if init['completed_epochs']!=0 or init['internal_midpoint_steps']!=4:
        raise ValueError('M4 initialization snapshot')
    rows, identities,missing=[],[],[]
    for epoch in range(0,161,20):
        if epoch and not record('M4',epoch)[0].is_file():
            missing.append(epoch)
            continue
        if epoch:
            model,_,identity=load('M4',epoch)
            weights=model.state_dict()
        else:
            weights=init['operators']
            identity=dict(model='M4',epoch=0,path=str(path),sha256=file_hash(path),ema='initial')
        identities.append(identity)
        for b in range(12):
            for f in (1,2):
                base=operator(init['operators'],'M4',b,f)[0]
                p=operator(weights,'M4',b,f)
                rows.append(dict(block=b,flow=f,epoch=epoch,**statistics(p,base)))
        print('operators',epoch,flush=True)
    return dict(rows=rows,identities=identities,missing=missing)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('probe','operators','hidden','trajectory','fid'))
    parser.add_argument('label',choices=MODELS,nargs='?')
    parser.add_argument('steps',type=int,nargs='*')
    args=parser.parse_args()
    if args.phase=='fid' and (not args.steps or not set(args.steps)<=set(OUTER)):
        parser.error('FID requires registered outer step counts')
    eager_metadata()
    torch.backends.cudnn.benchmark=True
    start=time.monotonic()
    def save(key,**result):
        publish(OUT/(key+'.json'),dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
                elapsed_s=time.monotonic()-start,compiled=False,**result))
    if args.phase=='probe':
        save('probe',**probe())
        return
    pilot=read(OUT/'probe.json')
    if args.phase=='operators':
        save('operators',**op_table())
        return
    label='M4' if args.phase=='hidden' else args.label
    model,cfg,ident=load(label)
    if ident!=pilot['identities'][label]:
        raise ValueError('Identity differs from probe')
    if args.phase=='hidden':
        bank=load_bank()
        hidden_exact(model,bank)
        picks=select_tokens(model)
        files,trip=[],[]
        for t in TIMES:
            stats,rt=hidden_time(model,bank,t,picks)
            name=f'hidden-{t}.npz'
            digest=write_npz(OUT/name,hidden_arrays(stats))
            files.append(dict(t=t,file=name,sha256=digest))
            trip.extend(rt)
            del stats
        choices=[(b,f,t,im,tok) for (b,f,t),sel in picks.items() for im,tok in sel]
        save('hidden',identity=ident,files=files,roundtrip=trip,tokens=choices,bank_sha256=bank_sha256(),selection_seed=20261202)
    elif args.phase=='trajectory':
        samples=initial_samples()
        arrays={}
        for offset in range(0,len(samples),BATCH):
            row=trajectory(model,samples[offset:offset+BATCH],offset)
            for k,v in row.items():
                arrays.setdefault(k,[]).append(v)
        name=f'trajectory-{label}'
        digest=write_npz(OUT/(name+'.npz'),{k:np.concatenate(v) for k,v in arrays.items()})
        save(name,identity=ident,file=name+'.npz',sha256=digest,latents_sha256=digest_tensor(samples))
    else:
        if torch.cuda.get_device_name()!=pilot['gpu']:
            raise ValueError('FID GPU type differs from probe')
        for k in args.steps:
            row=fid(model,cfg,k)
            assert row.pop('compiled') is False
            save(f'fid-{label}-{k}',identity=ident,**row)
            if k==50 and label in ('K1','M4'):
                parent=read(DOC/'results.json')
                ref=parent['fid10k']['1'] if label=='K1' else parent['midpoint_control']['fid10k']['4']
                if abs(row['fid10k']-ref['fid10k'])>.1:
                    raise ValueError(f'{label} Heun50 reproduction: {row["fid10k"]} vs {ref["fid10k"]}')


if __name__=='__main__':
    main()
