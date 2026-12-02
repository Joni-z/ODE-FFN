"""Part C: compare the end-to-end trajectories on identical fixed inputs."""
import contextlib
import os
import sys
import time
import torch
from bank import bank_sha256, batches,load_bank
from common import eager_metadata, OPS,TIMES,load_model,publish,solver


def outputs(model,z,t,labels):
    result=[]
    def take(module,args,out):
        result.append(out)
    hooks=[b.mlp.register_forward_hook(take) for b in model.net.blocks]
    try:
        result.append(model._forward_sample(z,t,labels))
    finally:
        for h in hooks:
            h.remove()
    if len(result)!=13:
        raise ValueError('Expected 12 FFN outputs and one velocity')
    return result


def compare(model,bank,t,count=2048):
    modes=(('euler',1),('euler',2),('euler',4),('euler',8),('rk4',8))
    sums=torch.zeros(len(modes),13,3,dtype=torch.float64,device='cuda')
    for z,ts,labels in batches(bank,t,count):
        native=outputs(model,z,ts,labels)
        ref_norm=torch.stack([v.double().square().sum() for v in native])
        for i,(method,k) in enumerate(modes):
            with solver(model,method,k):
                pred=outputs(model,z,ts,labels)
            err=[]
            for a,b in zip(native,pred):
                d=b.double()-a.double()
                err.append(torch.stack((d.square().sum(),d.abs().max())))
            stats=torch.stack(err)
            sums[i,:,0]+=ref_norm
            sums[i,:,1]+=stats[:,0]
            sums[i,:,2]=torch.maximum(sums[i,:,2],stats[:,1])
            if k==1 and sums[i,:,2].max().item()!=0:
                raise ValueError(f'{t}: K=1 does not reproduce native FFNs/velocity')
    rows=[]
    for (method,k),case in zip(modes,sums.tolist()):
        for b,(ref,err,peak) in enumerate(case):
            rows.append(dict(t=t,method=method,steps=k,output='velocity' if b==12 else 'FFN',block=None if b==12 else b,
                             relative_l2=(err/ref)**.5,base_squared_sum=ref,difference_squared_sum=err,max_abs=peak))
    return rows


@torch.inference_mode()
def main(label,pilot=False):
    runtime=eager_metadata()
    start=time.monotonic()
    model,identity=load_model(label,160)
    bank=load_bank()
    rows=[]
    count=64 if pilot else 2048
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for t in (TIMES[:1] if pilot else TIMES):
            point=time.monotonic()
            rows.extend(compare(model,bank,t,count))
            seconds=time.monotonic()-point
            print(label,t,seconds,flush=True)
    publish(OPS/'raw'/f'{"pilot-" if pilot else ""}C-{label}.json',dict(model=label,epoch=160,identity=identity,
            bank_sha256=bank_sha256(),images=count,rows=rows,**runtime,job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
            last_point_s=seconds,elapsed_s=time.monotonic()-start))

if __name__=='__main__':
    main(sys.argv[1],'pilot' in sys.argv)
