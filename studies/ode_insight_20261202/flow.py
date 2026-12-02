"""Part B: exact order statistics on a fixed input bank; avoid storing hidden tensors."""
import os
import sys
import time
import numpy as np
import torch
from bank import bank_sha256, load_bank, batches
from common import eager_metadata, TIMES, LINEAR, OPS, q, load_model, publish


def histogram(values,bins):
    # Inputs are exact integers. With <= 2**23 items even the largest FP32 bin count is exact.
    out=torch.zeros(bins,device=values.device,dtype=torch.int64)
    for chunk in values.reshape(-1).split(2**23):
        if chunk.numel():
            out+=torch.histc(chunk.float(),bins=bins,min=0,max=bins-1).long()
    return out


class Accumulator:
    def __init__(self):
        self.counts=None
        self.fine={}
        self.r=[]
        self.n=0
        self.bf16=None
        self.energy=None

    def add(self,y,drift,second):
        mag=y.abs().float().contiguous().view(torch.int32)
        high=mag>>16
        if second:
            for h in self.fine:
                self.fine[h]+=histogram(mag[high==h]&65535,65536)
            return
        self.bf16=y.dtype==torch.bfloat16
        hist=histogram(high,32768)
        self.counts=hist if self.counts is None else self.counts+hist
        denom=torch.linalg.vector_norm(y,dim=-1,dtype=torch.float64)
        num=torch.linalg.vector_norm(drift,dim=-1,dtype=torch.float64)
        self.r.append((num/denom).flatten())
        # Evaluate the same response arithmetic as the stored layer at the observed input.
        diff=q(y).double()-y.double()
        sums=torch.stack((denom.square().sum(),diff.square().sum(),(y.abs()>1).sum().double()))
        self.energy=sums if self.energy is None else self.energy+sums
        self.n+=y.numel()

    def select_bins(self):
        counts=self.counts.cpu().numpy()
        cumulative=np.cumsum(counts)
        if cumulative[-1]!=self.n:
            raise ValueError('Magnitude histogram does not cover every entry')
        self.orders=[]
        for k in ((self.n-1)//2,self.n//2):
            h=int(np.searchsorted(cumulative,k,side='right'))
            self.orders.append((h,int(k-(cumulative[h]-counts[h]))))
            if not self.bf16:
                self.fine[h]=torch.zeros(65536,dtype=torch.int64,device=self.counts.device)

    def median(self):
        values=[]
        for h,k in self.orders:
            lo=0 if self.bf16 else int(np.searchsorted(self.fine[h].cpu().numpy().cumsum(),k,side='right'))
            if lo>=65536:
                raise ValueError('Fine histogram did not reproduce the selected rank')
            values.append(float(np.array((h<<16)|lo,dtype=np.uint32).view(np.float32)))
        return sum(values)/2


def summary(r,energy,n,linear):
    if not torch.isfinite(r).all():
        raise FloatingPointError('Undefined token update ratio')
    # kthvalue interpolation avoids the element limit of torch.quantile.
    def percentile(fraction):
        rank=fraction*(r.numel()-1)
        left=int(rank)
        right=int(np.ceil(rank))
        l=r.kthvalue(left+1).values.item()
        return l if right==left else l+(rank-left)*(r.kthvalue(right+1).values.item()-l)
    y2,diff2,above=energy.tolist()
    return dict(tokens=r.numel(),entries=n,r_median=percentile(.5),r_p90=percentile(.9),
                fraction_abs_gt1=above/n,q_minus_y_over_y=(diff2/y2)**.5,
                applied_response_minus_y_over_y=0.0 if linear else (diff2/y2)**.5,
                y_squared_sum=y2,q_minus_y_squared_sum=diff2,abs_gt1_count=int(above))


def measure(model,label,t,bank,count,batch):
    accum={(b,f):Accumulator() for b in range(12) for f in (1,2)}
    def scan(second):
        handles=[]
        for b,block in enumerate(model.net.blocks):
            groups={}
            for f,layer in enumerate((block.mlp.ode1,block.mlp.ode2),1):
                groups.setdefault(layer,[]).append(accum[b,f])
            for layer,uses in groups.items():
                pending=[]
                counter=[0]
                def before(mod,args,uses=uses,pending=pending,counter=counter):
                    a=uses[counter[0]%len(uses)]
                    counter[0]+=1
                    pending.append((a,args[0]))
                def after(mod,args,drift,pending=pending):
                    a,y=pending.pop()
                    if not second or a.fine:
                        a.add(y,drift,second)
                handles.extend((layer.register_forward_pre_hook(before),layer.proj.register_forward_hook(after)))
        try:
            for z,ts,labels in batches(bank,t,count,batch):
                model._forward_sample(z,ts,labels)
        finally:
            for hook in handles:
                hook.remove()
    scan(False)
    for a in accum.values():
        a.select_bins()
    if any(a.fine for a in accum.values()):
        scan(True)
    rows=[]
    pooled={}
    for key,a in accum.items():
        r=torch.cat(a.r)
        stats=summary(r,a.energy,a.n,label in LINEAR)
        rows.append(dict(block=key[0],flow=key[1],t=t,median_abs_y=a.median(),**stats))
        pooled[key]=(r.cpu(),a.energy.cpu(),a.n)
    return rows,pooled


@torch.inference_mode()
def main(label,epoch,pilot=False):
    runtime=eager_metadata()
    start=time.monotonic()
    model,identity=load_model(label,epoch)
    bank=load_bank()
    count,batch=(64,32) if pilot else (2048,32)
    rows=[]
    pool=[]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for t in (TIMES[:1] if pilot else TIMES):
            torch.cuda.synchronize()
            point=time.monotonic()
            chunk,p=measure(model,label,t,bank,count,batch)
            rows.extend(chunk)
            pool.append(p)
            print(label,epoch,t,'seconds',time.monotonic()-point,flush=True)
    timed_s=time.monotonic()-point
    if not pilot:
        for key in pool[0]:
            rr,ee,nn=zip(*(p[key] for p in pool))
            rows.append(dict(block=key[0],flow=key[1],t='pooled',
                             **summary(torch.cat(rr),sum(ee),sum(nn),label in LINEAR)))
    publish(OPS/'raw'/f'{"pilot-" if pilot else ""}B-{label}-{epoch}.json',dict(model=label,epoch=epoch,
            identity=identity,bank_sha256=bank_sha256(),rows=rows,**runtime,job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
            images=count,last_point_s=timed_s,elapsed_s=time.monotonic()-start))

if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),'pilot' in sys.argv)
