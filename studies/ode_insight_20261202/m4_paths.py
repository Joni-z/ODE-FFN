"""M4 stage quadrature on the training-input bank and float64 token round trips."""
import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from bank import batches
from common import TIMES, q
from flow import histogram


def select_tokens(model):
    gen=np.random.default_rng(20261202)
    strata=[(b,f,t) for b in range(12) for f in (1,2) for t in TIMES]
    extra=set(gen.choice(len(strata),256%len(strata),replace=False).tolist())
    picks={}
    for i,(b,f,t) in enumerate(strata):
        width=model.net.x_embedder.num_patches+(model.net.in_context_len if b>=model.net.in_context_start else 0)
        positions=gen.choice(2048*width,256//len(strata)+(i in extra),replace=False)
        picks[b,f,t]=[divmod(int(pos),width) for pos in positions]
    assert sum(map(len,picks.values()))==256
    return picks


def roundtrip(y, weight, steps):
    def drift(x):
        return F.linear(q(x),weight)
    origin=y.double()
    u=origin
    for h in (1/steps,-1/steps):
        for _ in range(steps):
            half=u+(.5*h)*drift(u)
            u=u+h*drift(half)
    return (torch.linalg.vector_norm(u-origin,dim=-1)/torch.linalg.vector_norm(origin,dim=-1)).tolist()


def vector_norm(x):
    return torch.linalg.vector_norm(x,dim=-1,dtype=torch.float64)


@contextlib.contextmanager
def observed(model, callback):
    """Observe independently recomputed native midpoint stages without editing its output."""
    try:
        for b,block in enumerate(model.net.blocks):
            for f,layer in enumerate((block.mlp.ode1,block.mlp.ode2),1):
                def forward(start, layer=layer, b=b, f=f):
                    y=start
                    halfpoints=[]
                    ends=[]
                    for _ in range(4):
                        half=y+.125*layer.drift(y)
                        y=y+.25*layer.drift(half)
                        halfpoints.append(half)
                        ends.append(y)
                    callback(b,f,layer,start,halfpoints,ends)
                    return y
                layer.forward=forward
        yield
    finally:
        for block in model.net.blocks:
            for layer in (block.mlp.ode1,block.mlp.ode2):
                if 'forward' in vars(layer):
                    del layer.forward


@torch.inference_mode()
def hidden_time(model, bank, t, picks, count=2048):
    stats={}
    roundtrips=[]
    batch=32
    def capture(b,f,layer,y,halfpoints,ends):
        state=stats.setdefault((b,f),dict(tokens=[],hist=None,exact=[],energy=[]))
        # Effective endpoints use the trained arithmetic; norms and quadrature use FP64.
        start=y.double()
        u=start
        length=0
        div=0
        diag=layer.proj.weight.diagonal().double()
        with torch.autocast('cuda',enabled=False):
            for half,end in zip(halfpoints,ends):
                end=end.double()
                length=length+vector_norm(end-u)
                div=div+.25*((1+1.2*half.double().square()).pow(-1.5) @ diag)
                u=end
            distance=vector_norm(u-start)
            denom=vector_norm(start)
            if (denom==0).any() or (length==0).any():
                raise ValueError('Undefined M4 token ratio')
            data=torch.stack((distance/denom,distance/length,div),dim=-1)
            state['tokens'].append(data.flatten(0,1).cpu().numpy())
            state['energy'].append(torch.stack((start.square().sum(),(q(y).double()-start).square().sum(),
                                                 (y.abs()>1).sum().double())).tolist())
            if y.dtype==torch.bfloat16:
                bits=y.abs().contiguous().view(torch.int16).long()
                hist=histogram(bits,32768).cpu().numpy()
                if state['hist'] is None:
                    state['hist']=np.zeros(32768,dtype=np.int64)
                state['hist']+=hist
            else:
                values,counts=torch.unique(y.abs().float(),return_counts=True)
                state['exact'].append((values.cpu().numpy(),counts.cpu().numpy()))
            sel=[(image,token) for image,token in picks[b,f,t] if offset<=image<offset+batch]
            if sel:
                samples=torch.stack([start[im-offset,tok] for im,tok in sel])
                weight=layer.proj.weight.double()
                for k in (4,16,64):
                    for (im,tok),err in zip(sel,roundtrip(samples,weight,k),strict=True):
                        roundtrips.append((b,f,t,im,tok,k,err))
    with torch.autocast('cuda',dtype=torch.bfloat16),observed(model,capture):
        for i,(z,ts,labels) in enumerate(batches(bank,t,count,batch)):
            offset=i*batch
            model._forward_sample(z,ts,labels)
    return stats, roundtrips


def hidden_arrays(stats):
    out={}
    for (b,f),d in stats.items():
        prefix=f'b{b}f{f}_'
        out[prefix+'tokens']=np.concatenate(d['tokens'])
        out[prefix+'energy']=np.stack(d['energy'])
        if d['hist'] is not None:
            assert not d['exact']
            ids=np.flatnonzero(d['hist'])
            values=np.left_shift(ids.astype(np.uint32),16).view(np.float32)
            counts=d['hist'][ids]
        else:
            rows,weights=zip(*d['exact'])
            values,inv=np.unique(np.concatenate(rows),return_inverse=True)
            counts=np.zeros(len(values),dtype=np.int64)
            np.add.at(counts,inv,np.concatenate(weights))
        out[prefix+'values']=values
        out[prefix+'counts']=counts
    return out
