"""Part A. All linear algebra uses float64, including factored operators."""
import sys
import os
import time
import torch
from common import OPS, ARMS, SRC, RECORDS, read, checkpoint, initial_path, initial, file_hash, publish


def operator(weights,label,block,flow):
    key=f'net.blocks.{block}.mlp.ode{flow}.proj'
    def tensor(suffix):
        return weights[key+suffix].to('cuda',torch.float64)
    if label in ('T','W3'):
        return (tensor('.p'),)
    if label in ('T2','W2'):
        return tensor('.1.weight'),tensor('.0.weight')
    return (tensor('.weight'),)


def dense(parts):
    return parts[0] if len(parts)==1 else parts[0]@parts[1]


def statistics(parts,base):
    p=dense(parts)
    diag=p.ndim==1
    if diag:
        singular=p.abs()
        eig=p
    elif len(parts)==2:
        u,vt=parts
        ru=torch.linalg.qr(u,mode='r').R
        rv=torch.linalg.qr(vt.T,mode='r').R
        singular=torch.linalg.svdvals(ru@rv.T)
        eig=torch.linalg.eigvals(vt@u)
    else:
        singular=torch.linalg.svdvals(p,driver='gesvd') if p.is_cuda else torch.linalg.svdvals(p)
        eig=torch.linalg.eigvals(p)
    f=torch.linalg.vector_norm(p)
    op=singular.max()
    probs=singular[singular>0]/singular.sum()
    real=eig.real
    npos=(real>0).sum().item()
    maxre=real.max().item()
    row=dict(width=p.shape[0],spectral_norm=op.item(),frobenius=f.item(),
             stable_rank=(f/op).square().item(),entropy_effective_rank=(-probs.dot(probs.log())).exp().item(),
             spectral_radius=eig.abs().max().item(),largest_real_part=max(maxre,0.) if len(parts)==2 else maxre,
             eigenvalues_evaluated=len(eig),positive_fraction_evaluated=npos/len(eig),positive_fraction_full=npos/p.shape[0],
             symmetric_fraction=1. if diag else (torch.linalg.vector_norm((p+p.T)/2)/f).square().item(),
             relative_change=(torch.linalg.vector_norm(p-base)/torch.linalg.vector_norm(base)).item())
    if diag:
        row.update(p_mean=p.mean().item(),p_std=p.std(correction=0).item(),p_abs_lt_005=(p.abs()<0.05).double().mean().item())
        for q in (0,5,25,50,75,95,100):
            row[f'p_q{q:02}']=torch.quantile(p,q/100).item()
    return row


def main(label):
    started=time.monotonic()
    init=initial(label)
    initpath=initial_path(label)
    sha=file_hash(initpath)
    if label in ('W1','W2','W3','T'):
        archived=read(SRC/'docs'/RECORDS[label])['arms'][ARMS[label]]['operators_0000']
        if sha!=archived['sha256'] or initpath.stat().st_size!=archived['size_bytes']:
            raise ValueError(f'Initial operator identity mismatch at {initpath}')
    identities=[dict(model=label,epoch=0,path=str(initpath),sha256=sha)]
    rows=[]
    end=120 if label=='T2' else 160
    for epoch in range(0,end+1,20):
        if epoch:
            _,state,meta=checkpoint(label,epoch)
            identities.append(meta)
            weights=state['model_ema1']
            if label=='R1':
                _,k1,_=checkpoint('K1',epoch)
        else:
            weights=init
        for b in range(12):
            for flow in ([1] if label=='W1' else [1,2]):
                base=dense(operator(init,label,b,flow))
                parts=operator(weights,label,b,flow)
                row=statistics(parts,base)
                if label=='R1':
                    ref=operator(k1['model_ema1'] if epoch else init,'K1',b,flow)[0]
                    row['r1_k1_frobenius_distance']=torch.linalg.vector_norm(parts[0]-ref).item()
                    row['r1_k1_distance_over_init']=row['r1_k1_frobenius_distance']/torch.linalg.vector_norm(base).item()
                rows.append(dict(model=label,epoch=epoch,block=b,flow='1=2' if label=='W1' else str(flow),**row))
        if epoch:
            del state,weights
            if label=='R1':
                del k1
        print(label,epoch,'done',round(time.monotonic()-started,2),flush=True)
    publish(OPS/'raw'/f'A-{label}.json',dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(),
            elapsed_s=time.monotonic()-started,checkpoints=identities,rows=rows))


if __name__=='__main__':
    main(sys.argv[1])
