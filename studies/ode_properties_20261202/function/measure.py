"""Bank measurements with native-flow hooks, including the registered E2 rank sweep."""
import argparse
import os
import time

import numpy as np
import torch
from bank import bank_sha256, batches, load_bank
from common import TIMES, eager_metadata, file_hash, publish, read
from controls_measure import layers, observe
from models import EPOCH, OUT, collapse, load, velocity_errors
from precision import strict_fp32

CUTS = (1e-5, 1e-6, 1e-7)
PRIMARY = 1e-6


def group(half):
    return slice(half*1024,(half+1)*1024)


def subset(bank, half):
    return {name: x[group(half)] for name,x in bank.items()}


def verified(label):
    budget=read(OUT/'budget.json')
    probe=read(OUT/'probe.json')
    if budget['projected_hours']>6 or torch.cuda.get_device_name()!=probe['gpu']:
        raise ValueError('Budget or GPU differs from the probe')
    model,args,identity=load(label)
    done=read(OUT/f'identity-{label}.json')
    if any(done.get(k)!=v for k,v in identity.items()) or done['bank_sha256']!=bank_sha256():
        raise ValueError(f'{label}: checkpoint or bank differs from probe')
    return model,args,identity


def counts(model, modules, label):
    widths={'R1':1200,'T':3071,'T2':2048}
    w=widths[label]
    rows=[]
    for b,(block,collapsed) in enumerate(zip(model.net.blocks,modules,strict=True)):
        d=block.mlp.input_proj.in_features
        if w!=block.mlp.input_proj.out_features:
            raise ValueError(f'{label} width')
        # 2 FLOPs per MAC, 1 for a scalar product/add, SiLU listed separately.
        for form,mlp in [('original',block.mlp),('collapsed',collapsed)]:
            extra_mac={'R1':2*w*w,'T':0,'T2':4*w*192}[label] if form=='original' else 0
            elementwise=(2*w+(2*w if label=='T' else 0)) if form=='original' else 0
            params=sum(p.numel() for p in mlp.parameters())
            rows.append(dict(block=b,form=form,width=w,dim=d,parameters=params,
                             matmul_flops=2*(2*w*d+extra_mac),pointwise_flops=elementwise,
                             flops_excluding_silu=2*(2*w*d+extra_mac)+elementwise,
                             silu_elements=w))
    return rows


def velocity_pass(model, modules, bank, count, mode, cutoff=None):
    rows=[]
    for t in TIMES:
        diffs,bases=[],[]
        for args in batches(bank,t,count,32):
            diff,base=velocity_errors(model,modules,args,mode)
            diffs.append(diff.cpu())
            bases.append(base.cpu())
        d,n=(torch.cat(x).numpy() for x in (diffs,bases))
        if not np.isfinite(d).all() or not np.isfinite(n).all() or (n<=0).any():
            raise ValueError('Invalid velocity energy')
        rows.append(dict(t=t,precision=mode,cutoff=cutoff,diff_sq=d.tolist(),base_sq=n.tolist()))
    return rows


def e1(model, label, bank):
    modules=collapse(model)
    rows=[]
    for mode in ('fp32','bf16'):
        per_time=velocity_pass(model, modules, bank,2048,mode)
        max_rel=max(np.sqrt(np.array(r['diff_sq'])/r['base_sq']).max() for r in per_time)
        print(label,mode,'maximum relative velocity difference',float(max_rel),flush=True)
        if mode=='fp32' and max_rel>=1e-4:
            publish(OUT/f'e1-{label}-identity-failure.json',dict(mode=mode,rows=per_time,maximum=float(max_rel)))
            raise ValueError(f'{label}: E1 FP32 relative error {max_rel} >= 1e-4')
        rows.extend(per_time)
    return dict(velocity=rows,cost=counts(model,modules,label))


def fit(model, bank):
    # W_in is a tall full-column-rank matrix. SVD supplies its exact column space
    # at float64 precision, independent of the rounding directions in native tokens.
    basis={}
    for b,block in enumerate(model.net.blocks):
        w=block.mlp.input_proj.weight.double()
        u,s,_=torch.linalg.svd(w,full_matrices=False,driver='gesvd')
        eps=torch.finfo(w.dtype).eps*max(w.shape)
        keep=s>s[0]*eps
        basis[b]=u[:,keep].contiguous()
    grams={}
    tokens={}
    def capture(b,f,layer,y,out):
        x=y.flatten(0,1).double()
        target=out.flatten(0,1).double()
        if f==1:
            x=x@basis[b]
        key=(b,f)
        if key not in grams:
            grams[key]=(x.new_zeros(x.shape[1],x.shape[1]),x.new_zeros(x.shape[1],target.shape[1]))
            tokens[key]=0
        g,h=grams[key]
        g.addmm_(x.T,x)
        h.addmm_(x.T,target)
        tokens[key]+=len(x)
    with observe(model,capture):
        for t in TIMES:
            for args in batches(bank,t,1024,32):
                model._forward_sample(*args)
    maps={cut:{} for cut in CUTS}
    spectra=[]
    for (b,f),(g,h) in grams.items():
        expected=1024*len(TIMES)*(64 if b<4 else 96)
        if tokens[b,f]!=expected:
            raise ValueError(f'Fit tokens: {(b,f)} {tokens[b,f]} != {expected}')
        eig,v=torch.linalg.eigh((g+g.T)*.5)
        if eig[0]<-torch.finfo(eig.dtype).eps*len(eig)*eig[-1]:
            raise ValueError('Gram matrix has significantly negative eigenvalues')
        sig=eig.clamp_min(0).sqrt()
        for cut in CUTS:
            # All resolved coordinates in the known W_in subspace enter flow 1.
            keep=eig>(eig[-1]*cut**2) if f==2 else eig>0
            if f==1 and int(keep.sum())!=len(eig):
                raise ValueError(f'Unresolved directions within the known W_in subspace for block {b}')
            vkeep=v[:,keep]
            m=(vkeep@((vkeep.T@h)/eig[keep,None])).T
            maps[cut][b,f]=(m@basis[b].T if f==1 else m).contiguous()
            spectra.append(dict(block=b,flow=f,cutoff=cut,tokens=expected,rank=int(keep.sum()),
                                space_dimension=len(eig),min_retained=float(sig[keep][0]),
                                max_singular=float(sig[-1]),condition_retained=float(sig[-1]/sig[keep][0]),
                                singular_values=sig.tolist() if cut==PRIMARY else None))
    return maps,spectra


def residuals(model, maps, label, bank):
    references={}
    for b,f,layer in layers(model):
        p=layer.proj.weight.double()
        eye=torch.eye(len(p),device=p.device,dtype=p.dtype)
        refs={'I+P':(eye+p).T}
        if label=='M4':
            step=eye+p/4+(p@p)/32
            refs['midpoint_linearization']=torch.linalg.matrix_power(step,4).T
        references[b,f]={**refs,**{f'fit-{cut:g}':maps[cut][b,f].T for cut in CUTS}}
    rows=[]
    for t in TIMES:
        energies={}
        counts={}
        def capture(b,f,layer,y,out):
            x=y.flatten(0,1).double()
            target=out.flatten(0,1).double()
            refs=references[b,f]
            energy=energies.setdefault((b,f),target.new_zeros(1+len(refs)))
            energy[0]+=target.square().sum()
            for i,matrix in enumerate(refs.values(),1):
                energy[i]+=(x@matrix-target).square().sum()
            counts[b,f]=counts.get((b,f),0)+len(x)
        with observe(model,capture):
            for args in batches(bank,t,1024,32):
                model._forward_sample(*args)
        for (b,f),energy in energies.items():
            expected=1024*(64 if b<4 else 96)
            if counts[b,f]!=expected:
                raise ValueError('Test token count')
            base,*diffs=energy.tolist()
            for name,err in zip(references[b,f],diffs,strict=True):
                rows.append(dict(t=t,block=b,flow=f,method=name,tokens=expected,diff_sq=err,base_sq=base))
    return rows


def e2(model,label,bank):
    train,test=(subset(bank,i) for i in (0,1))
    with strict_fp32():
        maps,spectra=fit(model,train)
        rows=residuals(model,maps,label,test)
        velocities=[]
        for cut in CUTS:
            mods=collapse(model,maps[cut])
            velocities.extend(velocity_pass(model,mods,test,1024,'fp32',cut))
        # Store only the primary map used for FID. The spectra cover all cutoffs.
        path=OUT/f'fit-{label}.pt'
        with path.open('xb') as out:
            torch.save({key:value.cpu() for key,value in maps[PRIMARY].items()},out)
    return dict(map_path=str(path),map_sha256=file_hash(path),spectra=spectra,residual=rows,velocity=velocities)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('label',choices=('T','R1','T2','K1','M4'))
    label=ap.parse_args().label
    eager_metadata()
    start=time.monotonic()
    model,_,identity=verified(label)
    bank=load_bank()
    kind='e2' if label in ('K1','M4') else 'e1'
    result=(e2 if kind=='e2' else e1)(model,label,bank)
    publish(OUT/f'{kind}-{label}.json',dict(**identity,bank_sha256=bank_sha256(),gpu=torch.cuda.get_device_name(),
            job=os.environ['SLURM_JOB_ID'],elapsed_s=time.monotonic()-start,**result))


if __name__=='__main__':
    main()
