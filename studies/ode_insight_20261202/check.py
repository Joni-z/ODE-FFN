"""Small independent analytic and order-statistic controls; no CelebA checkpoint needed."""
import numpy as np
import torch
from common import solve
from ffn import ISRU_DLayer
from flow import Accumulator,summary
from operators import statistics


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    for shape in ('dense','factored','diagonal'):
        n=19
        x=torch.randn(n,n,dtype=torch.float64)
        parts={'dense':(x,), 'factored':(x[:,:5],x[:5]),'diagonal':(x.diag(),)}[shape]
        mat=parts[0]@parts[1] if len(parts)==2 else parts[0]
        p=np.diag(mat.numpy()) if mat.ndim==1 else mat.numpy()
        row=statistics(parts,mat)
        sig=np.linalg.svd(p,compute_uv=False)
        eig=np.linalg.eigvals(p)
        prob=sig[sig>1e-12]/sig[sig>1e-12].sum()
        ref={'spectral_norm':sig[0],'frobenius':np.linalg.norm(p),'stable_rank':(sig@sig)/sig[0]**2,
             'entropy_effective_rank':np.exp(-sum(prob*np.log(prob))),'spectral_radius':max(abs(eig)),
             'largest_real_part':max(eig.real),'symmetric_fraction':np.linalg.norm((p+p.T)/2)**2/np.linalg.norm(p)**2,
             'relative_change':0.}
        for k,v in ref.items():
            np.testing.assert_allclose(row[k],v,rtol=1e-12,atol=1e-12)
    for dtype in (torch.bfloat16,torch.float32):
        acts=torch.randn(14,9,18).to(dtype)
        a=Accumulator()
        for y in acts.chunk(2):
            a.add(y,2*y,False)
        a.select_bins()
        for y in acts.chunk(2):
            a.add(y,2*y,True)
        raw=acts.double().numpy()
        assert a.median()==np.median(np.abs(raw))
        stats=summary(torch.cat(a.r),a.energy,a.n,True)
        assert stats['r_median']==stats['r_p90']==2
        assert stats['fraction_abs_gt1']==np.mean(np.abs(raw)>1)
    layer=ISRU_DLayer(9,orders=1).double()
    y=torch.randn(4,7,9,dtype=torch.float64)
    assert torch.equal(layer(y),solve(layer,y,'euler',1))
    P=layer.proj.weight.detach().numpy()
    def drift(z):
        return (z/np.sqrt(1+1.2*z*z))@P.T
    for mode,k in [('euler',2),('euler',4),('euler',8),('rk4',8)]:
        z=y.numpy().copy()
        for _ in range(k):
            a=drift(z)
            if mode=='euler':
                z=z+a/k
            else:
                b=drift(z+a/(2*k))
                c=drift(z+b/(2*k))
                d=drift(z+c/k)
                z=z+(a+2*b+2*c+d)/(6*k)
        np.testing.assert_allclose(solve(layer,y,mode,k).detach(),z,rtol=1e-12,atol=1e-12)
    print('PASS dense/factored/diagonal statistics; exact BF16/FP32 medians; token ratios; Euler and RK4')
if __name__=='__main__':
    main()
