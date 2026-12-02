"""Short bootstrap probe. All checkpoints are read-only."""
import os
import time
import torch
from common import OPS, cfg, initial_check, load_model, publish, solver, timed

@torch.inference_mode()
def main():
    start=time.monotonic()
    receipt=dict(job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name())
    receipt['initial']=initial_check()
    for label in ('K1','W3'):
        (model,identity),load_s=timed(lambda:load_model(label,160))
        torch.manual_seed(0)
        x=torch.randn(32,3,128,128,device='cuda')
        t=torch.full((32,1,1,1),0.5,device='cuda')
        labels=torch.zeros(32,dtype=torch.long,device='cuda')
        def velocity():
            return model._forward_sample(x,t,labels)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            native,base_s=timed(velocity)
            modes={}
            for method,k in [('euler',1),('euler',8),('rk4',8)]:
                with solver(model,method,k):
                    pred,s=timed(velocity)
                    if k==1 and not torch.equal(pred,native):
                        raise ValueError(f'{label}: K=1 velocity differs: {float((pred-native).abs().max())}')
                    modes[f'{method}{k}']=s
        print(label,'load',load_s,'native',base_s,'solvers',modes,flush=True)
        receipt[label]=dict(identity=identity,load_s=load_s,native_s=base_s,solvers_s=modes,k1_bitwise=True)
        del model
    P=torch.randn(1536,1536,device='cuda',dtype=torch.float64)
    _,receipt['dense_svd_s']=timed(lambda:torch.linalg.svdvals(P,driver='gesvd'))
    _,receipt['dense_eig_s']=timed(lambda:torch.linalg.eigvals(P))
    receipt['elapsed_s']=time.monotonic()-start
    publish(OPS/'probe.json',receipt)

if __name__=='__main__':
    main()
