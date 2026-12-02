"""Exploratory check of P8: the Euler sign equals the parity of real eigenvalues of PD below -1. Coordinator script, 3 December."""
import numpy as np, json
from pathlib import Path
R=Path('/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ode-properties-20261202/ladder/evaluation')
def jac_euler(y,P): return P*(1+1.2*y**2)**-1.5   # P D
for task in ('Ring8','Product16'):
    mism=0; tot=0; cnt={}; neg=0; big=[]
    for step in (16000,18000,20000):
        z=np.load(R/task/'euler1'/str(step)/'1'/'arrays.npz')
        H=z['hidden_inputs'].astype(float); Ps=z['operators'].astype(float); S=z['step_signs'][:,:,0]
        for f in range(6):
            A=Ps[f][None]*((1+1.2*H[f]**2)**-1.5)[:,None,:]
            ev=np.linalg.eigvals(A)
            real=np.abs(ev.imag)<1e-9
            k=((ev.real<-1)&real).sum(1)
            par=np.where(k%2==1,-1,1)
            mism+=(par!=S[f]).sum(); tot+=len(k); neg+=(S[f]<0).sum()
            for v in k: cnt[int(v)]=cnt.get(int(v),0)+1
            big.append(ev.real.min())
    print(task,'tokens',tot,'sign/parity mismatches',mism,'negative',neg,'histogram of #real eig<-1',dict(sorted(cnt.items())),'most negative real part %.2f'%min(big))
# Same states, midpoint-1 native: the linear-limit polynomial 1+x+x^2/2 vs the true midpoint determinant
for task in ('Ring8','Product16'):
    w=0; t=0; kk=0
    for step in (16000,18000,20000):
        z=np.load(R/task/'midpoint1'/str(step)/'1'/'arrays.npz')
        H=z['hidden_inputs'].astype(float); Ps=z['operators'].astype(float); S=z['step_signs'][:,:,0]
        for f in range(6):
            A=Ps[f][None]*((1+1.2*H[f]**2)**-1.5)[:,None,:]
            ev=np.linalg.eigvals(A); real=np.abs(ev.imag)<1e-9
            kk+=int((((ev.real<-1)&real).sum(1)>0).sum())
            w+=int((S[f]<0).sum()); t+=S[f].size
    print(task,'midpoint1: negative steps',w,'of',t,'| tokens with some real eigenvalue of PD below -1:',kk)
