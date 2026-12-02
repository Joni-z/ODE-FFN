"""Calibrate H100 allocations, then submit only the requested and budgeted wave."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

OUT=Path('/scratch/zz5070/ODE_FFN/operations/ode-properties-20261202/function')
ACCOUNT='torch_pr_637_tandon_advanced'
WRAPPER='studies/ode_properties_20261202/function/job.sh'


def read(path):
    return json.loads(path.read_text())


def write(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


def record(jid):
    keys=('job','state','exit','seconds','node','account','allocation')
    raw=subprocess.check_output(['sacct','-X','-n','-P','-j',jid,'-o',
                                 'JobIDRaw,State,ExitCode,ElapsedRaw,NodeList,Account,AllocTRES'],text=True)
    match=[r.split('|') for r in raw.splitlines() if r.split('|')[0]==jid]
    if match:
        fields,=match
        return dict(zip(keys,fields,strict=True))
    # Slurm accounting can lag a just-issued ID. The live queue still carries it.
    state=subprocess.check_output(['squeue','-h','-j',jid,'-o','%T'],text=True).strip()
    if state not in ('RUNNING','PENDING','COMPLETING'):
        raise ValueError(f'No scheduler record yet for {jid}: {state}')
    return dict(job=jid,state=state,exit=None)


def plan():
    p=read(OUT/'probe.json')
    j=record(p['job'])
    if (j['state'],j['exit'],j['account'])!=('COMPLETED','0:0',ACCOUNT):
        raise ValueError(f'Probe did not complete: {j}')
    timing=p['timings']
    overhead=read(OUT/'src/docs/report4/ode-insight/results.json')['midpoint_control']['budget']['fid_fixed_seconds']
    cases={}
    def add(name,args,sec,requires=()):
        cases[name]=dict(args=args,seconds=sec,requires=list(requires))
    def sample(label,form,blocks=1):
        return math.ceil(10000*blocks/256)*49.5*max(timing[label][form])+blocks*overhead
    fit={label:max(timing[label]['fit_batch_seconds']) for label in ('K1','M4')}
    for label in ('R1','T','T2'):
        # Four forwards per batch. The dense M4 FP32 fit calibration includes
        # all 8 drift projections per flow, hooks and 48 FP64 Gram updates.
        add('bank-'+label,['measure',label],60+320*4*max(fit.values()))
        add('fid-'+label,['fid',label,'e1'],50+sample(label,'original')+sample(label,'collapsed'),['bank-'+label])
    for label in ('K1','M4'):
        # One fit, one residual sweep and three native/replacement velocity pairs.
        add('bank-'+label,['measure',label],100+160*9*fit[label],['fid-'+k for k in ('R1','T','T2')])
        orig=sample(label,'original') if label=='K1' else 0
        needs=['bank-'+label]+(['blocks-M4'] if label=='M4' else [])
        add('replacement-'+label,['fid',label,'e2'],50+orig+sample(label,'collapsed'),needs)
    for label in ('native','M4'):
        add('blocks-'+label,['fid',label,'e6'],50+sample(label,'original',5),['fid-'+k for k in ('R1','T','T2')])
    seconds=int(j['seconds'])+sum(c['seconds'] for c in cases.values())
    remaining=6*3600-int(j['seconds'])
    # The sum of the wall limits is capped as well as the estimate.
    margin=min(1.35,(remaining-60*len(cases))/sum(c['seconds'] for c in cases.values()))
    for c in cases.values():
        c['minutes']=math.ceil(c['seconds']*margin/60)
    budget=dict(probe=j,estimates=cases,projected_hours=seconds/3600,cap_hours=6,
                total_wall_limit_hours=(int(j['seconds'])+sum(60*c['minutes'] for c in cases.values()))/3600,
                non_sampling_seconds_per_10k=overhead)
    write(OUT/'budget.json',budget)
    print(json.dumps(budget,indent=2))
    if seconds>6*3600 or margin<1 or budget['total_wall_limit_hours']>6:
        raise ValueError('Six GPU-hour limit')


def submit(wave, queue_dependencies=False):
    budget=read(OUT/'budget.json')
    if max(budget['projected_hours'],budget['total_wall_limit_hours'])>6:
        raise ValueError('Uncalibrated schedule')
    waves={'identity':['bank-R1','bank-T','bank-T2'],
           'collapse':['fid-R1','fid-T','fid-T2'],
           'fit':['bank-K1','bank-M4','blocks-native','blocks-M4'],
           'K1':['replacement-K1'],'M4':['replacement-M4']}
    for name in waves[wave]:
        cell=budget['estimates'][name]
        prereqs=cell['requires']
        if wave=='collapse':
            prereqs=['bank-R1','bank-T','bank-T2']
        ids=[]
        for pre in prereqs:
            rec=record(read(OUT/(pre+'.job.json'))['job'])
            if (rec['state'],rec['exit'])==('COMPLETED','0:0'):
                continue
            if queue_dependencies and rec['state'] in ('PENDING','RUNNING','COMPLETING'):
                ids.append(rec['job'])
            else:
                raise ValueError(f'{name} prerequisite: {rec}')
        path=OUT/(name+'.job.json')
        if path.exists():
            print('Existing submission',name,read(path)['job'])
            continue
        dependency=['--dependency=afterok:'+':'.join(ids),'--kill-on-invalid-dep=yes'] if ids else []
        cmd=['sbatch','--parsable',*dependency,f'--time={cell["minutes"]}',f'--job-name=func-{name}',
             f'--output={OUT}/%x-%j.out',WRAPPER,*cell['args']]
        job=subprocess.check_output(cmd,env={**os.environ,'SBATCH_ACCOUNT':ACCOUNT},cwd=OUT/'src',text=True).strip()
        write(path,{'job':job,'command':cmd})
        print(name,job,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan()
    else:
        submit(sys.argv[1], '--queue-dependencies' in sys.argv[2:])
