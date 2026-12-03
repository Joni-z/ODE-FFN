"""Plan from both H200 probes and enforce a combined four GPU-hour wall limit."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys

OUT = Path('/scratch/zz5070/ODE_FFN/operations/ode-properties-20261203/stepsize')
ACCOUNT = 'torch_pr_637_tandon_advanced'
WRAPPER = OUT/'src/studies/ode_properties_20261202/stepsize/job.sh'


def load(p):
    return json.loads(p.read_text())


def write(p,x):
    with p.open('x') as stream:
        json.dump(x,stream,indent=2,allow_nan=False)
        stream.write('\n')


def record(job):
    fields = ['JobIDRaw','State','ExitCode','ElapsedRaw','NodeList','Account','AllocTRES']
    result = subprocess.check_output(['sacct','-X','-nP','-j',str(job),'-o',','.join(fields)],text=True)
    row, = [line.split('|') for line in result.splitlines() if line.split('|')[0]==str(job)]
    return dict(zip(fields,row,strict=True))


def plan(probes):
    from checkpoints import inventory
    actual = [record(job) for job in probes]
    if any(r['State']!='COMPLETED' or r['ExitCode']!='0:0' or r['Account']!=ACCOUNT for r in actual):
        raise ValueError(f'Probe gate: {actual}')
    spent = sum(int(r['ElapsedRaw']) for r in actual)
    samples = [load(p) for p in (OUT/'cells').glob('*.json')]
    timing = {k:max(x['elapsed_s'] for x in samples if x['kind']==k) for k in ('a','b','c','g')}
    inv = inventory()
    done = {(x['kind'],x['model'],x['epoch']) for x in samples}
    a = [(k,'R1',e) for e in inv['a'] for k in ('a','g')]
    c = [('c',m,e) for e in [20,60,100,160] for m in ['F','D1','D2','D4']]
    b = [('b',m,e) for m,e in inv['b']]
    def project(tasks):
        # Balance the estimated seconds of the remaining cells across six allocations.
        lanes = [[] for _ in range(6)]
        loads = [0.]*len(lanes)
        for t in sorted(set(tasks)-done,key=lambda t:(-timing[t[0]],t)):
            j = loads.index(min(loads))
            lanes[j].append(t)
            loads[j] += timing[t[0]]
        jobs = {}
        for i, lane in enumerate(lanes):
            if lane:
                seconds = 90+loads[i]
                jobs[f'batch-{i+1}'] = dict(tasks=lane,projected_seconds=seconds,
                                            minutes=math.ceil((1.4*seconds+30)/60))
        return (jobs,(spent+sum(x['projected_seconds'] for x in jobs.values()))/3600,
                (spent+sum(60*x['minutes'] for x in jobs.values()))/3600)
    jobs,estimate,cap = project(a+c+b)
    full = True
    if max(estimate,cap)>4:
        jobs,estimate,cap = project(a+c)
        full = False
    if max(estimate,cap)>4:
        raise ValueError(f'Priority measurements exceed the budget: {estimate:.3f} h, wall caps {cap:.3f} h')
    write(OUT/'budget.json',dict(inventory=inv,probe_accounting=actual,probe_max_s=timing,
          probe_cells=sorted(done),jobs=jobs,projection_hours=estimate,wall_cap_hours=cap,
          overhead_per_allocation_s=90,includes_all_b=full))
    print('Projected hours',estimate,'wall cap',cap,'all b',full,flush=True)


def submit():
    budget = load(OUT/'budget.json')
    if max(budget['projection_hours'],budget['wall_cap_hours'])>4:
        raise ValueError('Budget cap')
    dest = OUT/'jobs'
    dest.mkdir(exist_ok=True)
    for name,x in budget['jobs'].items():
        receipt = dest/f'{name}.json'
        if receipt.exists():
            continue
        cmd = ['sbatch','--parsable',f'--job-name=e7-{name}',f'--time={x["minutes"]}',
               f'--output={OUT}/e7-{name}-%j.out',str(WRAPPER),name]
        job = subprocess.check_output(cmd,text=True,env={**os.environ,'SBATCH_ACCOUNT':ACCOUNT}).strip().split(';')[0]
        write(receipt,dict(job=job,command=cmd))
        print(name,job,flush=True)


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan(sys.argv[2:])
    elif sys.argv[1]=='submit':
        submit()
    else:
        raise ValueError(sys.argv[1])
