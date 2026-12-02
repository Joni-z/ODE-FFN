"""Calibrate and release the two Part 2 waves under the registered budget."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from precision_export import ACCOUNT, OPS, job_records, read

ROOT=Path(__file__).resolve().parents[2]
OUT=OPS/'part2'
PARENT=ROOT/'docs/report4/ode-insight/results.json'
WRAPPER='studies/ode_insight_20261202/part2_job.sh'


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write('\n')


def cells(probe):
    overhead=read(PARENT)['midpoint_control']['budget']['fid_fixed_seconds']
    estimates={}
    for model,t in probe['timings'].items():
        estimates['trajectory-'+model]=(40+64*50/4*t['trajectory_four_steps_s'],['trajectory',model])
        groups=[(50,), (5,10,20)] if model in ('M4','K1') else [(50,5,10,20)]
        for group in groups:
            duration=sum(40*((n-1)*max(t['heun'])+max(t['euler']))+overhead for n in group)
            key='fid-'+model+('-50' if group==(50,) else '-remaining')
            estimates[key]=(duration,['fid',model,*map(str,group)])
    estimates['operators']=(65+216*probe['operator_s'],['operators'])
    estimates['hidden']=(70+160*probe['hidden_64_s']+256*probe['roundtrip_three_tokens_s'],['hidden'])
    return estimates


def plan():
    p=read(OUT/'probe.json')
    jid=(OUT/'probe.job').read_text().strip()
    rec=job_records([jid])[jid]
    if rec['state']!='COMPLETED' or rec['exit']!='0:0' or p['job']!=jid or rec['account']!=ACCOUNT:
        raise ValueError(f'Probe has not passed: {rec}')
    estimates=cells(p)
    attempts=[p.read_text().strip() for p in OUT.glob('probe-startup-*.job')]
    startup=job_records(attempts) if attempts else {}
    projected=(int(rec['seconds'])+sum(int(j['seconds']) for j in startup.values())+sum(sec for sec,args in estimates.values()))/3600
    budget=dict(probe_job=rec, startup_attempts=startup, gpu=p['gpu'], estimates={n:dict(seconds=t,minutes=math.ceil(1.5*t/60),args=args)
                for n,(t,args) in estimates.items()},total_gpu_hours=projected,cap_gpu_hours=8)
    save(OUT/'budget.json',budget)
    print(f'Part 2 projection {projected:.6f} GPU-hours on {p["gpu"]}')
    if projected>8:
        raise ValueError('Projected total exceeds 8 GPU-hours.')


def launch(wave):
    budget=read(OUT/'budget.json')
    if budget['total_gpu_hours']>8 or 'H100' not in budget['gpu']:
        raise ValueError('Budget/GPU does not match calibrated run')
    if wave=='rest':
        parent=read(PARENT)
        for model,target in [('M4',parent['midpoint_control']['fid10k']['4']),('K1',parent['fid10k']['1'])]:
            r=read(OUT/f'fid-{model}-50.json')
            grant=read(OUT/f'fid-{model}-50.job.json')
            state=job_records([grant['job']])[grant['job']]
            if (state['state']!='COMPLETED' or state['exit']!='0:0' or grant['job']!=r['job'] or
                abs(r['fid10k']-target['fid10k'])>.1 or
                r['cuda_rng_start_sha256']!=target['cuda_rng_start_sha256'] or r['gpu']!=budget['gpu']):
                raise ValueError(f'{model}: {r["fid10k"]} vs {target["fid10k"]}, {state}')
    for name,cell in budget['estimates'].items():
        later=name.endswith('-remaining')
        if later!=(wave=='rest'):
            continue
        cmd=['sbatch','--parsable','--constraint=h100','--time='+str(cell['minutes']),
             '--job-name=p2-'+name,'--output='+str(OUT/'%x-%j.out'),WRAPPER,*cell['args']]
        with (OUT/(name+'.job.json')).open('x') as f:
            job=subprocess.check_output(cmd,env={**os.environ,'SBATCH_ACCOUNT':ACCOUNT},text=True).strip()
            json.dump(dict(job=job,command=cmd),f)
        print(name,job,cell['minutes'],'minutes',flush=True)


if __name__=='__main__':
    if sys.argv[1]=='plan':
        plan()
    elif sys.argv[1] in ('checks','rest'):
        launch(sys.argv[1])
    else:
        raise ValueError(sys.argv[1])
