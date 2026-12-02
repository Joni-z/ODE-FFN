"""Submit only specified inference/measurement jobs; persist exact arguments and allocation limits."""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

OPS=Path('/scratch/zz5070/ODE_FFN/operations/ode-insight-20261202')

LEDGER=OPS/'ledger-r3'


def submit(name,seconds,args,dependency=None):
    ledger=LEDGER
    ledger.mkdir(exist_ok=True)
    path=ledger/(name+'.json')
    minutes=math.ceil(1.5*seconds/60)
    command=['sbatch','--parsable','--constraint=a100',f'--time={minutes}',f'--job-name=in3-{name}',
             f'--output={OPS}/%x-%j.out']
    if dependency:
        command.append('--dependency=afterok:'+dependency)
    command.extend(['studies/ode_insight_20261202/job.sh',*args])
    with path.open('x') as f:
        job=subprocess.check_output(command,env=dict(os.environ,SBATCH_ACCOUNT='torch_pr_637_tandon_advanced'),text=True).strip()
        json.dump(dict(job=job,projected_seconds=seconds,minutes=minutes,command=command),f)
    print(name,job,minutes,flush=True)


if __name__=='__main__':
    probe=json.loads((OPS/'probe.json').read_text())
    if sys.argv[1]=='bank':
        submit('bank',46+probe['elapsed_s']*2,['bank'])
    elif sys.argv[1]=='operators':
        for arm in ('K1','R1','W1','W2','W3','T','T2'):
            n=7 if arm=='T2' else 9
            # Dense probe bounds the factored (rank 192) and diagonal cases.
            n_op=12 if arm=='W1' else 24
            spectral=probe['dense_svd_s']+probe['dense_eig_s']
            work=n_op*n*spectral if arm in ('K1','R1','W1') else n*spectral
            load=probe['K1']['load_s']*(2 if arm=='R1' else 1)*n
            submit('A-'+arm,46+load+work,['operators',arm])
        submit('bank',46+probe['elapsed_s']*2,['bank'])
    elif sys.argv[1]=='pilots':
        bank=json.loads((LEDGER/'bank.json').read_text())['job']
        for label in ('K1','W3','W2'):
            for kind,script in ([('B','flow'),('C','consistency')] if label!='W2' else [('B','flow')]):
                args=[script,label]+(['100'] if kind=='B' else [])+['pilot']
                submit('pilot-'+kind+'-'+label,46+8*probe['elapsed_s'],args,bank)
        for k in (1,8):
            submit(f'pilot-FID-{k}',46+16*probe['elapsed_s'],['fid',str(k),'pilot'])
    elif sys.argv[1]=='full':
        for label in ('K1','W1','W2','R1','W3','T','T2'):
            parent={'W1':'K1','R1':'K1','T':'W3','T2':'W2'}.get(label,label)
            for kind,script in ([('B','flow'),('C','consistency')] if label in ('K1','W3') else [('B','flow')]):
                pilot=OPS/'raw'/f'pilot-{kind}-{parent}{"-100" if kind=="B" else ""}.json'
                if not pilot.is_file():
                    continue
                seconds=json.loads(pilot.read_text())['last_point_s']
                epochs=([100,120] if label=='T2' else [100,120,160] if label=='W2' else [100,160]) if kind=='B' else [160]
                for e in epochs:
                    name=f'{kind}-{label}-{e}'
                    if not (LEDGER/(name+'.json')).exists():
                        submit(name,46+seconds*32*5,[script,label]+([str(e)] if kind=='B' else []))
        for k in (1,8):
            pilot=OPS/'raw'/f'pilot-FID-{k}.json'
            if pilot.is_file() and not (LEDGER/f'FID-{k}.json').exists():
                record=json.loads(pilot.read_text())
                overhead=json.loads(Path('docs/celeba128-ablation-20261130/timing.json').read_text())['arms']['swiglu']['fid_overhead_seconds']
                submit(f'FID-{k}',46+record['cold_batch_s']+39*record['warm_batch_s']+overhead,['fid',str(k)])
