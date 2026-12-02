"""Track only this study's allocations; release measured jobs as probes finish."""
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path
from submit import OPS, LEDGER

def snapshot(historical=False):
    jobs={'probe':'25379433'} if historical else {}
    folder=OPS/'ledger' if historical else LEDGER
    for path in sorted(folder.glob('*.json')):
        jobs[path.stem]=json.loads(path.read_text())['job']
    out=subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(jobs.values()),
                                 '-o','JobIDRaw,State,ElapsedRaw,ExitCode,NodeList,AllocTRES,Account'],text=True)
    states={parts[0]:dict(zip(('job','state','elapsed','exit','nodes','tres','account'),parts))
            for line in out.splitlines() if (parts:=line.strip().split('|')) and len(parts)==7}
    return {name:states.get(job,dict(job=job,state='SUBMITTED')) for name,job in jobs.items()}


def watch():
    last=None
    while True:
        state=snapshot()
        summary={name:row['state'] for name,row in state.items()}
        if summary!=last:
            with (OPS/'events-r3.jsonl').open('a') as f:
                f.write(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=state))+'\n')
            print({k:list(summary.values()).count(k) for k in set(summary.values())},flush=True)
            last=summary
        failed={name:row for name,row in state.items() if row['state'] not in
                ('SUBMITTED','PENDING','RUNNING','COMPLETED','COMPLETING','CONFIGURING')
                or (row['state']=='COMPLETED' and row['exit']!='0:0')}
        if failed:
            print('Inspect failed allocations before submitting further work:',failed,flush=True)
            return 1
        if all((OPS/'raw'/f'A-{m}.json').is_file() for m in ('K1','R1','W1','W2','W3','T','T2')):
            subprocess.run([sys.executable,str(Path(__file__).with_name('submit.py')),'full'],check=True)
        if len([n for n in state if n.startswith(('B-','C-','FID-'))])==19 and set(summary.values())=={'COMPLETED'}:
            (OPS/'accounting-r3.json').write_text(json.dumps(state,indent=2)+'\n')
            return 0
        time.sleep(45)

if __name__=='__main__':
    sys.exit(watch())
