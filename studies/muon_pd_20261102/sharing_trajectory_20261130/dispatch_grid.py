"""Single-use Mac mini dispatcher. Profile first, journal every child, never retry."""
import argparse
import json
import traceback
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

from prepare import GRID, HERE, OUT, WORKSPACE, base, new_json, read_json

PROFILE = ("Ring8","contrast_operator_midpoint4")
PROFILE_STEP = 4000
N = GRID["workers"]
ROOT = HERE.parents[2]


def profile_budget():
    training=read_json(OUT/"training"/PROFILE[0]/PROFILE[1]/"complete.json")
    pilot=read_json(OUT/"evaluation"/PROFILE[0]/PROFILE[1]/f"{PROFILE_STEP:05}"/"result.json")
    assert training["law"]==pilot["law"]==PROFILE[0] and pilot["step"]==PROFILE_STEP
    assert set(pilot["sampling"])=={"original","projected"}
    saved=read_json(OUT/"stage0-reference/reference.json")
    o=pilot["sampling"]["original"]["seconds"]
    p=pilot["sampling"]["projected"]["seconds"]
    overhead=max(0,pilot["seconds"]-o-p)
    # Charge every model the measured Stage0 cost, including the cheaper
    # ordinary controls. Allow 50% for CPU contention and small-job overhead.
    def hours(k):
        serial=20*(training["seconds"]+20*(overhead+2)+10*o+k*p)
        return 1.5*serial/N/3600
    full=hours(10)
    fallback=hours(5)
    return dict(host=socket.gethostname(),device="cpu",workers=N,threads_per_worker=1,
                training_seconds=training["seconds"],original_seconds=o,projected_seconds=p,
                other_seconds_per_checkpoint=overhead+2,worker_contention_factor=1.5,
                frozen_reference_seconds=saved["elapsed_seconds"],projected_full_hours=full,
                projected_fallback_hours=fallback,projected_every=2000 if full<=48 else 4000,
                budget_pass=min(full,fallback)<=48)


def jobs(cadence):
    pairs=[(law,m) for law in GRID["laws"] for m in GRID["models"]]
    for law,m in pairs:
        if (law,m)!=PROFILE:
            yield f"train-{law}-{m}", ["train_cell.py",law,m],OUT/"training"/law/m/"complete.json"
    # Record all field-only checkpoints first, then all 20k endpoints.
    # All cells use the same evaluation schedule regardless of dispatch order.
    for s in [*range(1000,20000,2000),20000,*range(2000,20000,2000)]:
        for law,m in pairs:
            if (law,m)==PROFILE and s==PROFILE_STEP:
                continue
            key=f"eval-{law}-{m}-{s:05}"
            yield key,["evaluate_cell.py",law,m,str(s),"--projected-every",str(cadence)],OUT/"evaluation"/law/m/f"{s:05}"/"result.json"


def main():
    if not (platform.system()=="Darwin" and socket.gethostname().lower().startswith("zzzs-mac-mini")):
        raise RuntimeError("Only the registered Mac mini may run the queue")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-profile-pid",type=int)
    args=parser.parse_args()
    folder=OUT/"queue"
    folder.mkdir(exist_ok=False)
    journal=(folder/"events.jsonl").open("x",buffering=1)
    started=time.monotonic()
    def event(kind,**values):
        print(json.dumps(dict(kind=kind,unix=time.time(),elapsed=time.monotonic()-started,**values)),file=journal)
    pilot_dir=OUT/"evaluation"/PROFILE[0]/PROFILE[1]/f"{PROFILE_STEP:05}"
    if args.wait_profile_pid is not None:
        pid=args.wait_profile_pid
        first=json.loads((pilot_dir/"progress.jsonl").read_text().splitlines()[0])
        assert first["pid"]==pid and first["step"]==PROFILE_STEP
        event("waiting-for-profile",pid=pid)
        while not (pilot_dir/"result.json").is_file():
            if (pilot_dir/"failed.json").exists():
                raise RuntimeError("profile failed")
            os.kill(pid,0)
            time.sleep(10)
    budget=profile_budget()
    new_json(folder/"budget.json",budget)
    if not budget["budget_pass"]:
        event("budget-stop",budget=budget)
        new_json(folder/"terminal.json",dict(completed=[],failed=["budget"],not_started=[k for k,_,_ in jobs(4000)]))
        raise SystemExit("48-hour fallback exceeded")
    tasks=list(jobs(budget["projected_every"]))
    all_keys=[j[0] for j in tasks]
    new_json(folder/"launch.json",dict(pid=os.getpid(),budget=budget,jobs=all_keys,grid=GRID,
             source_sha256={p.name:base.digest(p) for p in HERE.glob("*.py")},
             grid_sha256=base.digest(HERE/"grid.json"),inputs_sha256=base.digest(OUT/"inputs/manifest.json")))
    assert len(tasks)==418 and len(set(all_keys))==len(tasks)
    active={}
    index=0
    ended=[]
    failed=[]
    last_resource=0
    while active or (index<len(tasks) and not failed):
        for key,(process,receipt) in list(active.items()):
            code=process.poll()
            if code is None:
                continue
            ok=code==0 and receipt.is_file()
            event("exit",key=key,pid=process.pid,code=code,receipt=str(receipt),success=ok)
            (ended if ok else failed).append(key)
            del active[key]
        while len(active)<N and index<len(tasks) and not failed:
            key,argv,receipt=tasks[index]
            # Training jobs are ordered first. The last trainings can overlap
            # field checks in other cells, but never their own evaluation.
            if argv[0]=="evaluate_cell.py" and not (OUT/"training"/argv[1]/argv[2]/"complete.json").is_file():
                break
            if receipt.exists() or receipt.parent.exists():
                raise FileExistsError(f"refusing to rerun or overwrite {receipt.parent}")
            log=folder/(key+".log")
            with log.open("xb") as handle:
                child=subprocess.Popen([sys.executable,"-Bu",str(HERE/argv[0]),*argv[1:]],cwd=ROOT,
                        stdout=handle,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            active[key]=(child,receipt)
            event("start",key=key,pid=child.pid,command=argv,log=str(log))
            index+=1
        if time.monotonic()-last_resource>=30:
            pids=[str(child.pid) for child,_ in active.values()]
            readings=subprocess.run(["ps","-p",",".join([str(os.getpid()),*pids]),"-o","pid=,pcpu=,rss=,etime="],
                                    capture_output=True,text=True)
            event("resources",load=os.getloadavg(),workers=list(active),ps=readings.stdout,completed=len(ended))
            last_resource=time.monotonic()
        if active:
            time.sleep(2)
        elif not failed and index<len(tasks):
            if not (OUT/"training"/tasks[index][1][1]/tasks[index][1][2]/"complete.json").is_file():
                raise RuntimeError("missing prerequisite with no running worker")
    new_json(folder/"terminal.json",dict(completed=ended,failed=failed,not_started=all_keys[index:],
                                         seconds=time.monotonic()-started))
    if failed:
        raise SystemExit("Failed tasks: "+", ".join(failed))
    print("queue complete",len(ended),"jobs plus the profile training and 4k evaluation",flush=True)
    with (folder/"collection.log").open("xb") as handle:
        checked=subprocess.run([sys.executable,"-Bu",str(HERE/"collect.py")],cwd=ROOT,
                               stdout=handle,stderr=subprocess.STDOUT)
    event("collection",code=checked.returncode)
    checked.check_returncode()


if __name__=="__main__":
    try:
        main()
    except Exception:
        # Preserve the error separately even if the last stdout write was buffered.
        print(traceback.format_exc(),file=sys.stderr,flush=True)
        raise
