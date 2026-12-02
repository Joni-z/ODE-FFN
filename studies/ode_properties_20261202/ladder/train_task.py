"""Complete five seed-0 trainings on one task, with at most three child processes."""
import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from ladder import DATASETS, HERE, RAW, read, write


def run(task, cell):
    log = RAW / "logs" / task / (cell + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with log.open("x") as f:
        proc = subprocess.Popen([sys.executable, "-B", "-u", str(HERE/"ladder.py"), task, cell],
                                stdout=f, stderr=subprocess.STDOUT)
        rc = proc.wait()
    write(log.with_suffix(".json"), dict(pid=proc.pid, returncode=rc,
          wall_seconds=time.monotonic()-start, cell=cell))
    if rc:
        raise RuntimeError(f"{task}/{cell} exited {rc}, see {log}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=DATASETS)
    task = ap.parse_args().task
    assert read(RAW / "probe/projection.json")["decision"] == "run"
    if task == "Product16":
        assert (RAW / "Ring8-evaluation-complete.json").is_file()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda c: run(task, c), ("midpoint8","midpoint4","midpoint2","midpoint1","euler1")))
