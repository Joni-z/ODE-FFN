"""Profile registered shapes at three concurrent, single-thread CPU processes."""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
import subprocess
from ladder import (CELLS, DEPTHS, HERE, RAW, banks, base, checkpoint, model_for, np,
                    read, reference, torch, write)
from folds import step_signs


def measure(i):
    task = "Ring8"
    shared, _ = reference(task)
    assets = banks(task)
    torch.manual_seed(0)
    src = torch.from_numpy(assets["source_0"])
    original = torch.load(checkpoint(shared, 20000), weights_only=False, map_location="cpu")
    train_times, bank_times, fold_times = {}, {}, {}
    for cell in CELLS:
        m = model_for(2, cell)
        opt = base.ProjectionOptimizer(m, "adamw", 0.0003)
        x, t = src[:512], torch.linspace(0, 1, 512)[:, None]
        durations = []
        for j in range(12):
            before = time.monotonic()
            opt.zero_grad(set_to_none=True)
            m(x, t).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1)
            opt.step()
            if j > 1:
                durations.append(time.monotonic() - before)
        train_times[cell] = float(np.median(durations))
    nflows = len(list(m.ode_layers()))
    for method in ("euler1", "midpoint4"):
        bank_times[method], fold_times[method] = {}, {}
        for n in DEPTHS:
            m = model_for(2, method, n)
            base.train.restore_model(m, original)
            m.eval()
            before = time.monotonic()
            out = base.train.generated_samples(m, src, 4)
            bank_times[method][n] = (time.monotonic()-before) * 32
            assert torch.isfinite(out).all()
            layer = next(iter(m.ode_layers()))[1]
            p = layer.operator().detach().double()
            hidden = torch.linspace(-2, 2, 128 * p.shape[0]).reshape(128, -1)
            before = time.monotonic()
            step_signs(hidden, p, method == "euler1", n)
            fold_times[method][n] = (time.monotonic()-before) * 8 * nflows
    write(RAW / "probe" / f"worker-{i}.json", dict(
        seconds_per_update=train_times, seconds_per_heun128_bank=bank_times,
        seconds_per_1024_states_all_flows=fold_times, layers=nflows))


def profile():
    cmd = [sys.executable, "-B", str(HERE/"probe.py")]
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda i: subprocess.run(cmd+[str(i)], check=True), range(3)))
    rows = [read(RAW / "probe" / f"worker-{i}.json") for i in range(3)]
    def median(*keys):
        values = rows
        for key in keys:
            values = [v[key] for v in values]
        return float(np.median(values))
    train = sum(median("seconds_per_update", cell)*20000 for cell in CELLS)
    evals = 0.
    for cell in CELLS:
        group = "euler1" if cell == "euler1" else "midpoint4"
        for n in DEPTHS:
            evals += 3*(8*median("seconds_per_heun128_bank", group, str(n)) +
                        median("seconds_per_1024_states_all_flows", group, str(n)))
    # Two tasks at three concurrent workers, plus 30% for training diagnostics,
    # pool sorting, verification, uneven final jobs and the second task's dimension.
    hours = (train + evals)*2*1.30/3/3600
    output = dict(probe_wall_seconds=time.monotonic()-start, workers=3, threads_each=1,
                  training_worker_seconds_one_task=train, eval_worker_seconds_one_task=evals,
                  overhead_multiplier=1.30, projected_wall_hours=hours, limit_hours=12,
                  decision="stop" if hours > 12 else "run")
    write(RAW / "probe/projection.json", output)
    print(output, flush=True)


if __name__ == "__main__":
    measure(int(sys.argv[1])) if len(sys.argv) > 1 else profile()
