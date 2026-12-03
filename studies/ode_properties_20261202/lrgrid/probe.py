"""Preflight paired weights and estimate all 70 cells at three-way CPU contention."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from grid import (CELLS, DATASETS, DIMS, FACTORS, RAW, STEPS, assets, base, model_for,
                  np, optimizer, reuse, s1, torch, verify_reuse, write)


def check_models(task):
    models = {}
    for cell in CELLS:
        torch.manual_seed(0)
        models[cell] = model_for(DIMS[task], cell)
    reference = models["euler1"]
    for model in models.values():
        for name, value in list(model.named_parameters()) + list(model.named_buffers()):
            if ".ffn." not in name:
                assert torch.equal(value, dict(list(reference.named_parameters()) +
                                               list(reference.named_buffers()))[name])
    for i, block in enumerate(reference.blocks):
        for name, orig in (("first", block.ffn.ode1), ("second", block.ffn.ode2)):
            for cell in ("plain", "linear", "S-R1"):
                assert torch.equal(getattr(models[cell].blocks[i].ffn, name).proj.weight, orig.proj.weight)
        for side in ("w_in", "w_out"):
            a, b = (getattr(models[c].blocks[i].ffn, side).proj for c in ("S-N1", "S-R1"))
            assert a.bias is b.bias is None and torch.equal(a.weight, b.weight)
    return {c: m.parameter_count() for c, m in models.items()}


def measure(_):
    measurements = {}
    for task in DATASETS:
        times = {}
        src, tgt, dirs, _ = assets(task, "selection")
        x = torch.from_numpy(src[0])
        t = torch.linspace(0, 1, 512)[:, None]
        for cell in CELLS:
            torch.manual_seed(0)
            model = model_for(DIMS[task], cell)
            opt = optimizer(model, 1)
            dts = []
            for j in range(18):
                start = time.monotonic()
                opt.zero_grad(set_to_none=True)
                (model(x[:512], t) - x[512:1024]).square().mean().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                opt.step()
                if j >= 3:
                    dts.append(time.monotonic()-start)
            start = time.monotonic()
            base.train.generated_samples(model.eval(), x, 8)
            times[cell] = [float(np.median(dts)), (time.monotonic()-start)*16]
        a, b, directions = (torch.as_tensor(v.reshape(-1, DIMS[task])).double() for v in (src, tgt, dirs))
        start = time.monotonic()
        base.train.sliced_w2(a, b, directions)
        score_time = time.monotonic()-start
        measurements[task] = dict(cells=times, score_seconds=score_time)
    return measurements


if __name__ == "__main__":
    start = time.time()
    base.verify_sources()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(measure, range(3)))
    counts = {t: check_models(t) for t in DATASETS}
    reused = {t: {c: verify_reuse(t, c) for c in ("euler1", "midpoint4")} for t in DATASETS}
    work = 0.
    for t in DATASETS:
        for c in CELLS:
            update, bank = np.median([r[t]["cells"][c] for r in rows], axis=0)
            score = np.median([r[t]["score_seconds"] for r in rows])
            for factor in FACTORS:
                # Include both complete S2 streams, even for the shared checkpoint cells.
                work += (0 if reuse(c, factor) else 20000 * update)
                work += len(STEPS) * 2 * (8 * bank + 2 * score)
    hours = float(work * 1.3 / 3 / 3600)
    result = dict(workers=3, threads_each=1, total_cells=70, fresh_trainings=66, seed=0,
                  timings=rows, seconds_per_cell_fields=["update", "Heun128_bank"],
                  overhead_multiplier=1.3, projected_wall_hours=hours,
                  decision="run" if hours <= 12 else "stop", limit_hours=12,
                  counts=counts, s1_reuse=reused, started_unix=start, wall_seconds=time.time()-start)
    write(RAW / "probe.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("timings", "s1_reuse")}))
