"""Three-factor S2b extension using the accepted S2 CPU trainer and evaluator."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

# Spawned Mac processes inherit a search path containing both S1 and S2 probe.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe import check_models, measure
import evaluate_grid
import grid
import train_grid

NEW_FACTORS = (0.0625, 0.125, 0.25)
ALL_FACTORS = NEW_FACTORS + grid.FACTORS
S2_RAW = grid.RAW
RAW = S2_RAW.with_name("lrgrid-extended")
S2_FILES = ("lrgrid.csv", "lrgrid.json", "lrgrid-execution.md")


def s2_bindings():
    return {name: grid.base.digest(grid.DOC / name) for name in S2_FILES}


def project():
    start = time.time()
    grid.base.verify_sources()
    with ProcessPoolExecutor(max_workers=3) as pool:
        measurements = list(pool.map(measure, range(3)))
    # Estimate a full training and both native-depth streams for each new factor.
    training, evaluation = 0., 0.
    for task in grid.DATASETS:
        score = grid.np.median([m[task]["score_seconds"] for m in measurements])
        for cell in grid.CELLS:
            update, bank = grid.np.median([m[task]["cells"][cell] for m in measurements], axis=0)
            training += 20000 * update * len(NEW_FACTORS)
            evaluation += len(NEW_FACTORS) * len(grid.STEPS) * len(grid.STREAMS) * (8 * bank + score)
    # The S2 verifier took 112 s for 70 cells during independent review.
    # Allow twice that per-cell cost for the 112-cell, one-process replay.
    replay = 2 * 112 * (len(ALL_FACTORS) / len(grid.FACTORS))
    hours = (time.time()-start + (training+evaluation)*1.3/3 + replay)/3600
    result = dict(started_unix=start, probe_seconds=time.time()-start, fresh_trainings=42,
                  verification_cells=112, factors=NEW_FACTORS, threads_each=1, workers=3,
                  measurements=measurements, training_worker_seconds=float(training),
                  evaluation_worker_seconds=float(evaluation), overhead_multiplier=1.3,
                  verification_wall_budget_seconds=replay, projected_wall_hours=float(hours),
                  limit_hours=6, decision="run" if hours <= 6 else "stop",
                  parameters={t: check_models(t) for t in grid.DATASETS}, original_tables=s2_bindings())
    grid.write(RAW / "probe.json", result)
    print({k: result[k] for k in ("fresh_trainings", "verification_cells", "projected_wall_hours",
                                  "limit_hours", "decision")}, flush=True)


def use_extension_root():
    # Each spawned process runs only S2b. All three imported modules bind their
    # output paths at import time. The training/evaluation functions stay unmodified.
    grid.RAW = train_grid.RAW = evaluate_grid.RAW = RAW


def run(task):
    projection = grid.read(RAW / "probe.json")
    assert projection["decision"] == "run" and s2_bindings() == projection["original_tables"]
    if task == "Product16":
        assert grid.read(RAW / "Ring8-evaluated.json")["grid_cells"] == 21
    keys = [(task, cell, factor) for cell in grid.CELLS for factor in NEW_FACTORS]
    start = time.time()
    with ProcessPoolExecutor(max_workers=3, initializer=use_extension_root) as pool:
        trained = list(pool.map(train_grid.train, keys))
    grid.write(RAW / f"{task}-trained.json", dict(grid_cells=len(keys), wall_seconds=time.time()-start,
                                                worker_seconds=sum(trained), completed_unix=time.time()))
    start = time.time()
    checkpoints = []
    for t, cell, factor in keys:
        receipt = grid.read(RAW / "logs" / t / (grid.tag(cell, factor) + ".json"))
        if receipt["status"] == "trained":
            checkpoints.extend((t, cell, factor, step) for step in grid.STEPS)
        else:
            assert receipt["status"] == "failed"
    with ProcessPoolExecutor(max_workers=3, initializer=use_extension_root) as pool:
        durations = list(pool.map(evaluate_grid.evaluate, checkpoints))
    grid.write(RAW / f"{task}-evaluated.json", dict(grid_cells=len(keys), checkpoints=len(checkpoints),
                                                  wall_seconds=time.time()-start,
                                                  worker_seconds=sum(durations), completed_unix=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("probe", *grid.DATASETS))
    stage = parser.parse_args().stage
    if stage == "probe":
        project()
    else:
        run(stage)
