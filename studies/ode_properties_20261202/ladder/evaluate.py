"""Evaluate one whole synthetic task from live weights and the fixed confirmation banks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import time
from ladder import (ARCHIVE, CELLS, DATASETS, DEPTHS, RAW, STEPS, banks, base, checkpoint,
                    np, read, reference, run_folder, torch, trained, write)
from folds import step_signs


@lru_cache(maxsize=1)
def assets(task):
    return banks(task)


def capture_bank(model, source, layers):
    calls = 0
    index = None
    outer = torch.empty_like(source[:128])
    hidden = torch.empty((len(layers), 128, 64), dtype=source.dtype)
    observed = np.zeros((len(layers), 128), dtype=bool)

    def entering(_module, args):
        nonlocal calls, index
        index = calls // 2 if calls % 2 == 0 else None
        if index is not None:
            x, t = args
            assert t[index, 0].item() == index / 128
            outer[index].copy_(x[index])
        calls += 1

    def hidden_hook(flow_idx):
        def store(_module, args):
            if index is not None:
                assert not observed[flow_idx, index]
                hidden[flow_idx, index].copy_(args[0][index])
                observed[flow_idx, index] = True
        return store

    handles = [model.register_forward_pre_hook(entering)]
    handles.extend(layer.register_forward_pre_hook(hidden_hook(i))
                   for i, (_, layer) in enumerate(layers))
    try:
        samples = base.train.generated_samples(model, source, 128)
    finally:
        for handle in handles:
            handle.remove()
    assert calls == 256 and observed.all() and torch.isfinite(samples).all()
    return samples.numpy(), outer.numpy(), hidden.numpy()


def evaluate(args):
    task, cell, step, depth = args
    folder = RAW / "evaluation" / task / cell / str(step) / str(depth)
    folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    model = trained(task, cell, step, depth)
    layers = list(model.ode_layers())
    assert len(layers) == 6
    bank = assets(task)
    sample, outer, hidden = [], [], []
    for i in range(8):
        x, state, internal = capture_bank(model, torch.from_numpy(bank[f"source_{i}"]), layers)
        sample.append(x)
        outer.append(state)
        hidden.append(internal)
    sample = np.stack(sample)
    outer = np.concatenate(outer)
    hidden = np.concatenate(hidden, axis=1)
    names = np.array([name for name, _ in layers])
    operators = np.stack([layer.operator().detach().numpy() for _, layer in layers])
    signs = np.stack([step_signs(y, p, cell == "euler1", depth) for y, p in zip(hidden, operators)])
    full_sign = np.prod(signs, axis=-1, dtype=np.int8)
    assert signs.shape == (6, 1024, depth)
    assert np.isfinite(hidden).all() and np.isfinite(outer).all()
    lengths = np.linalg.svd(operators.astype(np.float64), compute_uv=False)[:, 0]
    target = np.concatenate([bank[f"target_{i}"] for i in range(8)])
    score = base.train.sliced_w2(torch.from_numpy(np.concatenate(sample)).double(),
                                torch.from_numpy(target).double(),
                                torch.from_numpy(bank["directions"]).double())
    witness = {}
    if cell == "midpoint4" and step == 20000 and depth == 4:
        orig, bound = reference(task)
        archive = ARCHIVE / "state-analysis/confirmation" / orig.parent.name
        same = [np.array_equal(s, np.load(archive/f"20000-b{i}.npy")) for i, s in enumerate(sample)]
        assert all(same) and abs(score-bound["pooled_sw2"]) < 1e-12
        witness = dict(banks_bitwise_equal=same, archive_sw2=bound["pooled_sw2"])
    arrays = folder / "arrays.npz"
    with arrays.open("xb") as f:
        np.savez(f, samples=sample, outer_inputs=outer, hidden_inputs=hidden, operators=operators,
                 flow_names=names, step_signs=signs, full_sign=full_sign)
    result = dict(task=task, cell=cell, step=step, depth=depth, pooled_sw2=score,
                  per_flow_norm=lengths.tolist(), per_flow_h_norm=(lengths/depth).tolist(),
                  any_negative_step=(signs < 0).any(axis=-1).sum(axis=-1).tolist(),
                  negative_full_map=(full_sign < 0).sum(axis=-1).tolist(),
                  singular_full_map=(full_sign == 0).sum(axis=-1).tolist(),
                  arrays_sha256=base.digest(arrays), archive_check=witness,
                  bank_sha256=reference(task)[1]["assets_sha256"],
                  checkpoint_sha256=base.digest(checkpoint(run_folder(task, cell), step)),
                  wall_seconds=time.monotonic()-start, pid=os.getpid())
    write(folder / "result.json", result)
    print(task, cell, step, depth, round(score, 6), flush=True)
    return result["wall_seconds"]


def run(task):
    assert all((run_folder(task, c)/"COMPLETE").read_text().strip()=="20000" for c in CELLS)
    jobs = [(task, cell, step, depth) for depth in reversed(DEPTHS)
            for cell in CELLS for step in STEPS]
    before = time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        durations = list(pool.map(evaluate, jobs))
    write(RAW / f"{task}-evaluation-complete.json", dict(rows=len(durations),
          elapsed=time.monotonic()-before, worker_seconds=sum(durations)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DATASETS)
    run(parser.parse_args().task)
