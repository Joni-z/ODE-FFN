"""Sample the trained solver on both fixed Heun128 streams, including Euler folds."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
from grid import (CELLS, DATASETS, DIMS, FACTORS, RAW, STEPS, STREAMS, assets, base, folder,
                  model_for, np, read, reuse, s1, tag, torch, write)
# The legacy training adapter also imports a directory containing evaluate.py.
sys.path.insert(0, str(s1.HERE))
from evaluate import capture_bank
from folds import step_signs


def receipt(task, cell, factor):
    return read(RAW / "logs" / task / (tag(cell, factor) + ".json"))


def model_at(task, cell, factor, step):
    path = folder(task, cell, factor)
    config = path / "config.json"
    ckpt = s1.checkpoint(path, step)
    state = torch.load(ckpt, weights_only=False, map_location="cpu")
    assert state["step"] == step and state["config_sha256"] == base.digest(config)
    cfg = read(config)
    assert state["identity"] == dict(seed=0, dataset=DATASETS[task], model=cfg["models"][0])
    assert state["dataset_manifest_sha256"] == base.digest(s1.WORK / "data/synthetic" /
                                                          cfg["cell"]["data_version"] / "manifest.json")
    for group in ("projections", "aux"):
        assert all(g["lr"] == factor * 3e-4 for g in state["optimizer"][group]["param_groups"])
    model = model_for(DIMS[task], cell)
    base.train.restore_model(model, state)
    return model.eval(), base.digest(ckpt)


def fold_layers(model, cell):
    if cell == "linear":
        return [(f"blocks.{i}.ffn.{side}", getattr(block.ffn, side))
                for i, block in enumerate(model.blocks) for side in ("first", "second")]
    return list(model.ode_layers())


def folds(cell, hidden, operators):
    if cell == "euler1":
        return np.stack([step_signs(y, p, True, 1)[:, 0] for y, p in zip(hidden, operators)])
    assert cell == "linear"
    signs = np.linalg.slogdet(np.eye(64) + operators.astype(float)).sign
    return np.broadcast_to(signs[:, None], (6, 1024)).astype(np.int8)


def evaluate(key):
    task, cell, factor, step = key
    start = time.time()
    model, ckhash = model_at(*key)
    dest = RAW / "evaluation" / task / tag(cell, factor) / str(step)
    dest.mkdir(parents=True, exist_ok=False)
    scores = {}
    for split in STREAMS:
        src, target, directions, asset_hash = assets(task, split)
        sample, hidden = [], []
        measure_folds = split == "confirmation" and cell in ("euler1", "linear")
        for batch in src:
            source = torch.from_numpy(batch)
            if measure_folds:
                layers = fold_layers(model, cell)
                out, _, internal = capture_bank(model, source, layers)
                hidden.append(internal)
            else:
                out = base.train.generated_samples(model, source, 128).numpy()
            sample.append(out)
        generated = np.stack(sample)
        assert generated.shape == target.shape and np.isfinite(generated).all()
        data = dict(samples=generated)
        info = {}
        if measure_folds:
            states = np.concatenate(hidden, axis=1)
            ops = np.stack([layer.proj.weight.detach().numpy() for _, layer in layers])
            signs = folds(cell, states, ops)
            assert states.shape == (6, 1024, 64) and np.isfinite(states).all()
            data.update(hidden_inputs=states, operators=ops, signs=signs)
            info["folds_by_flow"] = (signs < 0).sum(axis=1).tolist()
        if reuse(cell, factor) and split == "confirmation":
            s1dir = s1.RAW / "evaluation" / task / cell / str(step) / str(s1.CELLS[cell])
            with np.load(s1dir / "arrays.npz", allow_pickle=False) as old:
                np.testing.assert_array_equal(generated, old["samples"])
                if measure_folds:
                    np.testing.assert_array_equal(data["signs"], old["step_signs"][:, :, 0])
            info["s1_banks_bitwise_equal"] = 8
        x, y, dirs = (torch.from_numpy(z.reshape(-1, DIMS[task])).double()
                      for z in (generated, target, directions))
        score = base.train.sliced_w2(x, y, dirs)
        path = dest / (split + ".npz")
        with path.open("xb") as f:
            np.savez(f, **data)
        scores[split] = dict(pooled_sw2=score, arrays=str(path.relative_to(RAW)),
                             arrays_sha256=base.digest(path), bank_sha256=asset_hash, **info)
    write(dest / "result.json", dict(task=task, cell=cell, factor=factor, step=step, pid=os.getpid(),
                                   checkpoint_sha256=ckhash, streams=scores, wall_seconds=time.time()-start))
    print(task, tag(cell, factor), step, flush=True)
    return time.time()-start


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=DATASETS)
    task = parser.parse_args().task
    assert read(RAW / f"{task}-trained.json")["grid_cells"] == 35
    start = time.time()
    keys = [(task, c, f, s) for c in CELLS for f in FACTORS
            if receipt(task, c, f)["status"] != "failed" for s in STEPS]
    with ProcessPoolExecutor(max_workers=3) as pool:
        durations = list(pool.map(evaluate, keys))
    write(RAW / f"{task}-evaluated.json", dict(grid_cells=35, checkpoints=len(keys),
                                              wall_seconds=time.time()-start,
                                              worker_seconds=sum(durations), completed_unix=time.time()))
