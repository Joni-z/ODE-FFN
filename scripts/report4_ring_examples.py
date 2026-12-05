"""Replay paired Ring8 examples from frozen CPU solver checkpoints and check the original bank."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(raw, dest):
    repo = Path(__file__).resolve().parents[1]
    manifest = json.loads((repo / 'docs/report4/ode-properties/ladder.json').read_text())
    sys.path.insert(0, str(repo / "studies/ode_properties_20261202/ladder"))
    import ladder

    ladder.RAW = raw.resolve()
    bank = ladder.banks("Ring8")
    source = ladder.torch.from_numpy(bank["source_0"])
    rows = []
    samples = {}
    for cell, depth in [('euler1', 1), ('euler1', 32), ('midpoint4', 4), ('midpoint4', 32)]:
        record, = (r for r in manifest['checkpoints'] if r['task'] == 'Ring8' and r['train'] == cell
                   and r['step'] == 20000 and r['inference_n'] == depth)
        path = raw / record['arrays']
        weights = raw / 'training/s1/gmm_ring8_2d' / ('state_' + cell) / 'seed000/checkpoints/step_0020000.pt'
        assert digest(path) == record['arrays_sha256'] and digest(weights) == record['checkpoint_sha256']
        name = f'{cell}_n{depth}'
        model = ladder.trained("Ring8", cell, record["step"], depth)
        with ladder.torch.inference_mode():
            replay = ladder.base.train.generated_samples(model, source, manifest["outer_heun_steps"]).numpy()
        with np.load(path, allow_pickle=False) as archive:
            assert np.array_equal(replay, archive["samples"][0]), name
        samples[name] = replay[:1024].copy()
        print(f"{name}: {len(replay)} CPU samples exactly match the archived bank", flush=True)
        assert samples[name].shape == (1024, 2) and np.isfinite(samples[name]).all()
        rows.append(dict(key=name, cell=cell, depth=depth, arrays=record['arrays'],
                         arrays_sha256=record['arrays_sha256'], checkpoint_sha256=record['checkpoint_sha256'],
                         confirmation_sha256=record['confirmation_sha256'],
                         full_replay_sha256=hashlib.sha256(replay.tobytes()).hexdigest(),
                         coordinates_sha256=hashlib.sha256(samples[name].tobytes()).hexdigest()))
    assert len({r['confirmation_sha256'] for r in rows}) == 1
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / "ring-examples.csv"
    columns = ["source_index", *(key + "_" + axis for key in samples for axis in ("x", "y"))]
    matrix = np.column_stack([np.arange(1024), *samples.values()])
    np.savetxt(out, matrix, delimiter=",", header=",".join(columns), comments="",
               fmt=["%d", *(["%.9g"] * (len(columns) - 1))])
    meta = dict(task='Ring8', update=20000, bank=0, slice_start=0, slice_stop=1024,
                outer_heun_steps=manifest['outer_heun_steps'], weights=manifest['weights'],
                source='docs/report4/ode-properties/ladder.json', rows=rows, csv_sha256=digest(out),
                replay_bank_size=len(source), replay="CPU, identical to original bank in every coordinate")
    (dest / 'ring-examples.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    main(args.raw, args.dest)
