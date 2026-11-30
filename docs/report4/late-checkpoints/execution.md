# Late Ring8 checkpoints

[All 12 rows at full precision](results.csv) · [Receipts, checksums and configurations](results.json) · [Registered protocol](protocol.md)

## Evaluation

Each checkpoint used the eight archived confirmation banks from stream 2026111800. We restored the native model, including its nonpersistent buffers, and passed each bank of 4,096 sources to the original Heun128 sampler. The midpoint model used four internal steps on every field call. Bank SW2 sorts projections within each bank. Pooled SW2 sorts all 32,768 generated points against all 32,768 targets on the same 256 directions.

The scoring script calls the checkout's `state_evaluate` adapter, `restore`, `generated_samples` and `sliced_w2`. Each checkpoint has a raw `generated.npy` (bank, point, coordinate) and a `score.json` under `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/late-checkpoints-20261201/<model>/<step>/`. Each receipt identifies the checkpoint, sampling assets, code, host, process and start/end times. The CSV numbers retain Python's round-trip precision.

## Input identity

The confirmation NPZ has SHA256 `75a3243833602e3f7a9e38b35a2ba1283f8c1d40dfed12e6589b441bf2fa9990`. Its archive manifest and the published equal-compute results identify the same bytes. The evaluator also checked each array against the manifest. The original manifest names an older home-directory path. The scorer opens the same bytes at their current location under `coefficient-20261116/assets/`.

All five midpoint files match the sharing study's training receipts. At 20k, the recorded SHA256 is `34e53f4dff2545ef8cafbc38ffcff0ea7218e0585075fccd2bda9ddf66527672` for the specified retrain and `7944d4b6ba3be92e8d1282ccfd259935d2b94263e37b63a145e8e3fc17ff621e` for the original file used in the published comparison. The two training configurations record different archive paths and checkpoint intervals. The sharing study binds both files in one receipt and reports that all state entries except the configuration hash match. This check reads both files again and compares model tensors and runtime buffers byte for byte. The scored samples come from the retrain.

Both ordinary endpoints match the hashes in the published results and the continuation receipts. For the five earlier ordinary checkpoints, we found no published per-file digest. The scorer verifies each checkpoint's embedded step, configuration and dataset-manifest hash, then records its SHA256.

## Commands

Run from `/Users/mr.z/Projects/ODEFFN-worktrees/20261201-late-checkpoints`, base commit `165bd0dd340c68498f1aa59bd7aa918c9fdb6a15`. The Mac mini ran on CPU. The scoring phases use up to three workers with one Torch thread and one BLAS thread per worker. The check runs serially. Scoring creates a raw directory only for a new cell. The two scoring commands reproduce a fresh run. For the interrupted run recorded here, the additional recovery command was `"$P" -B -u "$S/score.py" late --remaining`. The final check verifies existing outputs in place.

```sh
P=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
S=studies/muon_pd_20261102/late_checkpoints_20261201
"$P" -B -u "$S/score.py" endpoints
"$P" -B -u "$S/score.py" late
"$P" -B "$S/check.py" --write
"$P" -B "$S/check.py"
```

## Execution notes

The first endpoint phase returned 0. The first late-checkpoint phase returned 1 after saving the 16k, 17k and 18k midpoint samples. When a worker took a second cell, it called `set_num_interop_threads(1)` a second time. PyTorch rejected the call before inference. Six empty cell directories remained. We changed the worker to set inter-op threads only if needed and ran the six remaining cells. The scorer checked the completed sample hashes before skipping them and refused to write to any nonempty output directory. Both source versions are identified per receipt. The first version is preserved under `late-checkpoints-20261201/sources/` in the raw archive. The input banks, model restoration, sampling and metric code are identical across the two invocations.

## Timing and verification

Host `Zzzs-Mac-mini.local` (Macmini9,1, 8 cores, 16 GiB), macOS 27.2.1, arm64, PyTorch 2.10.0 and NumPy 2.2.6. Initial 1-, 5- and 15-minute load averages were 4.37, 1.98 and 1.51. The three endpoint cells took 48.3 seconds of wall time, the next three 65.3 seconds, and the six remaining cells 59.9 seconds. From first to last cell, including the interruption and time between commands, scoring spanned 06:55:57 to 07:00:08 on 1 December 2026 (UTC+08), or 251.1 seconds. Wall times use the earliest start and latest finish among each group's receipts.

All three published endpoints reproduced exactly for pooled SW2 and for each of their eight banks. The 20k midpoint comparison found 28 model tensors and one runtime buffer byte-identical to the published checkpoint. The NumPy check projected the saved coordinates onto each direction in float64, sorted them, and accumulated squared differences independently of the PyTorch metric. Across 12 checkpoints, the maximum deviation was `4.16e-17` for pooled SW2 and `1.11e-16` for the 96 individual bank scores (tolerance `1e-12`). The collection and independent check took 11.58 seconds and exited 0.
