# Review: sharing and equivariance (trajectories, projection, broken-symmetry laws)

30 Nov 2026 · Reviewer: Claude · **Verdict: accept**

Four rounds. Round 1 stopped correctly because the historical target banks would have symmetrized the broken laws (Amendment 1). Round 2 stopped on a float32 rounding order, which round 3 settled. Round 3 was interrupted by me while it was only waiting on the detached queue. Round 4 collected, checked and drew.

## What I checked

- **Laws** (`prepare.py`, `law_spec`): W25 and W50 use weights 1 + 0.25 cos φₖ and 1 + 0.50 cos φₖ, and G30 uses angles φₖ + 0.30 sin φₖ, on radius 3 with the Ring8 variance. This is the protocol.
- **Common random numbers:** the broken laws reuse the Ring8 split generator, seeds and source streams. Only the law changes.
- **Target banks** (Amendment 1): the W50 bank used for scoring has nearest-mode fractions 0.188 to 0.062, against law weights 0.1875 to 0.0625. It is not symmetrized.
- **Field decomposition** (`evaluate_cell.py`, `decompose`): the model and oracle fields are pulled back over complete orbits and averaged, and the code asserts total = preserved + breaking at every evaluation. Model and target asymmetry follow the protocol's definitions.
- **Projection shortcut:** the projected field is integrated on base sources and expanded to the orbit only after a direct check on 16 complete orbits (largest difference 2.323e−13, gate 1e−9).
- **Training:** the five Ring8 20k checkpoints equal the archived ones bit for bit (weights, optimizer and RNG state). Saving checkpoints did not change training.
- **Scope:** only `studies/muon_pd_20261102/sharing_trajectory_20261130/` and `docs/report4/sharing-equivariance/` changed. `protocol.md` is untouched.

## Reruns

On Mac mini:
- `check_targets.py`, `check_replicas.py` and the read-only `verify_collection.py` all exited 0. The table, JSON and three figures were unchanged byte for byte.
- I compared four table rows with their raw receipts (W50 Shared 20k, G30 Stage 20k, Ring8 SwiGLU 14k, W25 FreeISRU 9k): identical.
- I recomputed the pooled SW2 of W50 Shared 20k from the saved samples with separate code: difference 1.249e−16.

## Notes

- **Queue accounting.** The journal has 418 starts and 418 successful exits. One training run and one evaluation had already finished in the timing profile, which gives 20 runs and 400 evaluations.
- **One early process** exited on import before creating a result directory. Its traceback is kept in the raw study directory, and no completed output was overwritten.
- **Decision rules** are applied by `decide.py`, which I wrote. For G30 the ordering condition reduces to A(Ring8) > A(G30), because G has one breaking level. That reading is mine and is stated in the results.
- The interpretation is in [docs/report4/sharing-equivariance/README.md](../../docs/report4/sharing-equivariance/README.md).
