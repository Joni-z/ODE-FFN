# Review: CelebA128 width M0 (W1, W2 and W3)

30 Nov 2026 · Reviewer: Claude · **Verdict: accept**

Round 1 delivered the arms, checks, preflights and launcher, and stopped because the dense K1 E0 was still queued. Rounds 2 and 3 only waited on that job. I interrupted round 3 to free the Codex conversation for the sharing study and finished E0 myself.

## What I checked

- **`ffn.py`:**
  - `ISRU_DLayer` takes an optional `operator`. With none it builds the same `nn.Linear` as before, so `isru_d` is unchanged.
  - W1 (`SharedFlowFFN`) registers one layer as `ode1` and exposes it as `ode2` through a property. The state dict holds one operator per block.
  - W2 passes `nn.Sequential(Linear(w, 192), Linear(192, w))` as the operator. The drift is U(Vᵀ q(y)) on the full-width state, not the reduced-state form.
  - W3 uses a vector `p` initialized uniformly on (−1/√w, 1/√w).
  - Each arm refuses any width other than its registered one. All construction stays inside `fork_rng`.
- **`util/misc.py`:** the three arms write `operators-0000.pt` once, before the first update, with a no-overwrite link. Later stages refuse to resume without it.
- **Launcher, stage script and collector:** a `Study` record selects the arms, counts, operations directory and wrapper. The gates are the ones R1/R4 used. The `results` phase stays bound to R1/R4.
- **Old study protected:** the R1/R4 receipts are bound to the source at `9bb73f5`. With the new `ffn.py` their source-hash checks fail before anything is written or submitted, which is the intended behaviour.
- **Legacy comparison is real:** under the legacy probe, `ffn`, `denoiser`, `main_jit` and `util` are imported from an export of `c21d127`, not from the worktree.

## Reruns

- **Independent restriction check** (my own script, float64): each arm equals dense K1 with the restricted operator. Largest differences: W1 0, W2 4.219e−15, W3 0. W1's gradient equals the sum of the gradients of the two uses to 1.776e−15.
- **All eight CPU scripts** on Mac mini with two threads: every one exited 0, and my `cpu.json` is identical to Codex's.
- **Torch receipts:** I ran `collect_celeba_ablation.py --study width preflight` myself. `readiness.json` and `timing.json` were reproduced byte for byte. `sacct` shows the three preflights and the native E0 as COMPLETED 0:0.
- **Launcher gate:** `validate(WIDTH)` passes on the committed worktree at `7861baa`.

## E0

| Checkpoint | Reference | Replay | Difference | GPU | Job |
|---|---:|---:|---:|---|---:|
| Native SwiGLU | 24.304 | 24.304 | −4.915e−07 | H100 | 25130926 |
| Dense K1 | 27.789 | 27.833 | +0.044 | H200 | 25182116 |

- The two K1 jobs under `tandon_priority` stayed pending for 9.5 and 6.5 hours on a saturated cluster. The user asked to try `tandon_advanced` on 30 November. A new submission of the same script under that account started in 104 seconds on `h200_tandon`.
- I copied its receipt unchanged to the path the collector reads and cancelled the other two jobs while they were pending.
- **The K1 difference is larger than before.** The R1/R4 replay of the same checkpoint on an L40S gave 27.784. Card types therefore differ by about 0.05 FID, ten times the 0.005 I recorded for R1/R4. It is well inside the 0.3 gate and the 1.0 decision margin, and the CPU comparison shows `isru_d` unchanged bit for bit.

## Notes

- **Account.** The launch sets `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`. This overrides the wrapper's directive without changing a hashed file. I verified the override with `sbatch -v --test-only`.
- **Budget.** Time limits are sized for 10.171, 10.105 and 10.291 GPU-h, below the 15 GPU-h cap. The model is conservative: R1 was sized for 9.892 GPU-h and used 5.085.
- **Collector for the results.** The `results` phase does not cover the width study yet. A further Codex round is needed before epoch 160.
- **Operators.** They are recorded at initialization and inside the eight milestone checkpoints, as the plan states.
- **Approval.** On 30 November the user asked for three candidates to be implemented and launched on Torch, and confirmed the plan as designed.
