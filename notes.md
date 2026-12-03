# Notes

Durable facts that the code and the evidence folders do not state in one place. Rules are in [AGENTS.md](AGENTS.md), results in [STATUS.md](STATUS.md).

## Operators

- **Block:** `W_out F2(SiLU(F1(W_in x)))` with `F(y) = y + P q(y)` and `q(y) = y / sqrt(1 + 1.2 y²)`. Code: [ffn.py](ffn.py).
- **Gate as an ODE:** SwiGLU's `g ⊙ v` is one Euler step of `z′ = (g − 1) z` from `z(0) = v`. G2 uses two steps, `((g + 1)/2)² ⊙ v`. Gexp is exact, `exp(g − 1) ⊙ v`.
- The image K8 (frozen diagonal, Taylor order 8) and the synthetic evolving-state ODE are different computations.

## Reading results

- FID50k values 0.05 apart can come from the GPU card alone. FID10k values are compared only within one study, and their noise is unmeasured.
- bf16 has a rounding floor of about 0.7% in relative velocity change. Use float32 for smaller solver effects.
- Single late checkpoints mislead on Ring8. Use registered medians over several checkpoints, and confirm a pattern found afterwards on checkpoints that were not used to find it.
- A response-removed twin tests ISRU only if the flow is active. Measure the update size first.

## Torch

- `ssh torch`; everything lives under `/scratch/zz5070/ODE_FFN/`. The clock is US Eastern and the Mac mini's is China Standard Time.
- Submit with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`, which overrides the account in the script.
- Account, partition and features of a pending job cannot be changed. Cancel and resubmit.
- Torch needs an interactive login by the user. All later commands share that SSH session. Check it with `ssh -O check torch`, which tries no login, and do not poll with new logins when it is gone.
- `sacct -S` takes Torch time. A Mac mini date can lie in the future there and make the query fail.
- Slurm refuses `afterok` on a job that finished a few hours ago, because it has been purged.
- The launcher checks source hashes. Resubmit a failed stage from the frozen checkout it started from.

## Tools

- **Python on the Mac mini:** `local-archive/workspace/.venv-upstream-jit/bin/python` for JiT, `local-archive/workspace/.venv-test/bin/python` for synthetic work and analysis.
- **Orca:** ODEFFN is registered with `kind: folder`. `worker-start --worktree new-child` fails on it, and `orca repo add --kind git` leaves the record unchanged. The user decided on 2 December to leave it as a folder project for now. Until that changes, isolate a worker as described in [handoffs/README.md](handoffs/README.md#workflow).
- The Orca database is not edited by hand.

Earlier notes: [2 December snapshot](docs/history/2026-12-02-before-compaction/notes.md).
