# Notes

Durable facts that the code and the evidence folders do not state in one place. Rules are in [AGENTS.md](AGENTS.md) and results in [STATUS.md](STATUS.md).

## Operators

| Name | Definition | Code |
|---|---|---|
| ODE block | `W_out F2(SiLU(F1(W_in x)))` with `F(y) = y + P q(y)` and `q(y) = y / sqrt(1 + 1.2 y²)` | `ffn.py` |
| Taylor order K | `F(y) = Σ_{k≤K} (P D(y))^k y / k!` with `D` frozen at the input | `ISRU_DLayer` |
| Linear factors (R1) | the block without `q`, `W_out (I + P2) SiLU((I + P1) W_in x)`, which merges into a plain MLP | `LinearLayer` |
| Init-matched MLP (N1i) | the plain MLP started from R1's merged initial function | `mlp_init*` arms |
| Gate as an ODE (G2, Gexp) | SwiGLU's `g ⊙ v` as one Euler step of `z′ = (g − 1) z`; G2 takes two steps, Gexp is exact | `ffn.py` |

The image K8 (frozen response, order 8) and the synthetic evolving-state ODE are different computations.

## Reading results

- FID50k values 0.05 apart can come from the GPU card alone. FID10k is compared only within one study.
- bf16 has a rounding floor of about 0.7% in relative velocity change. Use float32 for smaller solver effects.
- Epoch-100 screens have reversed twice by epoch 160. Do not treat a stopped arm as settled.
- On Ring8, single late checkpoints mislead. Use registered medians over several checkpoints.
- A response-removed twin tests ISRU only if the flow is active, so measure the update size first.

## Torch

- Everything lives under `/scratch/zz5070/ODE_FFN/`. Layout and environments are in [docs/development.md](docs/development.md).
- Submit with `SBATCH_ACCOUNT=torch_pr_637_tandon_advanced`, which overrides the account in the script.
- Torch needs an interactive login by the user, and later commands share that SSH session. Check it with `ssh -O check torch`, which tries no login.
- The Torch clock is US Eastern, the Mac mini's is China Standard Time. `sacct -S` takes Torch time.
- Slurm refuses `afterok` on a job finished a few hours ago, because it has been purged. The launcher handles this.
- The launcher checks source hashes. Resubmit a failed stage from the frozen checkout it started from.

## Talk files

- The authoritative final deck is the copy of `presentations/talk.pptx` on the user's MacBook. It was finished by hand, so never regenerate it with `presentations/build.sh`.
- The script is `presentations/talk-script.docx`, English followed by Chinese. The user edits it by hand. Propose script changes in the chat unless the user asks for a file edit.

## Tools

- Python on the Mac mini is `local-archive/workspace/.venv-upstream-jit/bin/python` for JiT and `local-archive/workspace/.venv-test/bin/python` for synthetic work and analysis.
- Orca lists ODEFFN as a folder project, so `worker-start --worktree new-child` fails. Isolate a worker as described in [handoffs/README.md](handoffs/README.md#workflow).
- Do not edit the Orca database by hand.

Earlier notes are archived in [docs/history/2026-12-08-pause](docs/history/2026-12-08-pause/notes.md).
