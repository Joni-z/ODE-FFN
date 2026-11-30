STATUS: BLOCKED

At **10:50:14 UTC**, the general-GPU duplicate had waited **6 h 00 min 47 s**. Both K1 jobs were still pending with zero GPU time. **E0 remains `PENDING`.** There is no K1 FID to compare with 27.789. Both requests remain queued.

| Job | GPU request | State | Time queued |
|---|---|---|---:|
| `25130927` original | L40S | `PENDING` | 9 h 05 min 47 s |
| `25146896` duplicate | A100, H100, H200, L40S, RTX6000 or B200 | `PENDING` | 6 h 00 min 47 s |

## Changes

- [E0.json](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/E0.json) records both job IDs, constraints, submission times and queue states at the deadline.
- [README.md](/Users/mr.z/Projects/ODEFFN-worktrees/20261130-celeba-width-m0/docs/celeba128-width-20261130/README.md) records the duplicate’s receipt path and the pending gate.
- Created `e0/dense-k1-round2.submission` under the width study’s Torch operations directory to record the duplicate ID. No repository code changed. `readiness.json` covers CPU/CUDA checks only and retains `PASS`.

## Checks

| Command | Exit | Key output |
|---|---:|---|
| `sbatch --parsable --time=50 --job-name=m0w-e0-k1-any` with the width wrapper’s directives on stdin | 0 | `25146896` |
| `TZ=UTC sacct -X -nP -j 25130927,25146896 -o JobID,State,Start,ElapsedRaw` | 0 | Both `PENDING`, start `Unknown`, elapsed `0` |
| `squeue -h -j 25130927,25146896 -o "%i %T %f %R"` | 0 | Original `l40s`; duplicate `a100\|h100\|h200\|l40s\|rtx6000\|b200` |
| `git diff --check` | 0 | Clean |

## Questions

1. May I monitor these same two jobs beyond the six-hour limit and collect the first completed K1 replay?

## Notes

The duplicate uses the original source, checkpoint, seed, sampler and reference. Its separate receipt directory preserves both scores if both jobs start. No job was cancelled and no 160-epoch run was submitted.