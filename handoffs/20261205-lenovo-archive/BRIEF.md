# Brief: archive the unique Lenovo files on the Mac mini

5 Dec 2026 · Coordinator: Claude · Worker: Codex

The user wants `D:\Research\ODE-FFN` on Lenovo (`ssh lenovo`, Windows, key login works with `-o BatchMode=yes`) removed if nothing valuable is only there. A hash comparison found 14,230 files (8.0 GB) that have no identical copy on the Mac mini. The project rule is to preserve raw runs and checkpoints, so they are copied before anything is deleted. This task copies and verifies. It does **not** delete anything; the coordinator does that after review.

## Inputs (coordinator's scratchpad, read-only)

- `/private/tmp/claude-501/-Users-mr-z-Projects-ODEFFN/1b0b5421-c300-4117-9164-e9c0ed92e1dd/scratchpad/lenovo/lenovo-manifest.tsv`: SHA-256, size and Windows relative path of every file under `D:\Research\ODE-FFN` except `cache\` and `envs\`.
- `.../lenovo/missing.tsv`: the 14,230 entries with no identical file on the Mac mini.

## Do

1. Copy every file listed in `missing.tsv` **except** reproducible tooling: everything under `tools\`, `*.pyc`, `archives\ode-MinGit-*.zip`, `archives\auxiliary-wheels-*.tar`, and `upstream\.git\` (public JiT history). Keep `runs\`, the study folders, `runtimes\`, `repo\` (including its `.git`), `datasets\`, `logs\`, `archives\` (other files), `transfer\` and `analysis-tools\`.
2. Destination: `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/lenovo-final-20261205/`, keeping the relative paths with `/` separators. Use one stream (for example Windows `tar.exe` over ssh) or scp; resume rather than restart if it breaks.
3. Verify every copied file against the manifest SHA-256. Write `MANIFEST.tsv` (hash, size, path) and `README.md` in the destination: what was copied, what was skipped and why, totals, and the verification result.
4. Write `handoffs/20261205-lenovo-archive/round-1-report.md` in the format of `handoffs/README.md`, including totals, any file that could not be copied or did not verify, and the Mac mini free space after the copy.

## Do not

- Delete, move or modify anything on Lenovo. Do not run training or anything heavy there.
- Edit anything in the repository except your round report. Do not commit, push or merge.
- Use more than 12 GB on the Mac mini. Time limit 3 hours; the copy may run slowly.
