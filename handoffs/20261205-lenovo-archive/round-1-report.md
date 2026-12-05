STATUS: DONE

## Changes

Archived all **2,635 eligible files (25,129,990 bytes)** from `D:\Research\ODE-FFN` and retained 879 previously verified files (1,622,202 bytes). The complete list of 3,514 payloads (26,752,192 bytes) is in `MANIFEST.tsv`. Every requested file verified.

- Archive directory on the Mac mini: `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/lenovo-final-20261205/`. Created the payload paths listed in `MANIFEST.tsv`, the manifest itself and `README.md`.
- Worktree output: `handoffs/20261205-lenovo-archive/round-1-report.md` only.
- Source inventories: `lenovo-manifest.tsv` and `missing.tsv` under `/private/tmp/claude-501/-Users-mr-z-Projects-ODEFFN/1b0b5421-c300-4117-9164-e9c0ed92e1dd/scratchpad/lenovo/`. Lenovo was read over SSH. Source changes and deletions totaled zero.

## Checks

- `python3 -B verify_revised.py "/private/tmp/claude-501/-Users-mr-z-Projects-ODEFFN/1b0b5421-c300-4117-9164-e9c0ed92e1dd/scratchpad/lenovo" "/Users/mr.z/Projects/ODEFFN/local-archive/workspace/lenovo-final-20261205"` in `/private/tmp/lenovo-archive-20261205.euFhk813` exited 0. Verified 3,514 payloads and 26,752,192 bytes from disk; 0 missing, 0 unexpected, 0 size or SHA-256 mismatches.
- From the archive directory, `awk -F '\t' '{print $1 "  " $3}' MANIFEST.tsv | shasum -a 256 -c --status` exited 0.
- `shasum -a 256 MANIFEST.tsv` exited 0. Digest: `caeaa15d3c3555478a2d00631dd3018d1c3357291495f830381603b61c3bcee1`.
- `df -k "/Users/mr.z/Projects/ODEFFN/local-archive/workspace/lenovo-final-20261205"` exited 0 at 2026-12-05 16:03:07 +0800. The Mac mini data volume had **81,749,616 KiB (77.963 GiB) available** after the copy. `du -sk` reported 36,156 KiB for the archive.

## Questions

None.

## Notes

Coordinator message `msg_b5a840755c75` replaced the bulk-copy brief after the relay delivered 2.14 MB in 394 seconds. The revised scope used the original folder and tooling filters and selected `.json`, `.csv`, `.md`, `.txt`, `.log`, `.py`, `.ps1`, `.yaml`, `.yml` and `.tsv` strictly under 2,000,000 bytes. JSON Lines (`.jsonl`) falls outside this extension list. The interrupted stream left one 2 MiB fragment and one empty partial file. Both were moved to the worker’s local scratch before resuming. The formerly partial Markdown file subsequently verified at its full size.

The two omitted `checkpoint-last.pth` paths share one source SHA-256 and each represents 2,596,444,635 bytes. Lenovo still holds these checkpoints and the other omitted research artifacts. Preserve the source tree pending the owner’s retention decision.

The rows count paths in the coordinator’s `missing.tsv`. Tooling exclusions are counted first and every omitted path appears once. Byte totals count each source path, including duplicates. Cache and environment directories (`cache/` and `envs/`) were outside the original inventory, so their counts and sizes are unknown.

| Omitted category | Files | Source bytes |
|---|---:|---:|
| `.pth` | 2 | 5,192,889,270 |
| `.pt` | 1,854 | 1,533,050,694 |
| Tooling under `tools/` | 7,521 | 282,130,709 |
| CIFAR-10 binary batches (extensionless) | 6 | 186,213,868 |
| `.jsonl`, at least 2 MB | 46 | 131,516,365 |
| `.jsonl`, under 2 MB | 365 | 130,895,846 |
| Auxiliary wheel TAR | 1 | 126,832,640 |
| `.pack` | 6 | 102,594,143 |
| Public history under `upstream/.git/` | 41 | 78,334,364 |
| `.npz` | 184 | 73,103,898 |
| MinGit distribution ZIP | 1 | 39,854,943 |
| `.gz` | 7 | 38,341,768 |
| Extensionless Git indexes | 20 | 8,904,829 |
| Python bytecode outside `tools/` | 634 | 8,552,573 |
| `.bundle` | 1 | 8,341,346 |
| Extensionless Git objects | 3 | 6,207,378 |
| `.pdf` | 19 | 1,343,730 |
| `.idx` | 3 | 208,204 |
| TensorBoard event file (`.0`) | 1 | 112,864 |
| `.rev` | 1 | 21,532 |
| **Total** | **10,716** | **7,949,450,964** |
