# Review: Lenovo small-record archive

5 Dec 2026 · Coordinator: Claude · Worker: Codex (Orca `ctx_ad6e46bbeed9`) · **Accepted**

- The relay to Lenovo moved about 5 KB/s, so the scope was cut to small result and record files (coordinator's reply).
- **Rechecked by the coordinator:** all 3,514 files in `local-archive/workspace/lenovo-final-20261205/MANIFEST.tsv` match their SHA-256 on the Mac mini.
- **Not copied, still only on Lenovo:** 2 `.pth` (one CIFAR-10 JiT checkpoint, 5.2 GB), 1,854 `.pt` synthetic checkpoints (1.5 GB), 411 `.jsonl` training logs (0.26 GB), 184 `.npz` arrays (0.07 GB), plus reproducible tooling, wheels and the CIFAR-10 batches. Deleting `D:\Research\ODE-FFN` is the user's decision.
- **User decision, 5 December: "只删缓存".** The coordinator removed `cache\`, `envs\` and `tools\` from `D:\Research\ODE-FFN` (about 22.8 GB, all reproducible) after checking that no process used them. Everything else stays on Lenovo: 88,001 files, 13.24 GB, including all checkpoints.
