# Review: E1 collapse, E2 linear replacement, E6 FID10k noise

3 Dec 2026 · Reviewer: Claude · Implementer: Codex (Orca `ctx_5f8b0fdb046a`) · **Accepted**

- **Scope.** Only new files in the folders the brief names. Nothing existing changed.
- **Read:** `models.py`, `measure.py`, `fid.py`. `tables.py`, `verify.py`, `queue_jobs.py` and `probe.py` were not read line by line.
- **Rerun by the reviewer:** the portable `verify.py` (exit 0) and the raw replay on Torch (exit 0). The measurements were not rerun.
- **Cost:** 2.579 GPU-hours (cap 6). One job failed (R1's second FID, a torch-fidelity cache reload) and was replaced by a retry that scored only the missing replacement.
- **Manual intervention to note.** For T and T2 the worker renamed torch-fidelity's cached reference-statistics file inside the live jobs' temporary directories before the second score. The scores before and after agree: the two paired changes are +0.019 and −0.001, and T's first score (26.832) equals the archived value. R1 was retried with the original uncached configuration.
- **E6 uses no new seed.** The five blocks are consecutive slices of one seed-0 stream, and the first block reproduces the archived FID10k to 1.6e−4.
- **Readings** were taken by the reviewer from `function.csv` and the execution record: see [the results page](../../docs/report4/ode-properties/README.md).
