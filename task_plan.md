# Task plan

Updated 6 December 2026. Results are in [STATUS.md](STATUS.md). Experiments are registered in [EXPERIMENT_PLAN.md](refine-logs/EXPERIMENT_PLAN.md) (CelebA) or in a `protocol.md` beside the evidence, before launch.

## Now

**Final report due 4 December (user, 3 December: "这是最后一个report 都要结了").** No new experimental line is opened. Report4 is rewritten as the final report ([brief](handoffs/20261203-report4-final/BRIEF.md)), then audited independently, then the user finalizes it.

- [x] Report4 rewrite and audit corrections ([review](handoffs/20261203-report4-final/REVIEW.md)).
- [x] Independent claim audit of the draft ([report](handoffs/20261203-report4-audit/report.md)).
- [x] User finalized the talk and Report4 on 6 December; Report4 frozen like Reports 1 to 3 ([record](reports/report4/finalization.json), note in AGENTS.md).
- [x] Addendum 10, 5 December: K1-4x and R1-4x continued to 160 under a registered deviation. A and C negligible, R1-4x beats N1i-4x by 1.487 ([plan](refine-logs/EXPERIMENT_PLAN.md#addendum-10-5-december-continue-k1-4x-and-r1-4x-to-epoch-160-deviation)); Report4 updated ([review](handoffs/20261205-addendum10-report/REVIEW.md)).
- [ ] User: optional MLP at about 12x the FFN rate (about 6 GPU-h), not launched.


**Main line (user, 2 December): a rigorous story.** Every step has a derivation and an experiment that can fail. [Derivations](docs/report4/ode-properties/derivations.md) P1 to P7, [registered experiments](docs/report4/ode-properties/protocol.md) E1 to E6 and S1, [Addendum 6](refine-logs/EXPERIMENT_PLAN.md#addendum-6-2-december-the-shell-without-its-operator-n1-and-a-conditional-swiglu-arm-n2) for the training runs N1 and N2.

| Task | Worker | Worktree under `~/Projects/ODEFFN-worktrees/` | State |
|---|---|---|---|
| Adversarial proof check | Antigravity | `20261201-late-checkpoints` | done, derivations corrected |
| N1 training to epoch 160 | Torch jobs 25419016 to 25419031 from `e420d62` | `operations/celeba-n1-20261202/` | done: 3.814 FID worse than R1 ([result](docs/celeba128-n1-20261202/README.md#results-at-epoch-160)) |
| E3, E4, E5 on checkpoints | Codex `ctx_8752a503c670` | `20261202-celeba-gate-m0` | done ([results](docs/report4/ode-properties/README.md)) |
| S1 solver ladder | Codex `ctx_c0d545a7941b` | `20261130-sharing-equivariance` | done: prediction held in all eight cells it covers ([results](docs/report4/ode-properties/README.md)) |
| E1, E2, E6 on checkpoints | Codex `ctx_5f8b0fdb046a` | `20261202-ode-insight-p1` | done ([results](docs/report4/ode-properties/README.md)) |
| Literature and novelty audit | Claude `ctx_baf1c7153e80` | `20261201-celeba-twin-m0` | done: P1 to P7 are known mathematics; see [literature.md](docs/report4/ode-properties/literature.md) |

- [x] Correct `derivations.md` from the [proof check](handoffs/20261202-odeprop-proofcheck/REVIEW.md), including the composition lemma.
- [x] Review N1 ([review](handoffs/20261202-odeprop-n1-m0/REVIEW.md)) and submit it.
- [x] Apply the registered readings to N1: a difference, N1 worse.
- [x] **Addendum 7** screens at epoch 100: N1i, N1i-2x and N2 stopped, N1i-4x continues to 160 ([table](docs/celeba128-overparam-20261203/README.md#screen-at-epoch-100-3-december)).
- [x] N1i-4x at 120, 140 and 160: a difference against R1, better (−1.530, −1.373, −1.317).
- [x] **Addendum 8**: S4 and R1-4x stopped at the epoch-100 screen ([result](docs/celeba128-lr-controls-20261203/README.md#screen-at-epoch-100-3-december)).
  - M0 accepted ([review](handoffs/20261203-overparam-m0/REVIEW.md)). Launched 3 December from `4be8ddf`, 40 jobs to epoch 100. Read `python -B scripts/collect_celeba_ablation.py --study overparam status`, which also prints the GPU-hours used (cap 18).
- [x] Condition for N2 met: N1 is worse than R1 by the plan's rule.
- [x] Apply the registered readings, then write the story into Report4.

**Insight push, 3 December (user: "继续推insight 发力").** Question: is the hidden operator a learning-rate amplifier? [P9](docs/report4/ode-properties/derivations.md), [E7 and S2](docs/report4/ode-properties/protocol.md), [Addendum 9](refine-logs/EXPERIMENT_PLAN.md#addendum-9-3-december-k1-at-the-larger-ffn-learning-rate-epoch-100-screen).

- [x] E7, effective step size: κ is geometry, the factors enlarge the step about 3 times, the extra step does not help in restarts ([result](docs/report4/ode-properties/README.md#e7-the-operator-is-a-step-size-amplifier-and-the-amplification-is-geometry)).
- [x] S2, synthetic learning-rate grid: CelebA pattern of R1 against N1 not replicated ([result with S2b](docs/report4/ode-properties/README.md#s2-and-s2b-no-robust-ode-lead-once-the-learning-rate-is-tuned)).
- [x] S2b, lower learning-rate factors: Ring8 depends on how the best cells are chosen (0.848 or 1.008), ordinary models lead on Product16, pair prediction unclear.
- [x] K1-4x: 34.688 at epoch 100, −0.936 against N1i-4x, misses the limit of −1.0 by 0.064 and stops ([result](docs/celeba128-k1-4x-20261203/README.md#screen-at-epoch-100-3-december)). Whether to continue is the user's decision.
- [x] E3b, folds and norms of K1-4x: prediction supported, 22 of 24 flows fold at epoch 100 ([result](docs/report4/ode-properties/README.md#e3b-k1-4x-folds-far-more-and-has-the-best-epoch-100-fid)).
- [x] Adversarial check of P9: accepted. P9 corrected, E7a and E7b readings replaced and the paired control E7c added before any measurement ([review](handoffs/20261202-odeprop-proofcheck/REVIEW.md)).

## Deferred or open

- FID10k noise: waits for the user's answer on sampling seeds.
- R1: extracting P as a separate item was deferred by the user on 30 November. ODE insight Part 1 already measured it at the milestones.
- Five uncommitted path fixes stay in the working tree, because one touches the finalized Report3: `docs/development.md`, `reports/report3/verify_report.py`, and three files in `studies/muon_pd_20261102/coefficient_20261116/`.
- Merged worktrees under `~/Projects/ODEFFN-worktrees/` were never removed.

## Closed without completion

- The November analytic-target Heun2048 cohort. The user cancelled its GPU workers on 17 November and nothing is running ([receipt](docs/research-assessments/2026-11-16-ode-mechanism/user-canceled-four-workers-20261117.json)). Do not resume it.

Completed items and earlier plans: [2 December snapshot](docs/history/2026-12-02-before-compaction/task_plan.md).
