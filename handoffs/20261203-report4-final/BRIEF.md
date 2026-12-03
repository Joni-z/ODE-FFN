# Report4: rewrite as the final report

3 Dec 2026 · Implementer: Codex worker · Reviewer: Claude · **Due 4 December.** Work for at most 2.5 hours, then report what exists.

## Goal

`reports/report4/` becomes the last report of the project: one question, one line of argument, every number checked by `verify_report.py`. The old main line ("the gap comes from width and from SwiGLU's gate") is wrong as a conclusion and goes. The user finalizes the report. Do not mark it final.

## Format

- Title "ODE-FFN: Final Report", subtitle "What does a hidden ODE add to an FFN?", author Zhizhe Zhang, NYU Shanghai, 4 December 2026. Same LaTeX style as now.
- **Three main pages**, then at most **four supporting pages** (Report 3 had 3 + 4). Margins at least as large as now, no smaller fonts. If the text does not fit, shorten it and report what you cut.
- Plain, short English. Define every model name at first use. One idea per paragraph. Three decimals for scores. No claim beyond this brief and the evidence it names.

## Structure and the claims that may be made

Evidence index: `docs/report4/ode-properties/README.md` (read it fully first), `derivations.md`, `protocol.md`, `literature.md` in the same folder, `STATUS.md`, and the docs folders linked there.

1. **Question and answer (half a page).** Question: what does an ODE hidden in an FFN add to a flow-matching image model, and is the trained block really an ODE? Answer in four sentences: (a) no ODE block tested beats native SwiGLU at 160 epochs (24.304); (b) a linear ODE operator adds no function, and its training benefit is a larger effective learning rate; (c) some blocks trained with one Euler step are provably not ODE flows, and no fold was found in the block trained with four midpoint steps, which is not a proof that it is one; (d) on synthetic data there is no robust ODE lead once every model gets a tuned learning rate.
2. **Earlier questions (half a page).** The professor's sharing question and the equal-compute comparison: shorten the present Sections 2 and 3, keep their registered verdicts and their tables in the supporting pages.
3. **A linear operator adds no function but changes training (one page).**
   - P1: `W_out (I+P₂) σ((I+P₁) W_in x)` is an ungated MLP of the same width. One-line proof. E1: R1 collapses with a largest velocity change of 2.6e−6 and an FID10k change of −0.044, from 4,723,200 to 1,843,200 FFN parameters per block.
   - N1, the same MLP trained without P: 30.852 against R1's 27.038 at epoch 160, a difference by the plan's rule.
   - Controls: N1i starts from R1's exact initial function and is worse than N1 at epoch 100 (45.266 against 41.852), so initialization is not the cause. N1i-4x (FFN learning rate times 4) reaches 25.721 at epoch 160, better than R1 by 1.317. R1-4x is 0.070 from N1i-4x at epoch 100. S4 (native SwiGLU times 4) is 0.559 worse than native at epoch 100 and stopped.
   - E7: κ equals its value for random gradients (ratio 1.027), and the factors enlarge the function-space step by 2.7 to 3.2 times, equivalent to a multiplier of about 3. Say that the 50-step restarts did not lower the held-out loss faster.
   - Conclusion: R1's advantage over N1 was an effective learning rate, for the factors tested. Positioning: linear overparameterization is known (Arora et al.; ExpandNets; RepVGG and its FFN variants in `literature.md`). The theorems are not new.
4. **Is the trained block an ODE? (one page).**
   - P3 in one sentence with its hypotheses, and P8's Euler statement. No claim of novelty. Full proofs are in the repository, with the link.
   - S1: the train-by-inference table (Ring8 and Product16, Euler 1, midpoint 1, 2, 4, 8). The registered prediction held in all eight cells it covers.
   - E3 and E3b: folds of K1 by epoch, none in M4 at any step, and K1-4x (22 of 24 flows, 2,094 of 6,144 tokens at epoch 100). Say that W1 never folds although it is trained with one Euler step, so the solver alone does not explain folding.
   - One sentence each: E4 (removing diag(P) leaves FID10k at most 1.0 above the original, and volume change is a by-product), E5 (orders 1, 2 and 4 within 0.3), E2 (K1 and M4 use their nonlinearity: FID10k rises by 54.693 and 81.346 when the flows are replaced by their best linear maps).
5. **Comparison with SwiGLU and its limits (half a page).** The epoch-160 table (native, G2, W3, T, N1i-4x, W2, R1, M4, K1, R4, K8, W1, N1). One paragraph that says all of these except N1i-4x were trained at 5e−5 and that blocks with dense operators take about twice the function-space step of SwiGLU (E7b), so differences at one learning rate are not differences of architecture alone. S2 and S2b: on Ring8 the reading depends on how the best cells are chosen (0.848 on the confirmation stream, 1.008 on the selection stream) and no ODE lead is claimed, on Product16 the ordinary models lead (1.182 and 1.188).
   - **K1-4x:** one short paragraph. It reached 34.688 at epoch 100, the lowest of any model at that epoch, 0.936 better than N1i-4x, and stopped because the registered limit was 1.0. Against R1-4x, which has the same shell and rate and no ISRU response, it is 1.006 better at epoch 100. **This second contrast was not registered and was computed after the results were seen.** It is one seed, at epoch 100, among seven arms screened. Write this paragraph so that a later continuation to epoch 160 can replace it. Keep it in its own file `data/k1-4x.tex`.
6. **Limitations and conclusion (a quarter of a page).** One seed for every training; one learning-rate grid with few values; FID at matched epochs and not at convergence; FID10k noise measured on two models only (standard deviation 0.080 and 0.195); the synthetic models are small; the proofs were checked by an independent agent and not formalized. Conclusion: the mechanism is clear, and no ODE advantage was found. State what would refute it.

**Corrections to the present text.** Delete or qualify: that the gap belongs to width or to the gate; that "the ODE block computes no more than an ordinary FFN" as a result and not a hypothesis; that the response "contributes nothing" without naming the rate 5e−5; every statement that removing the response at width 3071 tells about ISRU.

## Supporting pages

Tables: epoch-160 and epoch-100 FIDs of all CelebA models, the learning-rate controls, S1, S2b (confirmation table), the sharing and equal-compute tables that exist. Figures: the existing CelebA FID figure brought up to date with N1, N1i-4x and K1-4x, and one new figure of folded flows and ‖P‖ against epoch for K1 and K1-4x. A short reference list taken **only** from `literature.md` (opened and quoted there), with the two textbook sources marked as not verified and no others added.

## Scope

`reports/report4/` and `handoffs/20261203-report4-final/round-1-report.md`. Do not touch `reports/report1` to `report3`, evidence folders, `STATUS.md`, `task_plan.md` or `notes.md`. Update `reports/report4/README.md` for the new content.

## Requirements

1. `verify_report.py` recomputes every number of the main text from a raw JSON or CSV in the repository. New sources are `docs/report4/ode-properties/*.csv|json`, `docs/celeba128-n1-20261202/`, `docs/celeba128-overparam-20261203/`, `docs/celeba128-lr-controls-20261203/`, `docs/celeba128-k1-4x-20261203/`. The final line states how many numbers match. A number that cannot be traced is removed from the text.
2. `bash reports/report4/build.sh` and the verifier pass. Look at every rendered page.
3. Say in the report which numbers or sentences you could not support.

## Limits

Mac only. No training, no SSH, no new experiments. Do not commit, push or merge.

## Stop conditions

Ask the coordinator, or stop with `STATUS: BLOCKED` and numbered questions, if a number in this brief disagrees with the evidence, or the page limit cannot be met.

## Report

The format in `handoffs/README.md`, as `round-1-report.md` in this folder.
