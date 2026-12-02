STATUS: DONE

# Blind review of the ODE insight readings (reviewer: claude)

2 Dec 2026. All numbers below were recomputed from the CSV tables with the script at the end. I read `protocol.md`, `execution.md`, `ffn.py`, the eight tables, and five lines of `denoiser.py` (velocity formula). I did not read the excluded files.

## 1. Registered readings

"24 flows" is read as the 24 time-pooled (block, flow) rows of one model at epoch 160.

| Reading | Number | Threshold | Verdict |
|---|---|---|---|
| H1 near-identity | flows with median r < 0.1: K1 0/24, R1 0/24, W1 0/24, W2 0/24, W3 24/24, T 24/24. Median r ranges: K1 0.587–1.365, R1 0.801–2.351, W1 0.495–1.074, W2 0.265–0.647, W3 0.007–0.026, T 0.018–0.080 | ≥ 20 of 24 | **Holds only for the diagonal pair (W3, T). Fails for K1, R1, W1, W2.** T2 has no epoch 160 (0/24 at 120) |
| H2 linear regime | flows meeting both conditions: 0/24 in all six models. ‖q(y)−y‖/‖y‖ is 0.220–0.714 everywhere (minimum 0.220, W3). Fraction \|y\|>1 is below 0.1 in 12–19 of 24 flows | < 0.1 and < 0.1 | **Fails in every model** |
| C, K1 | velocity change at Euler 8: 37.478% BF16, 37.474% FP32; RK4-8 43.266%; FID10k 29.174 → 358.237 | < 1%, no FID change | **Large change: relies on the one-step map** |
| C, W3 | velocity change at Euler 8: 0.699% BF16, 0.046% FP32; no FID measured | < 1%, no FID change | **Small change; "insensitive" only on velocity** |
| Amendment 1 | 4 → 16 steps: velocity 0.781%; FID10k 28.788 → 28.233 (−0.555) | ≤ 5%, within 1.0 | **Solver-consistent** |
| 2A active | median displacement ≥ 0.1 in 24/24 flows (0.604–1.486) | ≥ 20 of 24 | **Active** |
| 2A reversible | median round-trip error 4.287e−3, 6.732e−5, 1.052e−6 at 4, 16, 64 steps | < 1e−3 at 64, decreasing | **Numerically reversible** |
| 2B | D(10), D(20) minus native: K1 −0.294, −0.553; W3 +0.426, −0.453; T −0.244, −0.953; G2 −0.583, −0.293; M4 −0.517, −0.898 | ±1.0 at 10 and same sign at 20 | **No clear difference, all five** |

## 2. Trivial explanations

| Reading | Trivial reason | Control | In tables? |
|---|---|---|---|
| H1 (W3, T pass) | Scale of the parameterization. p starts in ±0.018 and one entry scales one coordinate, so r ≈ \|p\|. Dense P starts with ‖P‖_F/√n = 0.577. The RMS change per entry is similar (K1 0.013, W3 0.019), so the diagonal models did train; they started 50 times smaller. | A diagonal p initialized at r ≈ 0.5, or r at epoch 0 for every model | No |
| H2 (fails) | The ratio is energy-weighted and the activations are heavy-tailed: the median \|y\| is about 0.25 (q differs from y by 3%), but the large entries carry the norm. It would fail for any heavy-tailed hidden state. | Per-entry quantiles of \|y\|, or the output change when q is replaced by the identity at inference | No |
| C, K1 | A step of size 1 with ‖P‖₂ ≈ 3 and r ≈ 1 is far from the flow of its ODE, for any such P. Differences to RK4 fall 43 → 22 → 11 → 6% (if collinear), the first-order pattern. The result follows from H1 failing. | A model trained through a solver | Yes (M4) |
| C, W3 | Near-identity flow (H1): any solver gives y + O(p²). Also the BF16 value is rounding, not solver: precision alone moves the velocity 1.048% (K1 1.073%), above the 1% threshold. | FP32 solve; W3 FID pair | FP32 yes; FID no |
| Amendment 1 | (a) Near-identity flow: excluded by 2A. (b) Midpoint with 4 steps may be converged for any smooth P q(y) of this size, trained through the solver or not. | K1's P under midpoint 4 against 16; M4 with 1 step | No |
| 2A active | Dense initialization alone gives displacement ≈ 0.5, above 0.1. | M4 hidden rows at epoch 0 | No (epoch 160 only) |
| 2A reversible | True of any smooth ODE with enough steps: it tests the solver, not the model. Forward and backward explicit-midpoint errors cancel at leading order (error falls 64 times per 4 times the steps, third order; one-way error is second order), so it understates the one-way error. | One-way error against a fine reference | No |
| 2B none | FID10k noise may exceed the effects; D is not scaled by FID(50). | Seed or sample replicate at fixed steps | No (one same-seed replay: K1 29.079 H100 against 29.174 A100) |

## 3. What the ODE in these blocks does

**Supported**
- W3 and its twin: each flow is a perturbation of 1–8% of the identity, so the block is W_out SiLU(W_in x) to that accuracy. This explains why the response and the solver do not matter there. It is a property of the diagonal parameterization and its initial scale.
- K1, R1, W1, W2: the flows are large (r 0.27–2.35) and q is not the identity on their inputs. Neither H1 nor H2 explains why removing the response changes nothing at width 1200 or 2048.
- K1's block is a learned one-step map. It is 43% (velocity) from the time-1 flow of y′ = P q(y) and collapses when solved finely.
- M4 computes the time-1 flow of its ODE to about 0.8% in velocity at the trained 4 steps (0.832% against RK4-8), with displacement 0.6–1.5. Two steps are not enough (3.588%, FID10k +6.048).
- At the registered thresholds no ODE block changes how easily the generative flow is integrated.

**Only consistent with the data**
- "M4 is solver-consistent because it was trained through the solver": the control (b) above is missing.
- "The M4 flows contract volume": integrated divergence is negative in 23 of 24 flows (median −9.986, about −0.008 per dimension). No other model's trace is tabulated.
- "ODE blocks are slightly easier to integrate": D(20) is below native in 5 of 5 and D(10) in 4 of 5, all under threshold. The two largest gaps at 20 steps are T and M4; K1 and M4 also have the worst FID(50).
- "K1 and R1 learn different operators because of q": distance 1.149 of the initial norm, above each model's own change (0.772, 0.865). There is no same-architecture replicate.

**Not supported**
- "The ODE blocks are near-identity or work in a linear regime" as a general explanation.
- "The learned P defines a meaningful ODE" for the one-step dense models.
- "ODE blocks change the geometry of the generative flow": straightness is 0.9938–0.9942 for all six. Paired over 512 samples, K1 and M4 turn 4.3% and 2.4% more than native (z = 22, 12) and the others differ by under 0.6%. These are detectable and small.
- "M4's trained map is reversible": at its own 4 steps the median error is 4.3e−3, 0.126 in block 0 flow 2, maximum 0.172.

## 4. Problems that could mislead

1. H1 and H2 do not name the model set or say whether rows are pooled over time. W1 has 12 operators and 24 rows.
2. r is ‖P q(y)‖/‖y‖ for ODE models and ‖P y‖/‖y‖ for linear ones. R1's larger r (median 1.486 against 0.918) partly reflects that.
3. H2's two metrics disagree. \|y\| > 1 is a late threshold (q already differs 10% at 0.44). `median_abs_y` is empty on pooled rows.
4. C's 1% threshold sits below the BF16 noise floor. W3 at t = 0.9 is 1.33% in BF16. The FP32 controls ran on H100 and L40S, the BF16 table on A100.
5. C has an FID pair for K1 only, and an FID of 358 is collapse, not a graded measure.
6. Amendment 1 was written after the 2-step FID50k was known (stated). It compares against 4 steps, not a converged solve. The pooled 0.781% hides t = 0.9 (1.486% against about 0.3% elsewhere). FID10k falls monotonically 28.788, 28.333, 28.233 with no noise estimate to judge it.
7. 2A measures displacement on M4 and r on the others; they are compared as if equal. Hidden straightness is 0.950–0.991, so "active" does not mean a curved path. Round trips use 10–12 tokens per flow, in float64, while the model runs BF16.
8. The Jacobian statistic is dominated by the −I/(1−t) term of v = (x_pred − z)/(1−t): √n times the RMS of 1/max(1−t, 0.05) is 1307, against 1245–1247 measured. It is nearly the same for any model and cannot show a difference. (My derivation, with the default `t_eps` of 0.05 in `main_jit.py`.)
9. Tables: T2 stops at epoch 120 and `flow.csv` holds an "N/A" row; tokens per flow differ by block (131,072 or 196,608); `positive_fraction_full` for W2 counts structural zeros; `generative-trajectory.csv` mixes "pooled" rows with samples; G2 is not defined in the protocol.
10. One seed: every difference between two models includes run-to-run variation of unknown size.

Unsure: the "first-order" and "second-order" patterns assume the error vectors are collinear; the tables give only norms against one reference.

## Commands

`cd docs/report4/ode-insight && python3 review.py`, standard library, one thread, with `review.py` being:

```python
import csv, math, statistics as st, collections as C
R = lambda f: list(csv.DictReader(open(f + '.csv'))); F = float
fl = [r for r in R('flow') if r['t'] == 'pooled']
for m in ['K1', 'R1', 'W1', 'W2', 'W3', 'T', 'T2']:
    for ep in ['120', '160']:
        x = [r for r in fl if r['model'] == m and r['epoch'] == ep]
        if not x: continue
        r_ = [F(r['r_median']) for r in x]; q = [F(r['q_minus_y_over_y']) for r in x]; g = [F(r['fraction_abs_gt1']) for r in x]
        print(m, ep, 'H1', sum(v < .1 for v in r_), len(x), min(r_), st.median(r_), max(r_),
              'H2', sum(a < .1 and b < .1 for a, b in zip(g, q)), sum(a < .1 for a in g), min(q), max(q))
for r in R('consistency') + R('midpoint-consistency'):
    if r['output'] == 'FID10k' or (r['output'] == 'velocity' and r['t'] in ('pooled', '0.9')):
        print(r.get('model', 'M4'), r['method'], r['steps'], r['t'], r['relative_l2'], r['fid10k'])
for r in R('consistency-fp32'):
    if r['output'] == 'velocity' and r['t'] == 'pooled':
        print(r['model'], r['method'], r['steps'], r['fp32_relative_l2'], r['bf16_vs_fp32_relative_l2'])
m4 = R('m4-flow'); h = [r for r in m4 if r['kind'] == 'hidden' and r['t'] == 'pooled']
for k in ['displacement_median', 'straightness_median', 'integrated_divergence_median']:
    v = [F(r[k]) for r in h]; print(k, sum(a >= .1 for a in v), sum(a < 0 for a in v), min(v), st.median(v), max(v))
rt = C.defaultdict(list)
for r in m4:
    if r['kind'] == 'roundtrip': rt[r['steps']].append(F(r['relative_error']))
    if r['kind'] == 'roundtrip_summary' and r['steps'] == '4': print(r['block'], r['flow'], r['relative_error_median'])
print({k: (st.median(v), max(v)) for k, v in rt.items()})
fid = C.defaultdict(dict)
for r in R('generative-fid'): fid[r['model']][r['outer_steps']] = F(r['fid10k'])
D = lambda m, n: fid[m][n] - fid[m]['50']
for m in fid: print(m, fid[m], D(m, '10') - D('native', '10'), D(m, '20') - D('native', '20'))
tr = C.defaultdict(dict)
for r in R('generative-trajectory'):
    if r['sample'].isdigit(): tr[r['model']][r['sample']] = r
for m in tr:
    for k in ['straightness', 'turning_radians', 'jacobian_frobenius_rms']:
        d = [F(tr[m][s][k]) - F(tr['native'][s][k]) for s in tr[m]]; se = st.stdev(d) / math.sqrt(len(d))
        print(m, k, st.mean(F(r[k]) for r in tr[m].values()), st.mean(d), st.mean(d) / se if se else 0)
o = R('operators')
for m, k in [('K1', 'relative_change'), ('R1', 'relative_change'), ('R1', 'r1_k1_distance_over_init'), ('W3', 'p_std'), ('K1', 'spectral_norm')]:
    print(m, k, [st.median(F(r[k]) for r in o if r['model'] == m and r['epoch'] == e) for e in ('0', '160')])
print(math.sqrt(49152 * sum(1 / max(1 - i / 50, .05) ** 2 for i in range(50)) / 50), 20 / math.sqrt(1200))
```

Also run: `grep -n "t_eps\|1 - t" denoiser.py`, `grep -n t_eps main_jit.py` and `grep -n "^class \|def " ffn.py`. The script ran from a scratch directory and was not added to the repository. The report is longer than two pages because of the tables and the script.
