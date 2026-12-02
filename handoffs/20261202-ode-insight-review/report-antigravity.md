STATUS: DONE

# Blind Independent Review: ODE Insight Readings

Reviewer: Antigravity (blind to `README.md`, `STATUS.md`, `task_plan.md`, `reports/report4/`, 2 Dec commits, and peer report). All numbers recomputed directly from the eight CSVs in `docs/report4/ode-insight/`.

## 1. Recomputed Registered Readings

### H1 & H2 (`flow.csv` & `m4-flow.csv`, epoch 160, time-pooled)
- **H1** (*threshold:* `r_median < 0.100` in $\ge 20/24$ flows at ep160): **MET** only for diagonal **W3** and **T**; **NOT MET** for K1, R1, W1, W2; **N/A at ep160** for T2 (NOT MET at ep120).
- **H2** (*threshold:* `frac(|y|>1) < 0.100` **and** `||q(y)-y||/||y|| < 0.100`; no cross-flow aggregation specified, but global and per-flow checks agree): **NOT MET** for every model (0/24 flows `< 0.100` on `||q-y||/||y||`; all $\ge 0.220$).

| Model (ep) | `r_median` [min, med, max] (`<0.1`) | H1 | Global `|y|>1` (`<0.1`) | Global `||q-y||/||y||` [min–max] (`<0.1`) | H2 |
|---|---|---|---:|---|---|
| K1 (160) | [0.587, 0.918, 1.365] (0/24) | NOT MET | 0.085 (16/24) | 0.513 [0.387–0.714] (0/24) | NOT MET |
| R1 (160)* | [0.801, 1.486, 2.351] (0/24) | NOT MET | 0.057 (19/24) | 0.424 [0.266–0.636] (0/24) | NOT MET |
| W1 (160) | [0.495, 0.677, 1.074] (0/24) | NOT MET | 0.126 (14/24) | 0.557 [0.374–0.682] (0/24) | NOT MET |
| W2 (160) | [0.265, 0.500, 0.647] (0/24) | NOT MET | 0.135 (12/24) | 0.555 [0.296–0.711] (0/24) | NOT MET |
| T2 (120)* | [0.419, 0.704, 1.217] (0/24) | N/A ep160 | 0.100 (13/24) | 0.467 [0.267–0.608] (0/24) | N/A ep160 |
| W3 (160) | [0.007, 0.015, 0.026] (24/24) | **MET** | 0.199 (12/24) | 0.610 [0.220–0.651] (0/24) | NOT MET |
| T (160)* | [0.018, 0.025, 0.080] (24/24) | **MET** | 0.192 (12/24) | 0.604 [0.223–0.649] (0/24) | NOT MET |
| M4 (160) | disp [0.604, 0.935, 1.486] | (see 2A) | 0.075 (18/24) | 0.516 [0.335–0.734] (0/24) | NOT MET |

*\*Linear twins evaluate $q(y)$ hypothetically; `applied_response_minus_y_over_y` is 0.000.*

### Part C (`consistency.csv`, `consistency-fp32.csv`, ep160)
*Threshold:* `< 1.000%` relative output change + no FID change $\to$ solver-insensitive; large change $\to$ relies on 1-step map.
- **K1:** Pooled velocity change vs K=1: Euler K=8 **37.478%** (BF16) / **37.474%** (FP32), RK4-8 **43.266%** / **43.284%**; FFN K=8 **47.098%–193.965%**. FID10k (A100 BF16): K=1 **29.174** $\to$ K=8 **358.237** ($\Delta = +329.063$). **Verdict: Relies on 1-step map, not a continuous ODE.**
- **W3:** Pooled velocity change vs K=1: Euler K=8 **0.699%** (BF16) / **0.046%** (FP32), RK4-8 **0.703%** / **0.052%**; FFN K=8 **0.141%–0.662%** (BF16) / **0.021%–0.054%** (FP32). FID10k unmeasured. **Verdict: Insensitive on outputs (`<1%`, FID unmeasured).**

### Amendment 1 — M4 solver consistency (`midpoint-consistency.csv`, ep160)
*Threshold:* *Solver-consistent* if FP32 velocity change (4$\to$16) $\le 5.000\%$ and $|\text{FID10k}(16)-\text{FID10k}(4)|\le 1.000$; *Not* if $\Delta\text{FID10k}\ge 5.000$; else *partial*.
- FP32 velocity vs K=4: K=2 **3.588%**, K=8 **0.628%**, **K=16 0.781%** ($\le 5\%$), RK4-8 **0.832%** (FFN K=16: **0.865%–3.061%**).
- BF16 FID10k (H100): K=2 **34.836** ($+6.048$), K=4 **28.788**, K=8 **28.333** ($-0.455$), **K=16 28.233** ($\Delta = -0.555$, within $1.000$).
- **Verdict: Solver-consistent.**

### Amendment 2A — M4 hidden flow (`m4-flow.csv`, ep160)
- **Active** ($\ge 0.100$ median displacement in $\ge 20/24$ flows): **0.604–1.486** (med **0.935**), **24/24** $\ge 0.100$ $\to$ **Active**.
- **Numerically reversible** (float64 median round-trip error at K=64 `< 1.000e-03`, decreasing 4$\to$16$\to$64): over 256 tokens, K=4 **4.287e-03** (max 1.722e-01; 227/256 $\ge 10^{-3}$), K=16 **6.732e-05**, K=64 **1.052e-06** (max 4.012e-05; strictly decreasing in 256/256, median ratios 64.33 and 64.01) $\to$ **Numerically reversible**. *(Descriptive: straightness 0.950–0.991; integrated divergence -27.187 to +4.831, negative in 23/24 flows.)*

### Amendment 2B — Generative flow (`generative-fid.csv` & `generative-trajectory.csv`, ep160, H100 BF16)
*Thresholds vs `native`* ($D(N)=\text{FID10k}(N)-\text{FID10k}(50)$; `native` $D(10)=11.054, D(20)=2.683$): *Easier* if $D_X(10)\le 10.054$ & $D_X(20)<2.683$; *Harder* if $D_X(10)\ge 12.054$ & $D_X(20)>2.683$; else *No clear difference*.

| Model | FID50 | $D(5)$ | $D(10)$ ($\Delta$) | $D(20)$ ($\Delta$) | Str / Turn / Jac RMS | Verdict |
|---|---:|---:|---:|---:|---|---|
| native | 25.558 | 29.636 | 11.054 (+0.000) | 2.683 (+0.000) | 0.994 / 0.025 / 1247.207 | baseline |
| K1 | 29.079 | 27.821 | 10.760 (-0.294) | 2.130 (-0.553) | 0.994 / 0.026 / 1245.263 | **No clear difference** |
| W3 | 26.486 | 31.116 | 11.480 (+0.426) | 2.230 (-0.453) | 0.994 / 0.025 / 1247.235 | **No clear difference** |
| T | 26.832 | 29.953 | 10.810 (-0.244) | 1.731 (-0.953) | 0.994 / 0.025 / 1247.371 | **No clear difference** |
| G2 | 26.259 | 28.136 | 10.471 (-0.583) | 2.390 (-0.293) | 0.994 / 0.025 / 1247.294 | **No clear difference** |
| M4 | 28.788 | 27.753 | 10.538 (-0.517) | 1.785 (-0.898) | 0.994 / 0.026 / 1245.619 | **No clear difference** |

## 2. Trivial Explanations & Controls

- **H1:** *W3/T (MET):* **Yes** — `DiagonalOperator` initializes $p_i \sim U(-1/\sqrt{3071},1/\sqrt{3071})$ ($\|P_0\|_2=0.018$, 64$\times$ below dense $P_0$'s 1.152), so H1 holds *before training*; in linear `T`, $(1+p_i)$ is also absorbable into `W_in`/`W_out`. Control: $O(1)$-init diagonal model + ep0 `flow.csv` (**absent**; `operators.csv` shows W3/T $\|P\|_2$ grew 4.5–18$\times$). *Dense/low-rank (NOT MET):* **Partially** — untrained dense $P_0$ already gives $r_{\text{med}}\approx 0.415 > 0.1$. Control: ep0 `flow.csv` or small-init dense $P_0$ (**partial**: `operators.csv` shows $\|P\|_2$ grew 2–4$\times$, `relChg` 0.616–1.556, and `r_med` rose ep100$\to$160, ruling out frozen init, though ep0 `flow.csv` is absent).
- **H2 (NOT MET):** **Partially** — $|q(1)-1|=0.326$ ($0.123$ at $|y|=0.5$), and L2 squaring lets tiny upper tails (flow 2 after SiLU has only 1.2%–7.4% with $|y|>1$) yield `||q-y||/||y||` = 0.220–0.734. Control: per-entry median $|q(y)-y|/|y|$ or post-hoc $q\to\text{id}$ swap (**absent**).
- **Part C:** *W3 (`<1%`):* **Yes** — (i) BF16 `consistency.csv` (0.699%) is 93% BF16 quantization noise (FP32 is 0.046%, `bf16_vs_fp32` is 1.048%); (ii) with $r\sim 0.015$, Euler-1 vs ODE differs by $O(\|P\|^2)\sim 0.02\%$ automatically. Controls: FP32 check (**present** in `consistency-fp32.csv`) and $O(1)$ diagonal model (**absent**). *K1 (large change):* **Yes** — K1 trained only as 1-step $y+Pq(y)$ with $\|P\|_2\approx 2\text{--}4$, so sub-stepping injects unseen $O(\|P\|^2)$ terms. Control: solver-trained model (**present** via Amendment 1).
- **Amendment 1 (M4 solver-consistent):** **Partially** — even an untrained random $P$ of M4's norms ($\|P\|_2\approx 2.7, \|P\|_F\approx 25$) has only 0.132% single-flow midpoint $4\to 16$ error (bulk singular values $\sim 0.6$, $q'\le 1$), so $\le 5\%$ velocity error is easy for any non-stiff 4-step block; however, FID10k worsening +6.048 at K=2 while staying within -0.555 at K=16 is non-trivial (though BF16 noise $\sim 1\%$ exceeds the 0.781% FP32 shift). Controls: random/K1 midpoint $4\to 16$, BF16 velocity shift, FP32 FID (**all absent**).
- **Amendment 2A (M4):** *Active:* **Partially** — untrained $P_0$ already gives 4-step `displacement_median` $\approx 0.419\ge 0.1$ (ep0 `hidden` rows **absent**, though trained 0.604–1.486 exceeds init and `relChg` is 0.688–1.060). *Numerically reversible:* **Yes — mathematical tautology.** Since $Pq(y)$ is globally $C^\infty$ and $\|P\|_2$-Lipschitz ($\|P\|_2\le 4.31 \implies$ worst backward amplification $\le e^{4.31}\approx 74$), *any* such $P$ in float64 midpoint has $O(K^{-3})$ round-trip error (leading $O(h^2)$ cancels on reversal $\implies 4^3=64\times$ decay). Untrained $P_0$ gives `1.37e-04, 2.14e-06, 3.34e-08` (30$\times$ *better* than M4). Controls: random-$P$/K1-$P$ float64 and K=4 BF16 round-trip (**absent**).
- **Amendment 2B (No clear difference):** **Partially** — (i) single-seed FID10k noise vs 1.0 threshold; (ii) additive $D(N)$ mixes different FID50 baselines (25.558 vs 29.079), letting worse models look smaller in $D(5)$ despite worse absolute FID at every $N$; (iii) in x-prediction $v=(x_{\text{pred}}-x_t)/\max(1-t,0.05)$, the explicit $-I/\max(1-t,0.05)$ term alone gives constant-$x_{\text{pred}}$ Jacobian RMS **1307.042**, compressing all 6 models into 1245.3–1247.4 (0.16%). Controls: multi-seed FID50k, relative $D(N)/\text{FID}(50)$, $J_{x_{\text{pred}}}$ (**absent**).

## 3. Supported vs. Only Consistent With vs. Not Supported

- **Supported:** (1) Dense/shared/low-rank 1-step blocks make $O(1)$ updates (`r_med` 0.265–2.351) and large learned operator shifts (`relChg` 0.616–1.556); only diagonal W3/T stay near-identity (`r_med` 0.007–0.080). (2) ISRU induces large L2 activation distortion (`0.220–0.734`) in all flows; removing `q` from the same init drives K1 and R1 into nearly orthogonal updates ($\cos(P_{\text{K1}}-P_0, P_{\text{R1}}-P_0)$ med **0.076**, range 0.036–0.143). (3) K1 uses its discrete 1-step map, not a continuous ODE (+37.5% velocity, +329 FID10k at K=8). (4) M4 executes active (0.604–1.486), nearly straight (0.950–0.991), mostly volume-contracting (23/24 negative divergence) hidden maps whose inference converges at $O(K^{-2})$ to the ODE limit (velocity 3.588% at K=2 $\to$ 0.781% at K=16, 0.832% at RK4-8; FID10k +6.048 at K=2, -0.555 at K=16). (5) None of the tested ODE/gated FFNs clearly improves outer Heun step error $D(10), D(20)$ over native SwiGLU.
- **Only consistent with:** (1) Downstream compensation by `W_in`/`SiLU`/`W_out`/residual layers explaining null FID differences when removing ISRU. (2) M4's slight skew-symmetric drift (`sym_frac` 0.472–0.498, 24/24 `<0.5`, vs K1 1/24, R1 2/24) reflecting multi-step dynamics (~1–3%, 1 seed). (3) M4's negative divergence being ODE contraction rather than generic residual-skip damping (linear R1 and K1 show the same `positive_fraction_evaluated` drop: 0.458–0.499 vs M4 0.453–0.498). (4) Tiny K1/M4 outer-trajectory shifts (`turning` +0.0011/+0.0006 rad, `jac` -1.94/-1.59, paired $|t|>10$) reflecting narrower width/worse FID50 rather than ODE blocks.
- **Not supported:** (1) "ODE blocks collapse to near-identity bypasses" (false for K1/R1/W1/W2/T2/M4; init-confounded for W3/T). (2) "ISRU works in its linear regime" (false everywhere). (3) "M4 learned a special reversible flow" (float64 K=64 is tautological; inference K=4 fails `<1e-3` even in float64, up to 17.2% in block 0 flow 2). (4) "ODE blocks make the generative flow straighter or easier to integrate" (all 5 *No clear difference*; every ODE model has worse absolute FID10k than native at 10/20/50 steps).

## 4. Problems That Could Mislead a Reader & Uncertainties

1. **No ep0/untrained controls** in `flow.csv`, `m4-flow.csv` (`hidden`, `roundtrip`), or `midpoint-consistency.csv`.
2. **64$\times$ init-norm mismatch in `ffn.py`** (`DiagonalOperator` $\|P_0\|_2=0.018$ vs dense `1.152`), predetermining H1 for W3/T.
3. **BF16 rounding artifact & precision mismatch:** W3's 0.699% BF16 velocity shift is 93% rounding noise (FP32 0.046%); Amendment 1 pairs FP32 velocity (0.781%) with BF16 FID10k (-0.555) where BF16 noise ($\sim 1\%$) exceeds the FP32 shift.
4. **$t=0.9$ dominates pooled velocity error:** $1/(1-t)$ amplification puts **84.2%** (M4 K=16), **84.6%** (W3 K=8), and **45.4%** (K1 K=8) of pooled `difference_squared_sum` at $t=0.9$ (vs 23.2%–23.4% of `base_squared_sum`).
5. **Outer Jacobian RMS (~1247) is swamped by $-I/\max(1-t,0.05)$** (constant-$x_{\text{pred}}$ floor 1307.042; 0.16% spread).
6. **Post-hoc amendments & coverage gaps:** Amendments 1–2 followed prior results; `G2` lacks Part 1 diagnostics; `R1/W1/W2/T2` lack Part 2; `T2` stops at ep120; Part C omits W3 FID10k; registered **Ring8** is missing from all tables.
7. **Cross-GPU & uncompiled evaluation:** Part 1 BF16 ran on A100, FP32 controls on H100 (K1) and L40S (W3) (up to 0.504% BF16 denominator drift), Amendment 1/Part 2 on H100 (K1 Heun50 shifted -0.095 A100$\to$H100). All runs disable `torch.compile`, use 1 seed, and lack FID10k variance bars.
8. **Table/schema quirks:** `flow.csv` leaves `median_abs_y` blank on all 360 `pooled` rows (unlike `m4-flow.csv`); `midpoint-consistency.csv` lacks a `model` column; `m4-flow.csv` mixes 4 record `kind`s in 39 sparse columns and mixes 72 per-flow rows with 3 global (`block=all`) rows in `roundtrip_summary`; blocks 0–3 have 64 tokens/img vs 96 (64 patch + 32 context) in blocks 4–11 (50/256 roundtrip tokens are context tokens); `operators.csv` lists W1 once/block (`flow=1=2`) vs twice in `flow.csv`; `W2/T2` `positive_fraction_full` divides by 2048 including 1,856 structural zeros; `integrated_divergence` sums across 1,200 coordinates (so -27.19 is -0.023/coord) via unverified 4-step quadrature.
9. **Uncertainties:** Unknown FID10k sampling SE (cannot separate M4's -0.555 or Part 2's $D(10),D(20)$ shifts from seed-0 noise); M4's BF16 velocity change is unmeasured; training-recipe differences (M4 detached continuation after ep80) and missing width-1200 `native` (`swiglu_narrow`) leave residual confounding on FID50/trajectories.

## 5. Exact Verification Command

```sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 /Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python - <<'EOF'
import csv, math, statistics, numpy as np
from collections import defaultdict
B = "docs/report4/ode-insight"; L = lambda f: list(csv.DictReader(open(f"{B}/{f}", newline="")))
ops, flow, cons, c32 = map(L, ["operators.csv", "flow.csv", "consistency.csv", "consistency-fp32.csv"])
mid, m4, gfid, gtr = map(L, ["midpoint-consistency.csv", "m4-flow.csv", "generative-fid.csv", "generative-trajectory.csv"])
for m, ep in [("K1","160"),("R1","160"),("W1","160"),("W2","160"),("T2","120"),("W3","160"),("T","160")]:
    rp = [r for r in flow if r["model"]==m and r["epoch"]==ep and r["t"]=="pooled"]
    rm = [float(r["r_median"]) for r in rp]
    fg = sum(int(r["abs_gt1_count"]) for r in rp)/sum(int(r["entries"]) for r in rp)
    qm = math.sqrt(sum(float(r["q_minus_y_squared_sum"]) for r in rp)/sum(float(r["y_squared_sum"]) for r in rp))
    print(f"H1/H2 {m:2s} ep{ep}: r=[{min(rm):.3f},{statistics.median(rm):.3f},{max(rm):.3f}] <0.1:{sum(x<0.1 for x in rm)}/24 |y|>1:{fg:.3f} qmy:{qm:.3f}")
for r in cons:
    if r["output"]=="FID10k" or (r["output"]=="velocity" and r["t"]=="pooled" and r["steps"]=="8"): print("C", r["model"], r["method"], r["steps"], r["output"], r["relative_l2"], r["fid10k"])
for r in c32:
    if r["output"]=="velocity" and r["t"]=="pooled" and r["steps"] in ("1","8"): print("C32", r["model"], r["comparison"], r["method"], r["steps"], r["fp32_relative_l2"], r["bf16_vs_fp32_relative_l2"])
for r in mid:
    if r["output"]=="FID10k" or (r["output"]=="velocity" and r["t"]=="pooled"): print("A1", r["method"], r["steps"], r["output"], r["relative_l2"], r["fid10k"])
mh = [r for r in m4 if r["kind"]=="hidden" and r["t"]=="pooled"]
dp = [float(r["displacement_median"]) for r in mh]; dv = [float(r["integrated_divergence_median"]) for r in mh]
print(f"2A disp:[{min(dp):.3f},{statistics.median(dp):.3f},{max(dp):.3f}] >=0.1:{sum(x>=0.1 for x in dp)}/24 div<0:{sum(x<0 for x in dv)}/24")
for K in ("4","16","64"):
    e = [float(r["relative_error"]) for r in m4 if r["kind"]=="roundtrip" and r["steps"]==K]
    print(f"2A rt K={K}: med={statistics.median(e):.3e} max={max(e):.3e} >=1e-3:{sum(x>=1e-3 for x in e)}/{len(e)}")
fm = defaultdict(dict)
for r in gfid: fm[r["model"]][int(r["outer_steps"])] = (float(r["fid10k"]), float(r["D"]))
for m in ("native","K1","W3","T","G2","M4"): print(f"2B {m:6s} FID50={fm[m][50][0]:.3f} D10={fm[m][10][1]:.3f} D20={fm[m][20][1]:.3f}")
print("Jac floor(clip=0.05):", f"{math.sqrt(sum(49152/max(1-i/50,0.05)**2 for i in range(50))/50):.3f}")
rng = np.random.default_rng(0); d = 1200; Y = rng.normal(0, 0.6, (64, d)); q = lambda y: y/np.sqrt(1+1.2*y*y)
def mp(P, y, K, s=1.0):
    dt = s/K; c = y.copy()
    for _ in range(K): h = c+0.5*dt*(q(c)@P.T); c = c+dt*(q(h)@P.T)
    return c
P0 = rng.uniform(-1/math.sqrt(d), 1/math.sqrt(d), (d, d))
u = rng.normal(size=d); u /= np.linalg.norm(u); v = rng.normal(size=d); v /= np.linalg.norm(v)
for name, P in (("P0", P0), ("P_m4like", 1.25*P0+2.5*np.outer(u, v))):
    y4, y16 = mp(P, Y, 4), mp(P, Y, 16)
    rt = [f"{float(np.median(np.linalg.norm(mp(P,mp(P,Y,K,1),K,-1)-Y,axis=1)/np.linalg.norm(Y,axis=1))):.2e}" for K in (4,16,64)]
    print(name, f"r1={np.median(np.linalg.norm(q(Y)@P.T,axis=1)/np.linalg.norm(Y,axis=1)):.3f} disp4={np.median(np.linalg.norm(y4-Y,axis=1)/np.linalg.norm(Y,axis=1)):.3f} 4->16={np.linalg.norm(y16-y4)/np.linalg.norm(y4)*100:.3f}% rt={rt}")
EOF
```
