STATUS: DONE

# Adversarial Check of ODE Property Derivations (P1–P7)

Target: `docs/report4/ode-properties/derivations.md` (checked against `ffn.py` and `docs/report4/ode-properties/protocol.md`).

## Proposition verdicts (Q1)

| Prop. | Verdict | Reason | Fix |
|---|---|---|---|
| **P1** | correct with an added hypothesis | Absorption and `A_i = I` converse hold only when `W_in, W_out` are free trainable matrices. In `ffn.py` (`TwoFlowFFN`), `w = d` sets both to `Identity`, breaking the parameter drop and making diagonal/low-rank `A_i` a strict subset of width-`d` ungated MLPs. Also `T2` is rank **at most** 192 (so `P = 0` is included). | State `w ≠ d` (free `W_in ∈ R^{w×d}, W_out ∈ R^{d×w}`, no bias) and "rank ≤ 192" for `T2`. |
| **P2** | correct with an added hypothesis | `0 ≤ y − q(y) ≤ cy³/2` (`y ≥ 0`) is exact, but `‖P(q(y)−y)‖ ≤ (c/2)‖P‖‖y³‖` requires a monotone norm with compatible operator norm (e.g. `ℓ₂`/spectral); fails for non-monotone norms (e.g. non-diagonal `‖Mx‖₂`). Consequence "exactly when inputs are small" is false (Q6). | Fix `‖·‖ = ‖·‖₂` (Euclidean/spectral) in Setting; drop "exactly" in Consequence; scope `A* ≤ I+P` to in-sample K1. |
| **P3** | correct with an added hypothesis | `(i)⇔(ii)⇔(iii)`, folding (`≥ 3` preimages), and Corollary constants (`√3−1 ≈ 0.732`, `4(√3−1) ≈ 2.928`) hold once `‖·‖ = ‖·‖₂` and `(iii)` states completeness on `[0,1]`. Proof omits smooth extension of `F_{h,t}, F_{h,t}^{-1}` at `t=0`, flat-derivative gluing at the `GL⁺(w)` join, and IFT + Sard in folding. Title "Exactly when it does not fold" is too strong (`y − q(y)` never folds yet has `F'(0)=0`). | Fix `‖·‖ = ‖·‖₂`, specify completeness on `[0,1]`, add the smooth-gluing and IFT/Sard details (Q2), and retitle to "Exactly when `det DF_h > 0` everywhere". |
| **P3 (Comp.)** | correct with an added hypothesis | Proof of global non-injectivity of `M = M_N ∘ … ∘ M₁` is sound: bounded `M_j − id` gives properness, proper homotopy to `id`, `deg(M_j) = +1`, surjectivity, and folding (via IFT + Sard) for any smooth step including midpoint; lifting `a ≠ b` through surjective `M_{j−1} ∘ … ∘ M₁` (`id` if `j=1`) gives `M(a') = M(b')`. Concluding `M` is not the time-one map of "any ODE" strictly requires a **smooth** (or locally Lipschitz) ODE for solution uniqueness. | Write "any smooth (or locally Lipschitz) ODE" (matching P3(iii)), note `id` for `j=1` and IFT/Sard, and clarify that `det DM > 0` can hold *at an evaluated point* (globally `det DM` still vanishes somewhere). |
| **P4** | correct with an added hypothesis | Exact-flow Liouville formula, `diag(P)=0 ⇒` volume-preserving, and `|log det DΦ₁| ≤ ∑|P_ii|` are exact (proof: write `D(y(t))`). Euler `log|det(I+PD)|` requires `det(I+PD) ≠ 0`; trace series converges absolutely iff `ρ(PD) < 1`. Title "Volume depends only on the diagonal of P" is **wrong** when `diag(P) ≠ 0` (off-diagonal entries change `y(s)` and thus `q'(y_i(s))`, e.g. `1.000` vs `0.126`). | Retitle to "Volume preservation depends on `diag(P)` (off-diagonals still alter volume via `y(s)` when `diag(P) ≠ 0`)"; add `det(I+PD) ≠ 0`, `D(y(t))`, and note zero-diag K1 can also *expand* (skew-symmetric `P`). |
| **P5** | wrong | (1) "Halving the step divides the error by `2^p`" is false literally (counterexamples: pre-asymptotic large `h‖P‖`, or leading term `e_p(1)=0` such as `y(0)=0`/`P=0`); holds only asymptotically (`N → ∞`) when `e_p(1) ≠ 0`. (2) For general smooth fields, `≤ C N^{-p}` requires exact existence on `[0,1]` (counterexample `y'=y², y(0)=2` blows up at `t=1/2`), `N ≥ N₀`, and `C` depending on derivatives up to order `p+1` on a neighborhood covering numerical stages, not just "on the trajectory". (For `f = P q(y)`, all derivatives are globally bounded on `R^w`, so existence and `N ≥ 1` hold.) | Scope to globally bounded smooth fields (or add existence on `[0,1]`, `N ≥ N₀`, neighborhood bounds up to order `p+1`), and qualify step-halving as asymptotic (`N → ∞`) for `e_p(1) ≠ 0`. |
| **P6** | correct | Exact arithmetic for `d=768, B=4,723,200`: `2dw+2w² = 4,723,200` at `w=1200`; `B/(2d) = 3075`; `T` at `w=3071` uses `1538·3071 = 4,723,198 ≤ B`. | Write `⌊B/(2d)⌋`; note `w=3075` has a strictly *larger* function class at budget `B` (equal class to `w=1200` costs `1,843,200`). |
| **P7** | correct with an added hypothesis | `dV/dt = −(AAᵀ∇ + ∇WᵀW)` holds only for **dense unconstrained**, unshared `P` with equal learning rates and **no weight decay**. Fails for diagonal `T` (`−(A²∇ + diag(diag(∇Wᵀ))W)`), low-rank `T2` (`P=BC`), and L2 weight decay `λ` (adds `−λ(2V − W)`). | Add hypotheses: `P ∈ R^{w×w}` dense/unconstrained, unshared, equal LRs, zero weight decay; state output transpose `V_out = W_out A₂`. |

## Specific checks (Q2–Q4)

- **P3 (Q2):**
  - *Properness, positive `det`, and `(i)⇔(ii)`:* `‖F_h(y) − y‖₂ ≤ h‖P‖₂√(w/c) =: M`, so `‖F_h(y)‖₂ ≥ ‖y‖₂ − M → ∞`; `F_h` is proper, and Hadamard's theorem on simply connected `R^w` makes `(i)⇒(ii)` exact. Along `y=(R,…,R)`, `q'(R)→0` so `DF_h→I` and `det DF_h > 0` somewhere; connectedness of `R^w` gives `(ii)⇒(i)`. **Holds.**
  - *Isotopy `(ii)⇒(iii)` and `(iii)⇒(i)`:* `(iii)⇒(i)` holds by Liouville once completeness on `[0,1]` is stated. For `(ii)⇒(iii)`, `F_{h,t}(y) = y + hP(y ⊙ (1+ct²y²)^{-1/2})` extends smoothly to `[0,1]×R^w` with `F_{h,0} = DF_h(0) ∈ GL⁺(w)` and `C^∞` inverse `(t,z)↦F_{h,t}^{-1}(z)` by IFT. Gluing a smooth `GL⁺(w)` path `I → DF_h(0)` to `F_{h,t}` yields a `C^∞` vector field `X_t = (∂_t G_t) ∘ G_t^{-1}` **only after** reparameterizing both halves with a smooth transition function flat at the join (naive concatenation is merely piecewise smooth in `t`).
  - *Proper homotopy degree & folding:* `H(s,y) = y + shPq(y)` satisfies `‖H(s,y)‖₂ ≥ ‖y‖₂ − M` uniformly on `[0,1]`, so `H` is a proper homotopy from `id` to `F_h` and `deg(F_h) = +1`. If `det DF_h(y₀) < 0`, IFT gives an open `U ∋ y₀` mapped diffeomorphically to open `V ∋ F_h(y₀)`; Sard's theorem supplies a regular value `z ∈ V` arbitrarily close to `F_h(y₀)`. Properness makes `F_h^{-1}(z)` finite; one sign `−1` in `U` plus sum `+1` forces `≥ 2` more preimages with sign `+1` (`≥ 3` total). **Holds.**
  - *Midpoint bound:* `DM_h(y) = I + hPD(u)(I + (h/2)PD(y))` (`u = y + (h/2)Pq(y)`), so `‖DM_h − I‖₂ ≤ a(1+a/2)` with `a = h‖P‖₂`. This is `< 1` for `a < √3−1 ≈ 0.732`, giving `‖P‖₂ < 4(√3−1) ≈ 2.928` for `h=1/4` (exact sufficient constant). For E3, note that `M4` can fold on two substeps at `y₀` while `det D(M4)(y₀) > 0` (double-negative cancellation; shown below).
  - *Time-dependent ODE framing:* Mathematically right for `(i)⇔(ii)⇔(iii)` (requiring an *autonomous* ODE breaks `(ii)⇒(iii)` in general). Overstrong points: title "Exactly when it does not fold" misses non-folding critical maps (`F(y)=y−q(y)`); `(iii)` does not give `y'=Pq(y)` or any autonomous ODE; Consequence says "trained **block**" instead of layer `F_i`.
  - *Composition lemma (`M = M_N ∘ … ∘ M₁` with `M_j − id` bounded, added on `main` L46–48):*
    - *Degree & surjectivity:* `‖M_j(y)−y‖₂ ≤ C_j` gives `‖y + s(M_j(y)−y)‖₂ ≥ ‖y‖₂ − C_j` uniformly on `[0,1]`, so `M_j` is proper and properly homotopic to `id`, hence `deg(M_j) = +1`. Any omitted point `p ∉ M_j(R^w)` would be vacuously a regular value with empty preimage, forcing `deg(M_j) = 0`, contradiction; thus every `M_j` and every prefix `M_{j−1} ∘ … ∘ M₁` (`id` when `j=1`) is surjective. **Holds.**
    - *Folding for a midpoint step & positive `det` somewhere:* The folding step uses only `M_j` smooth, proper, `deg(M_j) = +1`, plus IFT and Sard's theorem — it does **not** need a separate check that `det DM_j > 0` somewhere (`deg = +1` + `det DM_j(z) < 0` already forces `≥ 2` preimages with `det DM_j > 0`). Independently, for a midpoint step `M_h` of `Pq`, `u = y + (h/2)Pq(y)` differs from `y` by a bounded vector, so along `y=(R,…,R)` every `u_i → +∞`, `D(y), D(u) → 0`, and `DM_h → I` (`det DM_h > 0` at `∞`). **Holds.**
    - *Is the conclusion too strong?* Global non-injectivity of `M` on `R^w` (`a ≠ b` with `M_j(a)=M_j(b)` lifts to `a' ≠ b'` with `M(a')=M(b')`) is **exact**, not too strong. Two precision caveats: (a) "not the time-one map of any ODE" should specify any **smooth (or locally Lipschitz)** ODE (solution uniqueness); (b) non-injectivity is global on `R^w`, not necessarily local at the sampled token `y₀` (when two negative steps cancel, `M` can remain a local orientation-preserving diffeomorphism at `y₀`, while the colliding partner `b'` lies elsewhere; globally `det DM` must still vanish somewhere by IVT + surjectivity, so `det DM > 0` applies at evaluated points, justifying per-step counting).
- **P4 (Q3):** Exact-flow Liouville step `d/dt log det DΦ_t = tr(PD(y(t))) = ∑_i P_{ii} q'(y_i(t))` is exact, but off-diagonal `P` changes `y(s)` and hence `log det DΦ₁` whenever `diag(P) ≠ 0`. For Euler, `log|det(I+PD)|` requires `det(I+PD) ≠ 0`. Because `M = PD` is real, `ρ(M) < 1` forces `det(I+M) = ∏(1+λ_j) > 0` and absolute convergence of `∑_{k≥1} ((-1)^{k-1}/k) tr(M^k)` to `log det(I+M)` (even when `‖M‖₂ > 1`); for `ρ(M) > 1` the series diverges even when `det > 0`. With `diag(P)=0`, `−½ tr((PD)²)` is negative for symmetric `P` (contracts), positive for skew-symmetric `P` (**expands**, `det = ∏(1+ω_k²) > 1`), and zero for strictly triangular `P`.
- **P7 (Q4):** Dense unconstrained GF with equal LRs and no decay gives `dV/dt = −(AAᵀ∇ + ∇WᵀW)` and conserves `AᵀA − WWᵀ`. Under **Adam / AdamW**: (1) coordinatewise normalization `m̂/(√v̂+ε)` replaces the PSD Kronecker preconditioner with a nonlinear, basis-dependent, momentum-lagged update; (2) entrywise `O(η)` updates make `(ΔP)W` sum `w` terms while `A(ΔW)` scales with `‖A‖`, altering relative scaling and effective LR vs direct Adam on `V`; (3) `AᵀA − WWᵀ` is no longer conserved; (4) AdamW weight decay pulls `P → 0` (`A → I`, not `0`), inducing asymmetric decay `−ηλ(2V − W)` (doubled when `‖P‖ ≫ 1`, vs `−ηλV` without `P`); (5) discrete steps add a quadratic cross term `(ΔP)(ΔW)` of order up to `O(w η²)`.

## Numerical check (Q5)

Script (`numpy 2.5.1`, `scipy 1.18.0`, local CPU, ~3 s):

```python
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

rng = np.random.default_rng(0)
c = 1.2
q = lambda y: y / np.sqrt(1.0 + c * y * y)
qp = lambda y: (1.0 + c * y * y) ** (-1.5)
silu = lambda z: z / (1.0 + np.exp(-z))

# P1: absorption for R1 (dense), T (diag), T2 (rank<=3)
d, w, n, I = 8, 12, 32, np.eye(12)
X, Win, Wout = rng.standard_normal((d, n)), rng.standard_normal((w, d)), rng.standard_normal((d, w))
p1 = {
    "R1": (I + rng.standard_normal((w, w)) * 0.2, I + rng.standard_normal((w, w)) * 0.2),
    "T":  (I + np.diag(rng.standard_normal(w) * 0.2), I + np.diag(rng.standard_normal(w) * 0.2)),
    "T2": (I + rng.standard_normal((w, 3)) @ rng.standard_normal((3, w)) * 0.2,
           I + rng.standard_normal((w, 3)) @ rng.standard_normal((3, w)) * 0.2),
}
print("P1:", ", ".join(f"{k}={np.linalg.norm(Wout@(A2@silu(A1@(Win@X)))-(Wout@A2)@silu((A1@Win)@X))/np.linalg.norm(Wout@(A2@silu(A1@(Win@X)))):.3e}" for k,(A1,A2) in p1.items()))

# P3: det sign inside/outside bounds, 1D fold/boundary, M4 double-fold cancellation
w3, I3, h_m, b_m = 6, np.eye(6), 0.25, 4.0 * (np.sqrt(3.0) - 1.0)
min_e, neg_e, min_m, neg_m = np.inf, 0, np.inf, 0
for _ in range(500):
    P = rng.standard_normal((w3, w3)); P /= np.linalg.norm(P, 2)
    Pe, Pm = P * rng.uniform(0.05, 0.999), P * rng.uniform(0.1, b_m * 0.999)
    Y = rng.standard_normal((200, w3)) * rng.uniform(0.1, 3.0)
    de = np.linalg.det(I3 + Pe[None] * qp(Y)[:, None, :])
    min_e, neg_e = min(min_e, float(de.min())), neg_e + int((de <= 0).sum())
    U = Y + 0.5 * h_m * (q(Y) @ Pm.T)
    dm = np.linalg.det(I3 + h_m * ((Pm[None] * qp(U)[:, None, :]) @ (I3 + 0.5 * h_m * (Pm[None] * qp(Y)[:, None, :]))))
    min_m, neg_m = min(min_m, float(dm.min())), neg_m + int((dm <= 0).sum())
min_fold = next(float(s) for s in np.linspace(1.01, 2.5, 60)
                if any((np.linalg.det(I3 + (P/np.linalg.norm(P,2)*s)[None]*qp(rng.standard_normal((100,w3))*0.5)[:,None,:]) < 0).any()
                       for P in [rng.standard_normal((w3,w3)) for _ in range(30)]))
roots = [brentq(lambda y: y - 2*q(y) - 0.05, a, b) for a, b in [(-3,-.5),(-.5,.5),(.5,3)]]
signs = [int(np.sign(1 - 2*qp(r))) for r in roots]
for y0 in np.linspace(0.05, 5.0, 5000):
    y, dms = y0, []
    for _ in range(4):
        u = y - 1.75 * q(y); dms.append(float(1 - 3.5*qp(u)*(1 - 1.75*qp(y)))); y = y - 3.5 * q(u)
    if sum(v < 0 for v in dms) == 2 and np.prod(dms) > 0:
        m4c = (float(y0), [round(v, 3) for v in dms], float(np.prod(dms)), float(y)); break
def m4_1d(y):
    for _ in range(4): y = y - 3.5 * q(y - 1.75 * q(y))
    return y
b_alt = brentq(lambda y: m4_1d(y) - m4c[3], 0.0, 0.05)
print(f"P3 Euler<1: nonpos={neg_e}/100k min_det={min_e:.3f} | fold_at={min_fold:.3f} | Midpt<2.928: nonpos={neg_m}/100k min_det={min_m:.3f}")
print(f"P3 1D fold z=0.05: roots={[round(r,3) for r in roots]} signs={signs} | y-q(y): F'(0)={1-qp(0):.3f} | M4 cancel y0={m4c[0]:.3f} steps={m4c[1]} prod={m4c[2]:.3f} collide={b_alt:.3f}(diff={abs(m4_1d(b_alt)-m4c[3]):.1e})")

# P4: Liouville, off-diagonal effect, Euler trace series
def exact_ld(P, y0):
    m = len(y0)
    sol = solve_ivp(lambda _, s: np.concatenate([P@q(s[:m]), ((P*qp(s[:m])[None])@s[m:m+m*m].reshape(m,m)).ravel(), [np.sum(np.diag(P)*qp(s[:m]))]]),
                    [0, 1], np.concatenate([y0, np.eye(m).ravel(), [0.0]]), method="DOP853", rtol=1e-12, atol=1e-13)
    sg, ld = np.linalg.slogdet(sol.y[m:m+m*m, -1].reshape(m, m))
    return float(sg * ld), float(sol.y[-1, -1])
P4, y4 = rng.standard_normal((4, 4)) * 0.7, rng.standard_normal(4)
ld, lv = exact_ld(P4, y4); P4z = P4.copy(); np.fill_diagonal(P4z, 0.0); ld0, _ = exact_ld(P4z, y4)
ld_d, _ = exact_ld(np.array([[1.,0.],[0.,0.]]), np.array([0.,1.]))
ld_o, _ = exact_ld(np.array([[1.,10.],[0.,0.]]), np.array([0.,1.]))
M1, M2 = np.array([[0.3, 5.0], [0.0, 0.4]]), np.array([[1.5, 0.0], [0.0, 0.2]])
s1 = sum(((-1)**(k-1)/k)*np.trace(np.linalg.matrix_power(M1,k)) for k in range(1,41))
s2 = sum(((-1)**(k-1)/k)*np.trace(np.linalg.matrix_power(M2,k)) for k in range(1,21))
S, K = np.array([[0.,0.5],[0.5,0.]]), np.array([[0.,0.5],[-0.5,0.]])
print(f"P4 exact: logdet={ld:.3f} liouv={lv:.3f} err={abs(ld-lv):.2e} bound={np.sum(np.abs(np.diag(P4))):.3f} | diag=0: {ld0:.2e}")
print(f"P4 off-diag (same diag): P12=0->{ld_d:.3f} vs P12=10->{ld_o:.3f} | diag=0 Euler sym={np.log(abs(np.linalg.det(np.eye(2)+S))):.3f} skew={np.log(abs(np.linalg.det(np.eye(2)+K))):.3f}")
print(f"P4 series: rho=0.4(||M||2={np.linalg.norm(M1,2):.3f}) err={abs(np.log(np.linalg.det(np.eye(2)+M1))-s1):.2e} | rho=1.5(det=3) exact={np.log(3):.3f} s20={s2:.3e}")

# P7: GF exactness, structured P, weight decay, Adam
w7, d7, dt, lam = 6, 4, 1e-7, 0.1
P7, W7, Vt = rng.standard_normal((w7,w7))*0.3, rng.standard_normal((w7,d7))*0.5, rng.standard_normal((w7,d7))
A7, V7 = np.eye(w7)+P7, (np.eye(w7)+P7)@W7; G = V7 - Vt
p7_dV = -(A7@A7.T@G + G@W7.T@W7)
num_dV = ((A7 - dt*(G@W7.T))@(W7 - dt*(A7.T@G)) - V7)/dt
Ad = np.eye(w7)+np.diag(np.diag(P7)); Gd = Ad@W7-Vt
dV_d, dV_dp = -np.diag(np.diag(Gd@W7.T))@W7 - Ad@(Ad.T@Gd), -(Ad@Ad.T@Gd + Gd@W7.T@W7)
B, C = rng.standard_normal((w7,2))*0.3, rng.standard_normal((2,w7))*0.3
Al = np.eye(w7)+B@C; Gl = Al@W7-Vt
dV_l, dV_lp = -((Gl@W7.T@C.T)@C + B@(B.T@Gl@W7.T))@W7 - Al@(Al.T@Gl), -(Al@Al.T@Gl + Gl@W7.T@W7)
dV_wd = (-(G@W7.T) - lam*P7)@W7 + A7@(-(A7.T@G) - lam*W7)
inv0 = A7.T@A7 - W7@W7.T; Ag, Wg = A7.copy(), W7.copy()
for _ in range(100): Gg = Ag@Wg - Vt; Ag -= 1e-4*(Gg@Wg.T); Wg -= 1e-4*(Ag.T@Gg)
Pa, Wa, mP, vP, mW, vW, cos_a = P7.copy(), W7.copy(), np.zeros_like(P7), np.zeros_like(P7), np.zeros_like(W7), np.zeros_like(W7), []
for t in range(1, 11):
    Aa = np.eye(w7)+Pa; Ga = Aa@Wa - Vt; gP, gW = Ga@Wa.T, Aa.T@Ga
    mP, vP = 0.9*mP+0.1*gP, 0.999*vP+0.001*gP**2; mW, vW = 0.9*mW+0.1*gW, 0.999*vW+0.001*gW**2
    Pn = Pa - 1e-2*(mP/(1-0.9**t))/(np.sqrt(vP/(1-0.999**t))+1e-8)
    Wn = Wa - 1e-2*(mW/(1-0.9**t))/(np.sqrt(vW/(1-0.999**t))+1e-8)
    dVa, dVp = (np.eye(w7)+Pn)@Wn - Aa@Wa, -(Aa@Aa.T@Ga + Ga@Wa.T@Wa)
    cos_a.append(float(np.sum(dVa*dVp)/(np.linalg.norm(dVa)*np.linalg.norm(dVp)))); Pa, Wa = Pn, Wn
Aa = np.eye(w7)+Pa
print(f"P7 GF err={np.linalg.norm(num_dV-p7_dV)/np.linalg.norm(p7_dV):.3e} | diag_diff={np.linalg.norm(dV_d-dV_dp)/np.linalg.norm(dV_d):.3f} | lr_diff={np.linalg.norm(dV_l-dV_lp)/np.linalg.norm(dV_l):.3f}")
print(f"P7 WD err(2V-W)={np.linalg.norm(dV_wd-(p7_dV-lam*(2*V7-W7))):.2e} | inv_drift GF={np.linalg.norm((Ag.T@Ag-Wg@Wg.T)-inv0)/np.linalg.norm(inv0):.3e} Adam={np.linalg.norm((Aa.T@Aa-Wa@Wa.T)-inv0)/np.linalg.norm(inv0):.3f} | Adam cos={cos_a[0]:.3f},{cos_a[-1]:.3f}")
```

Output (exit code 0):

```text
P1: R1=2.836e-16, T=1.949e-16, T2=3.279e-16
P3 Euler<1: nonpos=0/100k min_det=0.255 | fold_at=1.212 | Midpt<2.928: nonpos=0/100k min_det=0.502
P3 1D fold z=0.05: roots=[-1.513, -0.05, 1.647] signs=[1, -1, 1] | y-q(y): F'(0)=0.000 | M4 cancel y0=0.071 steps=[3.557, 2.868, -0.018, -1.505] prod=0.274 collide=0.005(diff=9.3e-12)
P4 exact: logdet=-0.566 liouv=-0.566 err=5.44e-15 bound=2.691 | diag=0: -2.04e-15
P4 off-diag (same diag): P12=0->1.000 vs P12=10->0.126 | diag=0 Euler sym=-0.288 skew=0.223
P4 series: rho=0.4(||M||2=5.025) err=4.44e-16 | rho=1.5(det=3) exact=1.099 s20=-9.665e+01
P7 GF err=1.393e-07 | diag_diff=1.185 | lr_diff=1.787
P7 WD err(2V-W)=2.13e-15 | inv_drift GF=9.093e-06 Adam=0.203 | Adam cos=0.890,0.816
```

## Claims stronger than their proofs (Q6)

1. **Setting (L14):** "`P` dense, diagonal or rank-192" — `T2` is rank **at most** 192; literal rank-192 excludes `P=0` (`A_i=I`) used in P1's converse.
2. **Setting (L16), P2 (L28), P3 Corollary (L46):** Unspecified norm `‖·‖` — proofs assume `‖D(y)‖ ≤ 1` and monotonicity `|u_i| ≤ |v_i| ⇒ ‖u‖ ≤ ‖v‖`, which hold for `ℓ₂`/spectral (`ℓ_p` induced) norms, not general norms.
3. **P2 Consequence (L32):** "nonlinear part ... is a small correction **exactly when** inputs are small." — P2 is only an upper bound: for large `‖y‖`, `q(y)` saturates so `F(y) = y + O(1) ≈ Iy` also has `O(1/‖y‖) → 0` relative linear residual, and `q(y)−y ∈ ker(P)` or small `‖P‖` makes it small for any `y`.
4. **P2 Consequence (L32):** "residual of the best linear map on data, which is at most the residual of `I+P`." — True in-sample only (not guaranteed on E2's held-out test split) and for K1 only; M4's small-`y` linearization is `(I + P/4 + P²/32)⁴`, not `I+P`.
5. **P3 Title (L34):** "When is a one-step map an ODE flow? **Exactly when it does not fold**" — Misses the non-folding critical boundary `det DF_h ≥ 0` with `det DF_h(y₀)=0` (`F₁(y)=y−q(y)` is injective and never folds yet is not a diffeomorphism or ODE flow).
6. **P3 Composition (L46, L48, on `main`) & Consequence (L52):** "not the time-one map of any ODE" omits smoothness/local Lipschitzness (required for solution uniqueness), and "The sign of `det DM` can be positive" holds at evaluated points (globally `det DM` must vanish somewhere). Consequence says "the trained **block**" rather than individual layer `F_i`.
7. **P4 Title (L50):** "**Volume depends only on the diagonal of P**" (and `protocol.md` L48) — False when `diag(P) ≠ 0`: off-diagonal entries steer `y(s)` and change `q'(y_i(s))` (`1.000` vs `0.126`). Only instantaneous divergence at fixed `z`, volume preservation at `diag(P)=0`, and the bound `∑|P_ii|` depend solely on `diag(P)`.
8. **P5 Statement (L60):** "For a smooth field the global error ... is `≤ C N^{-p}`, with `C` depending on the bounds of `f` and its derivatives on the trajectory." — General smooth fields require existence on `[0,1]`, `N ≥ N₀`, and derivative bounds up to order `p+1` on a neighborhood covering numerical stages.
9. **P5 Statement (L60):** "Halving the step divides the error by `2^p`." — False literally (contradicts L80 "P5 is asymptotic"); holds only asymptotically as `N → ∞` when the leading error term `e_p(1) ≠ 0`.
10. **P5 Consequence (L64):** "Consistency from 4 to 16 midpoint steps is a property of the discretization and of the size of `P`, **not of training through the solver**." — P5 fixes `P` and `y`; training through the solver can change `‖P‖`, the structure of `P`, and the distribution of `y`, changing the 4-vs-16 error.
11. **P6 (L68):** "at equal function class the second form is available, with width `B/(2d)`." — Width `⌊B/(2d)⌋ = 3075` has a strictly *larger* function class at budget `B`; equal function class to `w=1200` uses `2dw = 1,843,200 < B`.
12. **P7 Statement (L72) & Scope (L80):** "P1, P3, P4 and P7 are exact for the stated maps." — P7 is exact only for **dense unconstrained** `P` (`R1`) under pure equal-LR GF without weight decay, not for the other stated linear maps `T` (diagonal) or `T2` (low-rank).


## P8. Adversarial check of "Why one Euler step folds and one midpoint step does not"

**Verdict:** **wrong** as written (sub-parts: Euler parity = *correct with an added hypothesis*; frozen midpoint & even-degree Taylor `T_{2k}` = *correct with clarifications*; K8 claim = *wrong*).

### Findings

1. **Euler statement (L91–93):**
   - *Non-diagonalizable `PD` & multiplicity:* By Schur triangularization over `C`, `det(I + hPD) = ∏ (1 + hλ_i)` holds for every real matrix `PD` (including defective ones) when eigenvalues are counted with **algebraic** multiplicity. Geometric multiplicity fails (e.g. Jordan block `J = [[-2, 1], [0, -2]]` has geometric multiplicity 1 (odd), algebraic multiplicity 2 (even), and `det(I + J) = +1`).
   - *Eigenvalues at `−1` (bug):* "`so its sign is (−1)^m`" is **false** when `−1 ∈ spec(hPD)`: then `det(I + hPD) = 0` (sign `0`), not `(−1)^m` (counterexample: `hPD = diag(−2, −1)` has `m = 1`, `(−1)^m = −1`, yet `det = 0`). Also non-real conjugate pairs contribute `|1 + hλ|² > 0` **strictly** (never `0`).
   - *Fix:* State "provided `−1` is not an eigenvalue of `hPD` (otherwise `det = 0`)" and specify **algebraic** multiplicity; write `|1 + hλ|² > 0` for non-real pairs.

2. **Midpoint with frozen response (`D′ = D`, L95–97):**
   - *Nonnegativity & equality:* For any real matrix `A = hPD` (including non-diagonalizable ones, via Schur triangularization), `det(I + A + A²/2) = ∏ (1 + x_i + x_i²/2) ≥ 0` for every step size `h`: real eigenvalues give `((x+1)² + 1)/2 ≥ 1/2 > 0`, and non-real conjugate pairs give `|1 + x + x²/2|² ≥ 0`. Equality holds **if and only if** `A = hPD` (not `PD`) has `−1 ± i` as eigenvalues. **Correct** once `x_i` is specified as the algebraic-multiplicity eigenvalues of `A = hPD` and "frozen during the step, `D′ = D`" is clarified to mean freezing the Jacobian factor `D(u) = D(y)` (equivalently applying midpoint to the linearized ODE `y′ = (PD)y`), not merely freezing a state-dependent diagonal in the forward pass.

3. **RK4, even-degree Taylor polynomials of `exp`, and K8 (`ISRU_DLayer`, L99):**
   - *Even-degree `T_{2k}` & RK4:* Every `T_{2k}(x) = ∑_{j=0}^{2k} x^j / j!` (`k ≥ 1`, including RK4's stability polynomial `T_4`) is strictly positive on `R` (induction: `T_{2k}″ = T_{2k−2} > 0`, so the unique real minimizer satisfies `T_{2k−1}(x_*) = 0`, hence `x_* ≠ 0` and `T_{2k}(x_*) = x_*^{2k}/(2k)! > 0`). Thus `det T_{2k}(A) ≥ 0` for all real `A`, with equality iff `A` has an eigenvalue among the `2k` complex roots of `T_{2k}` (NOT `−1 ± i` for `k ≥ 2`, e.g. `T_4` roots are `−1.596 ± 1.096i`, `−0.404 ± 2.517i`). For nonlinear RK4 on `y′ = P q(y)`, `T_4(hPD)` again holds only in the frozen/linearized Jacobian, not for real stage-refreshed RK4.
   - *K8 (`ISRU_DLayer` in `ffn.py`, L29–46) — **WRONG** as stated:* `ISRU_DLayer(orders=8)` computes `F_{K8}(x) = T_8(P Δ(x)) x` with `Δ(x) = diag((1 + c x_i²)^{−1/2})`, which (a) uses `Δ(x) ≠ D(x) = diag((1 + c x_i²)^{−3/2})`, and (b) still depends on `x`! Differentiating with respect to `x` gives `DF_{K8}(x) = T_8(P Δ(x)) + (D_x[T_8(P Δ(x))] ·) x`. In 1D (`u = p d(x)`, `s = cx²/(1+cx²) ∈ [0,1)`), `F′_{K8}(x) = T_8(u) − s u T_7(u) ∼ ((1 − 8s)/8!) u^8 < 0` whenever `s > 1/8` (`|x| > 1/√(7c) ≈ 0.345`) and `|u|` is large — **even for positive `p`** (`p = +3.0, x = 1.163` gives `F′_{K8} = −0.928 < 0` while `T_8(p d) = +6.374 > 0`; `p = −5.0` gives `−1.193 < 0`). Because `F_{K8}(x) − x` is bounded (`‖(PΔ(x))^k x‖₂ ≤ ‖P‖₂^k √(w/c)`), `F_{K8}` has degree `+1` and genuinely folds (`≥ 3` preimages; verified below in 1D and 4D).
   - *Fix:* Remove "It applies to K8 in this frozen form" (or restrict it explicitly to the frozen linear factor `T_8(P Δ(x))`, noting that `T_8(P Δ(x)) ≠ DF_{K8}(x)` and that the actual `ISRU_DLayer` map K8 *can* have `det DF_{K8} < 0` and fold because of `D_x Δ(x)`). State explicitly that `T_{2k}` has its own complex roots (not `−1 ± i`) and that nonlinear RK4 also refreshes `D`.

4. **Claims in P8 stronger than their proofs:**
   - **Title (L87):** "Why one Euler step folds and one midpoint step does not" — real midpoint *does* fold (`D′ ≠ D`), frozen midpoint can still hit `det = 0` at `−1 ± i`, and Euler only folds when `m` is odd and `−1 ∉ spec(hPD)`.
   - **Euler sign (L91):** "`so its sign is (−1)^m`" omits `−1 ∉ spec(hPD)` and "algebraic" multiplicity.
   - **RK4 / K8 (L99):** "The same holds for RK4 ..." implies the same equality roots (`−1 ± i`) and omits that nonlinear RK4 refreshes `D`; "It applies to K8 in this frozen form" falsely equates the frozen linear matrix `T_8(P Δ(x))` with `DF_{K8}(x)`.
   - **Consequence (L101):** "flip a direction (an eigenvalue of `hPD` below `−1`), which no ODE flow can do" — an ODE flow *can* flip directions in even pairs (e.g. 2D rotation `P = π[[0,−1],[1,0]]` has `DΦ₁(0) = exp(P) = −I₂`, eigenvalues `−1, −1`, `det = +1`); what no smooth ODE flow can do is reverse orientation (`det < 0`, odd number of flipped directions).

### Numerical check for P8

Script (`numpy 2.5.1`, `scipy 1.18.0`, local CPU, ~2 s):

```python
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import expm

rng = np.random.default_rng(0)
c = 1.2
d_fn = lambda x: (1.0 + c * x * x) ** (-0.5)

def T_mat(A, deg):
    out, term = np.eye(A.shape[0]), np.eye(A.shape[0])
    for k in range(1, deg + 1):
        term = (term @ A) / k; out = out + term
    return out

# 1. Euler: generic parity, eigenvalue at -1, defective Jordan block
mismatches = sum(
    np.sign(np.linalg.det(np.eye(6) + A)) != (-1) ** int(np.sum((np.abs(ev.imag) < 1e-10) & (ev.real < -1.0)))
    for A in [rng.standard_normal((6, 6)) * 1.5 for _ in range(500)]
    for ev in [np.linalg.eigvals(A)]
)
A_m1, J_def = np.diag([-2.0, -1.0]), np.array([[-2.0, 1.0], [0.0, -2.0]])
print(f"Euler generic: mismatches={mismatches}/500 | eig=-1 (m=1): det={np.linalg.det(np.eye(2)+A_m1):.3f} | Jordan(-2): det={np.linalg.det(np.eye(2)+J_def):.3f}")

# 2. Frozen midpoint (T2) & T4/T8 on random real matrices + complex roots
neg = [0, 0, 0]
for _ in range(500):
    A = rng.standard_normal((6, 6)) * rng.uniform(0.5, 5.0)
    for i, deg in enumerate((2, 4, 8)): neg[i] += int(np.linalg.det(T_mat(A, deg)) < -1e-12)
A_r2 = np.array([[-1.0, -1.0], [1.0, -1.0]])
r4 = np.roots([1/24, 1/6, 1/2, 1, 1])[0]
A_r4 = np.array([[r4.real, -r4.imag], [r4.imag, r4.real]])
print(f"Frozen det<0 (/500): T2={neg[0]}, T4={neg[1]}, T8={neg[2]} | det(T2 at -1+-i)={np.linalg.det(T_mat(A_r2,2)):.1e}, det(T4 at r4)={np.linalg.det(T_mat(A_r4,4)):.1e}, det(T4 at -1+-i)={np.linalg.det(T_mat(A_r2,4)):.3f}")

# 3. K8 (ISRU_DLayer, orders=8): true Jacobian vs frozen T8(P Delta(x)) in 1D and 4D
def k8_fwd(x, P):
    diag, term, out = d_fn(x), x.copy(), x.copy()
    for k in range(1, 9): term = (P @ (term * diag)) / k; out = out + term
    return out
def fd_jac(fn, x, eps=1e-7):
    m = len(x); J = np.zeros((m, m))
    for j in range(m): e = np.zeros(m); e[j] = eps; J[:, j] = (fn(x + e) - fn(x - e)) / (2 * eps)
    return J

for p, x0 in [(3.0, 1.163), (5.0, 0.845), (-5.0, 0.568)]:
    P1 = np.array([[p]])
    df_fd = float(fd_jac(lambda z: k8_fwd(z, P1), np.array([x0]))[0, 0])
    frz = float(T_mat(P1 * d_fn(x0), 8)[0, 0])
    print(f"K8 1D p={p:+.1f} x={x0:.3f}: true F'={df_fd:.3f} (<0), frozen T8(Pd)={frz:.3f} (>0)")

z5 = float(k8_fwd(np.array([0.845]), np.array([[5.0]]))[0])
xs = np.linspace(0.0, 50.0, 50000)
vs = np.array([float(k8_fwd(np.array([xi]), np.array([[5.0]]))[0]) - z5 for xi in xs])
idx = np.where(np.sign(vs[:-1]) * np.sign(vs[1:]) < 0)[0]
r_k8 = [brentq(lambda xi: float(k8_fwd(np.array([xi]), np.array([[5.0]]))[0]) - z5, xs[i], xs[i+1]) for i in idx]
s_k8 = [int(np.sign(fd_jac(lambda z: k8_fwd(z, np.array([[5.0]])), np.array([r]))[0, 0])) for r in r_k8]
print(f"K8 1D p=+5 fold z={z5:.3f}: roots={[round(r,3) for r in r_k8]}, signs={s_k8}, sum={sum(s_k8)}")

for _ in range(200):
    P4 = rng.standard_normal((4, 4)); P4 = P4 / np.linalg.norm(P4, 2) * 4.0; x4 = rng.standard_normal(4)
    dt_k8, df_k8 = float(np.linalg.det(fd_jac(lambda z: k8_fwd(z, P4), x4))), float(np.linalg.det(T_mat(P4 * d_fn(x4)[None, :], 8)))
    if dt_k8 < 0 and df_k8 > 0:
        print(f"K8 4D ||P||=4: true det(DF_K8)={dt_k8:.3f} (<0), frozen det(T8(P Delta))={df_k8:.3f} (>0)"); break

# 4. ODE flow flipping directions in pairs
Dphi = expm(np.pi * np.array([[0.0, -1.0], [1.0, 0.0]]))
print(f"ODE 2D flip: diag(exp(pi J))={[round(float(v),3) for v in np.diag(Dphi)]}, det={np.linalg.det(Dphi):.3f}")
```

Output (exit code 0):

```text
Euler generic: mismatches=0/500 | eig=-1 (m=1): det=0.000 | Jordan(-2): det=1.000
Frozen det<0 (/500): T2=0, T4=0, T8=0 | det(T2 at -1+-i)=0.0e+00, det(T4 at r4)=7.7e-30, det(T4 at -1+-i)=0.139
K8 1D p=+3.0 x=1.163: true F'=-0.928 (<0), frozen T8(Pd)=6.374 (>0)
K8 1D p=+5.0 x=0.845: true F'=-25.455 (<0), frozen T8(Pd)=38.713 (>0)
K8 1D p=-5.0 x=0.568: true F'=-1.193 (<0), frozen T8(Pd)=0.873 (>0)
K8 1D p=+5 fold z=32.712: roots=[0.298, 0.845, 27.754], signs=[1, -1, 1], sum=1
K8 4D ||P||=4: true det(DF_K8)=-0.150 (<0), frozen det(T8(P Delta))=0.052 (>0)
ODE 2D flip: diag(exp(pi J))=[-1.0, -1.0], det=1.000
```


## P9. Adversarial check of "An absorbed linear factor amplifies the step of a sign-like optimizer" (and E7)

**Verdict:** **correct with an added hypothesis** for the first-order sign-step identity itself (requires `P` dense/unconstrained and unshared, equal learning rate `η > 0`, zero weight decay, differentiable `L` with locally Lipschitz `∇L` for the `O(η²)` remainder, and `G ≠ 0`), **with overclaims** in the Title, Consequence, and E7 readings (both E7a and E7b have trivial-reading traps and confounders).

### Findings

1. **First-order identity, output side `V = W A`, and zero-gradient entries:**
   - *Input side (`V = A W`, `A = I + P`):* With `P ∈ R^{w×w}` unconstrained and unshared, equal `η > 0`, zero weight decay, and `G ≠ 0`, `∂L/∂W = AᵀG`, `∂L/∂P = GWᵀ`, and `ΔV = A ΔW + ΔP W + ΔP ΔW`, giving `ΔL^{(1)} = ⟨G, A ΔW + ΔP W⟩ = −η(‖AᵀG‖₁ + ‖GWᵀ‖₁)` and `κ = (‖AᵀG‖₁ + ‖GWᵀ‖₁) / ‖G‖₁`. Fails for structured `P` (`T` diagonal replaces `‖GWᵀ‖₁` with `∑_i |(GWᵀ)_{ii}|`; `T2` low-rank `P = BC` replaces it with `‖GWᵀCᵀ‖₁ + ‖BᵀGWᵀ‖₁`).
   - *Output side (`V = W A`):* `∂L/∂W = GAᵀ` and `∂L/∂P = WᵀG`, giving `ΔL^{(1)} = −η(‖GAᵀ‖₁ + ‖WᵀG‖₁)` and `κ_out = (‖GAᵀ‖₁ + ‖WᵀG‖₁) / ‖G‖₁` — identical to the input formula via `Vᵀ = AᵀWᵀ` since `‖Mᵀ‖₁ = ‖M‖₁`. **Exact.**
   - *Zero-gradient entries:* At any entry where a gradient component is `0`, `0 · sign(0) = 0 = |0|` holds for any bounded convention `sign(0) ∈ [−1, 1]`, so the first-order inner product is unaffected; under the standard convention `sign(0) = 0` (matching Adam's `0/(0 + ε) = 0`), zero entries also leave `ΔP ΔW` unchanged. However, when the *entire* matrix `G = 0`, `κ = 0/0` is undefined, so `G ≠ 0` must be stated.

2. **`κ > 1` at `P = 0`, and `κ < 1` when `P ≠ 0`:**
   - At `P = 0` (given `G ≠ 0`), `A = I` gives `κ = 1 + ‖GWᵀ‖₁ / ‖G‖₁ > 1` iff `GWᵀ ≠ 0`. **Correct.**
   - When `P ≠ 0`, **`κ < 1` is easy**: (a) shrinking `A` — 1D `P = −0.9` (`A = 0.1`), `W = 0.1`, `G = 1` gives `κ = 0.200 < 1` (and `P = −I, W = 0, G ≠ 0` gives `κ = 0`); (b) even for **orthogonal** `A` (`‖A‖₂ = 1`, zero Euclidean contraction!), 2D 45° rotation `A = [[1, −1], [1, 1]]/√2`, `G = [1, 1]ᵀ`, `W = [0.1, 0.1]ᵀ` gives `κ = (√2 + 0.4)/2 = 0.907 < 1`, because `‖·‖₁` is not rotationally invariant.

3. **How well the sign step stands for AdamW (`β = (0.9, 0.95)`, `wd = 0`), and what does not survive:**
   - *Step `t = 1`:* `m̂₁ = g₁` and `√v̂₁ = |g₁|`, so `Δθ₁ = −η g₁/(|g₁| + ε) ≈ −η sign(g₁)` whenever `|g₁| ≫ ε = 10⁻⁸` — exact SignGD match.
   - *Later steps (`t ≫ 20`):* Matches SignGD only if gradients are nearly constant (high SNR `|μ| ≫ σ`). Under noisy minibatches (`|μ| ≪ σ`), `|m̂_t|/√v̂_t` shrinks to `~√((1−β₁)/(1+β₁)) ≈ 0.229` (`mean|u| ≈ 0.217`) and lags via 10-step momentum. If `G` and `GWᵀ` had identical isotropic SNR, the shrinkage would mostly cancel in the ratio; when the signal is **anisotropic** relative to `W`, `P` and `W` have different SNRs and actual AdamW amplification on the true loss diverges sharply from single-batch `κ` (below: `4.339` vs `k_batch = 2.236` when aligned with top singular directions of `W`, and `1.067` vs `k_batch = 2.202` when anti-aligned).
   - *What does NOT survive in Consequence:* "`the extra factor acts like a larger learning rate on the effective weights`." Even for exact SignGD at `P = 0`, `ΔV_factor = −η(sign(G) + sign(GWᵀ)W)` is **not** a scalar multiple of `ΔV_direct = −η sign(G)` (`cos = 0.825`, `‖ΔV_factor‖_F / ‖ΔV_direct‖_F = 2.278 ≠ κ = 2.381`): it adds an anisotropic row-space-of-`W` component, and under noisy AdamW it selectively amplifies directions aligned with `W` while leaving unaligned directions near `1×`.

4. **Size of `ΔP ΔW` at project scales (`w = 1200, d = 768, η = 5×10⁻⁵`, Xavier `W`):**
   - For generic (full-rank) `G`: `‖ΔP ΔW‖_F / ‖ΔV^{(1)}‖_F ∼ O(η√w) = 7.600×10⁻⁴` (`< 0.1%`), negligible.
   - For worst-case coherent rank-1 `G = uvᵀ` with `sign(u) = sign(Wv)`: `‖ΔP ΔW‖_F / ‖A ΔW‖_F = w η = 0.060` (`6.0%`; `2.7%` of `‖ΔV^{(1)}‖_F`), still small for one step at `5×10⁻⁵` (though `24%` of `‖A ΔW‖_F` at `4×` LR `2×10⁻⁴`, and shrunk by `~0.22² ≈ 0.05×` under noisy AdamW).
   - First order is therefore adequate for **one step** of `ΔV` at `η = 5×10⁻⁵`, but P9's `ΔL` expansion also omits the **loss Hessian term** `(1/2) ΔVᵀ (∇²_V L) ΔV = O(η²)`, which — not `ΔP ΔW` — typically governs one-step `ΔL` accuracy.

5. **Can E7a and E7b test P9? Confounders and trivial-reading traps:**
   - **E7a trivial-reading trap:** On *untrained* Xavier `W (1200×768)` + Kaiming `P` with pure white-noise `G` (zero training, zero signal), dimensional geometry `(w/√d)√(2/(w+d)) ≈ 1.380` ALREADY yields `κ_in = 2.535`, `κ_out = 2.532` (`2.381` at `P = 0`) — **dead center in E7a's `[1.5, 3.0]` reading**! When minibatch noise dominates `G`, single-batch `κ` stays at `~2.2` whether actual AdamW amplification on the true loss is `4.34×` or `1.07×`. E7a also ignores saved AdamW `(m_t, v_t)`, is sensitive to `A ↔ W` norm rescaling (`V = (αA)(α⁻¹W)`), and does not specify live vs EMA weights (must be live).
   - **E7b confounders & trivial-reading trap:**
     - *Reading 1 (`R1` vs `N1`):* `N1` does not match `R1`'s initialization (`N1i` does — `ffn.py` L246–254). Comparing separate checkpoints at epochs 20/60/100 confounds `P` with different denominators `‖FFN_before(x)‖`, different inputs `x` (each model's own activations), different loss/gradient scales, non-FFN updates during steps 2–8, and different AdamW histories; also relative output step `u` is not P9's directional loss ratio `κ`.
     - *Reading 2 (Spearman over 6 arms):* **Trivial-reading trap.** Four of the six arms (`N1, N1i, N1i-2x, N1i-4x`) explicitly sweep LR `1×/2×/4×` whose FID ordering was already seen before registration (`protocol.md` L110). Scaling LR mechanically orders `u`, nearly guaranteeing `ρ ≤ −0.7` (which at `n = 6` has two-sided `p ≈ 0.11`, not significant at 5%) regardless of `R1` or nonlinear `K1` (outside P9).
   - *Fix for E7:* Add a random-`G` null baseline and actual AdamW `(m_t, v_t)` first-order loss-drop ratio to E7a (explicitly on live weights). For E7b, compare `R1` against `N1i` (not only `N1`), and add a **paired same-checkpoint control**: collapse a live `R1` checkpoint to its exact-function MLP (`V = AW`) and measure 1-step `ΔL` and `u` on identical `(x, batch)` with matched optimizer states.

6. **Claims in P9 (and E7) stronger than their proofs:**
   - **Title (L107):** "amplifies" holds unconditionally only at `P = 0` (`GWᵀ ≠ 0, G ≠ 0`); for `P ≠ 0`, `κ < 1` occurs even for orthogonal `A`.
   - **Setting/Statement/Proof (L111–119):** Omits dense/unconstrained/unshared `P`, equal `η > 0`, zero weight decay, `G ≠ 0`, `C²`/Lipschitz `∇L`, and the `O(η²)` loss Hessian term in `ΔL`.
   - **Consequence (L121):** "acts like a larger learning rate on the effective weights" overclaims a scalar LR; even SignGD is anisotropic (`cos = 0.825`), and noisy AdamW's amplification is SNR- and direction-dependent.
   - **E7 (`protocol.md` L114–121):** E7a's `[1.5, 3.0]` passes trivially on untrained random matrices + noise (`~2.53`); E7b Reading 1 is confounded by init/checkpoint norms/inputs (`N1` vs `N1i`), and Reading 2's Spearman is mechanically driven by the `1×/2×/4×` LR sweep in 4 of 6 arms.

### Numerical check for P9

Script (`numpy 2.5.1`, local CPU, ~1 s):

```python
import numpy as np

rng = np.random.default_rng(0)

# 1. Exact first-order identity (input V=AW, output V=WA) with zero-gradient entries
w, d, eta = 8, 6, 1e-6
A = np.eye(w) + rng.standard_normal((w, w)) * 0.3
Win, Wout = rng.standard_normal((w, d)) * 0.5, rng.standard_normal((d, w)) * 0.5
Gin, Gout = rng.standard_normal((w, d)), rng.standard_normal((d, w))
Gin[0, :] = 0.0; Gout[:, 0] = 0.0
lhs_in = float(np.sum(Gin * (A @ (-eta * np.sign(A.T @ Gin)) + (-eta * np.sign(Gin @ Win.T)) @ Win)))
rhs_in = -eta * float(np.sum(np.abs(A.T @ Gin)) + np.sum(np.abs(Gin @ Win.T)))
lhs_out = float(np.sum(Gout * ((-eta * np.sign(Gout @ A.T)) @ A + Wout @ (-eta * np.sign(Wout.T @ Gout)))))
rhs_out = -eta * float(np.sum(np.abs(Gout @ A.T)) + np.sum(np.abs(Wout.T @ Gout)))
print(f"Identity rel_err: in={abs(lhs_in-rhs_in)/abs(rhs_in):.2e}, out={abs(lhs_out-rhs_out)/abs(rhs_out):.2e}")

# 2. kappa < 1 examples when P != 0 (shrinking A and orthogonal 45-deg A)
A_rot = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
G_rot, W_rot = np.array([[1.0], [1.0]]), np.array([[0.1], [0.1]])
k_rot = float(np.sum(np.abs(A_rot.T @ G_rot)) + np.sum(np.abs(G_rot @ W_rot.T))) / float(np.sum(np.abs(G_rot)))
print(f"kappa<1 (P!=0): shrink(A=0.1,W=0.1)={(0.1+0.1):.3f} | orthogonal(45deg,||A||2=1)={k_rot:.3f}")

# 3. Project scale (w=1200, d=768, lr=5e-5, Xavier W, Kaiming P): null E7a, direction, dP dW
wL, dL, lr = 1200, 768, 5e-5
WL = rng.uniform(-np.sqrt(6/(wL+dL)), np.sqrt(6/(wL+dL)), (wL, dL))
WL_out = rng.uniform(-np.sqrt(6/(wL+dL)), np.sqrt(6/(wL+dL)), (dL, wL))
AL = np.eye(wL) + rng.uniform(-1/np.sqrt(wL), 1/np.sqrt(wL), (wL, wL))
GL, GL_out = rng.standard_normal((wL, dL)), rng.standard_normal((dL, wL))
k_p0 = 1.0 + float(np.sum(np.abs(GL @ WL.T))) / float(np.sum(np.abs(GL)))
k_in = float(np.sum(np.abs(AL.T @ GL)) + np.sum(np.abs(GL @ WL.T))) / float(np.sum(np.abs(GL)))
k_out = float(np.sum(np.abs(GL_out @ AL.T)) + np.sum(np.abs(WL_out.T @ GL_out))) / float(np.sum(np.abs(GL_out)))
dWL, dPL = -lr * np.sign(GL), -lr * np.sign(GL @ WL.T)
dV1, dV2 = dWL + dPL @ WL, dPL @ dWL
cos_dir = float(np.sum(dV1 * dWL) / (np.linalg.norm(dV1) * np.linalg.norm(dWL)))
v1 = rng.standard_normal(dL); G1 = np.outer(np.sign(WL @ v1), v1)
dW1, dP1 = -lr * np.sign(G1), -lr * np.sign(G1 @ WL.T)
print(f"Null E7a (1200x768, random G): kappa(P=0)={k_p0:.3f}, R1-init in/out={k_in:.3f}/{k_out:.3f} (all in [1.5,3.0])")
print(f"P=0 step vs direct: kappa={k_p0:.3f}, ||dV1||/||dV_dir||={np.linalg.norm(dV1)/np.linalg.norm(dWL):.3f}, cos={cos_dir:.3f}")
print(f"dP dW / dV1 (lr=5e-5): generic={np.linalg.norm(dV2)/np.linalg.norm(dV1):.3e} | coherent rk1 vs dW={np.linalg.norm(dP1@dW1)/np.linalg.norm(dW1):.3f}, vs dV1={np.linalg.norm(dP1@dW1)/np.linalg.norm(dW1+dP1@WL):.3f}")

# 4. AdamW (beta=(0.9,0.95), wd=0) at t=1 vs t=25..50 with aligned vs anti-aligned signal
wA, dA, b1, b2, eps = 64, 48, 0.9, 0.95, 1e-8
WA = rng.uniform(-np.sqrt(6/(wA+dA)), np.sqrt(6/(wA+dA)), (wA, dA))
U, _, Vt = np.linalg.svd(WA, full_matrices=False)
def adam(m, v, g, t):
    m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
    return m, v, (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
for name, Gt0 in [("aligned", 0.08 * (U[:, :4] @ Vt[:4, :])), ("anti-aligned", 0.08 * (U[:, -4:] @ Vt[-4:, :]))]:
    mW = vW = mV = vV = np.zeros_like(WA); mP = vP = np.zeros((wA, wA))
    kb, rb, rt, um = [], [], [], []
    for t in range(1, 51):
        Gt = Gt0 + rng.standard_normal((wA, dA)) * 0.02
        mW, vW, uW = adam(mW, vW, Gt, t); mP, vP, uP = adam(mP, vP, Gt @ WA.T, t); mV, vV, uV = adam(mV, vV, Gt, t)
        dVf, dVd = -(uW + uP @ WA), -uV
        kb.append(1.0 + float(np.sum(np.abs(Gt @ WA.T))) / float(np.sum(np.abs(Gt))))
        rb.append(float(np.sum(Gt * dVf) / np.sum(Gt * dVd)))
        rt.append(float(np.sum(Gt0 * dVf) / np.sum(Gt0 * dVd)))
        um.append(float(np.mean(np.abs(uV))))
    kt = 1.0 + float(np.sum(np.abs(Gt0 @ WA.T))) / float(np.sum(np.abs(Gt0)))
    print(f"AdamW {name:12s}: t=1 k={kb[0]:.3f}/adam={rb[0]:.3f} | t=25..50 med k_true={kt:.3f}, k_batch={np.median(kb[24:]):.3f}, adam_true={np.median(rt[24:]):.3f}, |u|={np.median(um[24:]):.3f}")
```

Output (exit code 0):

```text
Identity rel_err: in=0.00e+00, out=0.00e+00
kappa<1 (P!=0): shrink(A=0.1,W=0.1)=0.200 | orthogonal(45deg,||A||2=1)=0.907
Null E7a (1200x768, random G): kappa(P=0)=2.381, R1-init in/out=2.535/2.532 (all in [1.5,3.0])
P=0 step vs direct: kappa=2.381, ||dV1||/||dV_dir||=2.278, cos=0.825
dP dW / dV1 (lr=5e-5): generic=7.600e-04 | coherent rk1 vs dW=0.060, vs dV1=0.027
AdamW aligned     : t=1 k=2.219/adam=2.219 | t=25..50 med k_true=3.018, k_batch=2.236, adam_true=4.339, |u|=0.217
AdamW anti-aligned: t=1 k=2.170/adam=2.170 | t=25..50 med k_true=1.278, k_batch=2.202, adam_true=1.067, |u|=0.217
```
