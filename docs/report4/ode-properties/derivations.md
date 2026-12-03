# What can a hidden ODE add to an FFN? Derivations

2 December 2026 · Statements and proofs by Claude, corrected after an [adversarial check](../../../handoffs/20261202-odeprop-proofcheck/report.md) by Antigravity · Experiments: [protocol.md](protocol.md) · What is already published: [literature.md](literature.md)

## Setting

The FFN of the CelebA study is `FFN(x) = W_out F₂(σ(F₁(W_in x)))` with free trainable `W_in ∈ R^{w×d}` and `W_out ∈ R^{d×w}` (so `w ≠ d`; at `w = d` the code uses identities), no biases, `σ = SiLU`, `d = 768`. `‖·‖` is the Euclidean norm of vectors and the spectral norm of matrices. Each `F_i` is a map of `R^w` built from one operator `P` and the response `q(y) = y / √(1 + c y²)`, `c = 1.2`, elementwise:

| Block | F |
|---|---|
| Exact flow | `Φ₁`, time-one map of `y′ = P q(y)` |
| K1 | one Euler step, `F(y) = y + P q(y)` |
| M4 | four midpoint steps of size 1/4 |
| R1, T, T2 | linear: `F(y) = (I + P) y` with P dense, diagonal, or of rank at most 192 |

Facts used throughout. `q` is smooth, odd and increasing, `0 < q′(y) = (1 + c y²)^{−3/2} ≤ 1`, and `|q| < 1/√c`. Write `D(y) = diag(q′(y_i))`. The field `f(y) = P q(y)` has `Df = P D(y)` with `‖Df‖ ≤ ‖P‖`, so it is globally Lipschitz and bounded, and the flow `Φ_t` exists for all t.

## P1. Linear flows are absorbed exactly

**Statement.** If `F₁ = A₁` and `F₂ = A₂` are linear, the block equals the ungated MLP `W_out′ σ(W_in′ x)` of the same width with `W_in′ = A₁ W_in` and `W_out′ = W_out A₂`, for every x. The set of functions of the block with linear flows equals the set of functions of ungated MLPs of width w. Its FFN parameters fall from `2dw + 2w²` to `2dw` for dense operators.

**Proof.** `W_out A₂ σ(A₁ W_in x) = (W_out A₂) σ((A₁ W_in) x)`. Conversely `A_i = I` gives every ungated MLP. ∎

**Consequence.** R1, T and T2 are ungated MLPs at inference. A linear flow adds no function. It can only change training (P7).

## P2. How far a one-step ISRU flow is from an absorbed one

**Statement.** For every y, `‖F(y) − (I + P) y‖ ≤ ‖P‖ ‖q(y) − y‖ ≤ (c/2) ‖P‖ ‖y³‖` for K1, with the cube elementwise.

**Proof.** `F(y) − (I+P) y = P (q(y) − y)`. For `y ≥ 0`, `0 ≤ y − q(y) = y (1 − (1 + c y²)^{−1/2}) ≤ c y³/2`, because `1 − (1 + u)^{−1/2} ≤ u/2` for `u ≥ 0`. Oddness covers `y < 0`. ∎

**Consequence.** The correction is small when inputs are small (this is an upper bound, so it can also be small for other reasons, for example when q saturates or P is small). On the data it was fitted to, the best linear map has a residual no larger than that of `I + P`. On a held-out split, or for M4, whose small-input linearization is not `I + P`, this is not guaranteed.

## P3. When is a one-step map an ODE flow? When `det DF_h > 0` everywhere

Let `F_h(y) = y + h P q(y)`, `h > 0`. "ODE" below means a smooth, possibly time-dependent, ODE on `R^w` whose solutions exist on [0, 1]. An autonomous ODE is a stronger requirement and is not claimed.

**Statement.** The following are equivalent: (i) `det DF_h(y) > 0` for every y; (ii) `F_h` is a diffeomorphism of `R^w`; (iii) `F_h` is the time-one map of an ODE. If `det DF_h(y₀) < 0` at one point, then `F_h` is not injective ("folds"), and arbitrarily near `F_h(y₀)` there are points with at least three preimages. The boundary case, `det DF_h ≥ 0` with a zero somewhere, is neither a fold of this kind nor an ODE flow: `F(y) = y − q(y)` is injective with `F′(0) = 0`.

**Proof.**
- *(i) ⇒ (ii).* `‖F_h(y) − y‖ ≤ h‖P‖ √(w/c)`, so `F_h` is proper. A proper local diffeomorphism of `R^w` is a diffeomorphism (Hadamard).
- *(ii) ⇒ (i).* A diffeomorphism has a nonvanishing determinant. Along `y = (R, …, R)`, `q′(R) → 0`, so `DF_h → I` and the determinant is positive somewhere. Being continuous and nonvanishing on the connected space, it is positive everywhere.
- *(iii) ⇒ (i).* The time-one map of an ODE with solutions on [0, 1] has `det DΨ₁ = exp ∫ div > 0` (Liouville).
- *(ii) ⇒ (iii).* `F_h(0) = 0`. The family `F_{h,t}(y) = F_h(ty)/t = y + hP(y ⊙ (1 + c t² y²)^{−1/2})` extends smoothly to `t = 0`, where it is the linear map `DF_h(0)`, and each `F_{h,t}` is a diffeomorphism with smooth inverse, jointly in t and the argument, by the inverse function theorem. `GL⁺(w)` is path-connected, so `DF_h(0)` is joined to I by a smooth path. The two pieces are joined after a smooth reparameterization that is flat at the join, which gives an isotopy `G_t`, `t ∈ [0, 1]`, smooth in t. The field `X_t = (∂_t G_t) ∘ G_t^{−1}` is smooth and generates it, so its time-one map is `F_h`.
- *Folds.* `s ↦ y + s h P q(y)` is a proper homotopy from the identity, so `F_h` has degree +1. If `det DF_h(y₀) < 0`, a neighborhood U of `y₀` maps diffeomorphically onto a neighborhood of `F_h(y₀)`. By Sard there is a regular value z in it, arbitrarily near `F_h(y₀)`, with finitely many preimages. The one in U has sign −1 and the signs sum to +1, so there are at least two more with sign +1. ∎

**Composition.** Let `M = M_N ∘ … ∘ M₁`, with every `M_j` smooth and `M_j − id` bounded, as Euler and midpoint steps of `P q` are. If one step has `det DM_j(z) < 0` at some z, then M is not injective, so M is not the time-one map of any ODE.

*Proof.* Each `M_j` is proper with a proper homotopy to the identity, so it has degree +1 and is surjective. The fold argument applies to any smooth map that differs from the identity by a bounded map, so `M_j` is not injective: there are `a ≠ b` with `M_j(a) = M_j(b)`. The map `M_{j−1} ∘ … ∘ M₁` (the identity for j = 1) is surjective, so a and b have preimages `a′ ≠ b′`, and `M(a′) = M(b′)`. ∎

At a given point the sign of `det DM` can still be positive, because two reversed steps cancel (a four-midpoint example with steps 3.557, 2.868, −0.018, −1.505 is in the check). Globally `det DM` must vanish somewhere, since M is proper and not injective. Steps are therefore counted, not only the full map.

**Corollary (sufficient step size).** `h‖P‖ < 1` implies `det DF_h > 0`: `‖s h P D(y)‖ < 1` makes `I + s h P D(y)` invertible for `s ∈ [0, 1]`, so the determinant keeps the sign it has at `s = 0`. A midpoint step `M_h(y) = y + h P q(y + (h/2) P q(y))` has `‖DM_h − I‖ ≤ a(1 + a/2)` with `a = h‖P‖`, which is below 1 for `a < √3 − 1 ≈ 0.732`. M4 uses `h = 1/4`, so `‖P‖ < 4(√3 − 1) ≈ 2.928` is sufficient for every step. Neither bound is necessary.

**Consequence.** A negative determinant at one real token proves that the trained map `F_i`, and for a multi-step map the composition above, is not the flow of any ODE. It says nothing about the whole block `W_out F₂ σ F₁ W_in`. Positive samples prove nothing about other tokens.

## P4. Volume: preserved when diag(P) = 0

**Statement.** For the exact flow, with `y(s) = Φ_s(y)`, `log det DΦ₁(y) = ∫₀¹ Σ_i P_ii q′(y_i(s)) ds`. If every `P_ii = 0` the flow preserves volume, and in general `|log det DΦ₁| ≤ Σ_i |P_ii|`.

**Proof.** Liouville gives `d/dt log det DΦ_t(y) = tr(P D(y(t))) = Σ_i P_ii q′(y_i(t))`. The bound uses `0 < q′ ≤ 1`. ∎

The off-diagonal entries still matter when `diag(P) ≠ 0`, because they steer `y(s)` and so change `q′(y_i(s))`. Only the instantaneous divergence at a fixed point, volume preservation and the bound depend on the diagonal alone.

For one Euler step the value is `log |det(I + PD)|`, which needs `det(I + PD) ≠ 0`. While the spectral radius of `PD` is below 1, the determinant is positive and the value equals `tr(PD) − ½ tr((PD)²) + …`. With `diag(P) = 0` the second term need not vanish: it is negative for symmetric P (contraction) and positive for skew-symmetric P (expansion). K1 can therefore contract or expand where its ODE does neither.

## P5. Accuracy of the hidden solve

**Statement (classical).** For f smooth with globally bounded derivatives, as `P q` has, a one-step method of order p with N steps over unit time has global error `≤ C N^{−p}`, for N large enough, with C depending on the derivatives up to order p + 1 in a neighborhood of the trajectory that contains the numerical stages. Euler has p = 1, midpoint p = 2, RK4 p = 4. If the leading error coefficient at the end point is nonzero, the error ratio between N and 2N steps tends to `2^p` as N grows.

**Source.** Hairer, Nørsett and Wanner, *Solving Ordinary Differential Equations I*. Not verified: the book could not be opened, so a page number is still missing.

**Consequence.** Accuracy from 4 to 16 midpoint steps depends on the solver and on P and the inputs. Training through the solver can change all of these, so P5 alone does not say whether a trained model is consistent. The comparison of K1 and M4 (registered reading 3.1, "generic") is an observation about these two models. The error constant grows with `‖P‖`, which can be tested across flows and epochs.

## P6. What the operator costs in width

At an FFN budget B, `2dw + 2w² ≤ B` with dense operators. Without them, a width-w block costs `2dw`. By P1 a linear operator adds no function at fixed w, so it spends `2w²` parameters that a wider block could use: at `B = 4,723,200` the width is 1200 with dense operators and `⌊B/(2d)⌋ = 3075` without (T realizes 3071). The 3075-wide block has a strictly larger function class than the 1200-wide one. The 1200-wide class costs only `2dw = 1,843,200`. Whether width helps the trained model is an empirical statement.

## P7. A linear flow changes the training dynamics, not the class

**Statement.** Let the loss depend on `V = A W` with `A = I + P`, where P is dense and unconstrained and is not shared with another map. Under gradient flow with equal learning rates and no weight decay, with `∇ = ∂L/∂V`, `dV/dt = −(A Aᵀ ∇ + ∇ Wᵀ W)`. Without A, `dV/dt = −∇`.

**Proof.** `∂L/∂A = ∇ Wᵀ` and `∂L/∂W = Aᵀ ∇`, so `dV/dt = Ȧ W + A Ẇ = −∇ Wᵀ W − A Aᵀ ∇`. ∎

**Consequence.** The operator preconditions the gradient of the effective weights (linear overparameterization). The output side `V_out = W_out A₂` is the same with transposes. The formula does not hold for diagonal or low-rank P, and the recipe uses AdamW (weight decay 0), where the update is a normalized, basis-dependent one and the conserved quantity of the flow is lost. The size and sign of the effect are therefore empirical. The comparison is R1 against the same shell without P (Addendum 6, N1).

## P8. Orientation of one Euler step, and of midpoint with a frozen response

*Status: derived on 3 December after the S1 results were seen, as an explanation. The first version was wrong in four places and was corrected after the [adversarial check](../../../handoffs/20261202-odeprop-proofcheck/report.md). The E3 results had not been read when it was first written.*

**Statement (Euler, exact).** At any y, `det(I + hPD) = ∏ (1 + hλ_i)` over the eigenvalues of `PD(y)` counted with algebraic multiplicity. If −1 is not an eigenvalue of `hPD`, its sign is `(−1)^m`, where m is the number of real eigenvalues of `hPD` below −1. If −1 is an eigenvalue, the determinant is 0.

**Proof.** The product formula holds for every real matrix by Schur triangularization. Non-real eigenvalues come in conjugate pairs and contribute `|1 + hλ|² > 0`. A real eigenvalue contributes a negative factor exactly when `hλ < −1`. ∎

So a negative determinant, which by P3 excludes an ODE flow, needs an odd number of real eigenvalues of `hPD` below −1.

**Statement (midpoint, linearized).** Let the Jacobian factor be frozen during the step, `D(u) = D(y)`, that is, midpoint applied to `y′ = (PD)y`. Then the step has Jacobian `I + A + A²/2` with `A = hPD`, and its determinant is `≥ 0` for every step size. It is 0 only if A has the eigenvalues `−1 ± i`.

**Proof.** By Schur triangularization the determinant is `∏ (1 + x_i + x_i²/2)`. For real x, `x²/2 + x + 1 = ((x + 1)² + 1)/2 ≥ 1/2`. Conjugate pairs contribute a squared modulus, which is zero only at the roots `−1 ± i`. ∎

The same argument covers every even-degree Taylor polynomial of exp, such as the RK4 polynomial, because none has a real root. Each one has its own complex roots at which the determinant is zero. These are statements about the linearized Jacobian. The real midpoint and RK4 steps refresh the response (`D(u) ≠ D(y)`), and a real midpoint step can have a negative determinant (the example in the composition paragraph of P3).

**K8 is not covered.** Its map is `T₈(PΔ(x)) x` with `Δ(x) = diag((1 + c x²)^{−1/2})`, a different diagonal, and its Jacobian includes the derivative of Δ. It can fold: in one dimension with `p = +3`, `F′ = −0.928` at `x = 1.163`, and in four dimensions with `‖P‖ = 4` a negative determinant occurs. K8's folds on CelebA have not been measured.

**Consequence.** One Euler step can reverse orientation, and no ODE flow on the same space can. An ODE flow can flip directions in pairs (the flow of a rotation by π is `−I₂`), so a single flipped direction, not flipping itself, is what excludes it. In the saved S1 states the sign matches the parity without exception (36,864 states, 5,512 negative). That confirms the code, not the theorem.

## P9. First-order effect of an absorbed factor under a sign-like optimizer

*Status: derived on 3 December after the epoch-100 screens of Addendum 7 were seen. Corrected after an [adversarial check](../../../handoffs/20261202-odeprop-proofcheck/report.md) the same day: the first title and consequence were too strong.*

**Setting.** L depends on `V = A W` with `A = I + P`. P is dense, unconstrained and not shared, both factors have the same learning rate η, there is no weight decay, `∇L` is locally Lipschitz and `G = ∂L/∂V ≠ 0`. `‖·‖₁` is the sum of absolute entries. An idealized sign optimizer moves every parameter by `−η` times the sign of its gradient.

**Statement.** To first order in η, one step with the factor changes L by `−η (‖AᵀG‖₁ + ‖G Wᵀ‖₁)`, and one step on V directly by `−η ‖G‖₁`. Their ratio is `κ = (‖AᵀG‖₁ + ‖G Wᵀ‖₁) / ‖G‖₁`. At `P = 0`, `κ = 1 + ‖G Wᵀ‖₁ / ‖G‖₁`, which exceeds 1 exactly when `G Wᵀ ≠ 0`. The output side `V = W A` is the same with transposes.

**Proof.** `∂L/∂W = AᵀG` and `∂L/∂P = G Wᵀ`, so `ΔW = −η sign(AᵀG)`, `ΔP = −η sign(G Wᵀ)` and `ΔV = A ΔW + ΔP W + ΔP ΔW`. Then `⟨G, A ΔW⟩ = −η ‖AᵀG‖₁` and `⟨G, ΔP W⟩ = −η ‖G Wᵀ‖₁`. The omitted terms are `⟨G, ΔP ΔW⟩` and the second-order term of L, both of order η². ∎

**What it does not say.**
- For `P ≠ 0`, κ can be below 1. Examples: `A = 0.1`, `W = 0.1` gives 0.2, and a 45 degree rotation A (which is orthogonal) gives 0.907.
- The extra factor is **not** a scalar learning rate. At `P = 0` the step is `−η (sign(G) + sign(G Wᵀ) W)`. For the project's shapes its cosine with the direct step is 0.825, because it adds a component in the row space of W.
- **Most of κ is geometry.** With untrained weights of the project's shapes (1200 × 768) and a white-noise G, κ is 2.381 at `P = 0` and about 2.53 at R1's initialization. A measured κ near 2.5 carries no information about the gradient by itself.
- AdamW equals the sign step only on its first update. Later, κ of a noisy minibatch can differ from the amplification of the true loss in both directions (4.339 against 2.236 when the signal is aligned with the large singular directions of W, 1.067 against 2.202 when it is anti-aligned).

**Consequence.** An absorbed factor gives the optimizer a larger first-order step in many cases, including the plain random one, and it changes the direction. E7 ([results](README.md)) measured κ equal to its value for random gradients, and a function-space step about three times as large as that of the collapsed MLP.

## What is known

None of P1 to P7 is claimed as new theory. The [audit](literature.md) found that each is a published result or an elementary consequence of textbook mathematics: the collapse identity of P1 and P7 (Arora et al., ExpandNets, Zhang et al. 2024), the `h‖P‖ < 1` condition (Behrmann et al.), negative Jacobian determinants in residual networks (Rousseau and Fablet), the trace formula and the zero diagonal of P4 (FFJORD, Chen and Duvenaud), and solver dependence of trained models (Ott et al.). Not found in its searches, with medium confidence: an ODE flow inside an FFN hidden layer, SwiGLU read as an ODE step, the per-step determinant rule, and removing `diag(P)` from a trained block. The textbook sources of P3 (Hadamard, degree, isotopy) and P5 are not verified.

What the study adds is the setting and the tests, not the theorems.

## Scope of the statements

P1, P3, P4 and P7 are exact under the stated hypotheses. P2 is a bound on one block's deviation. P5 is asymptotic, except for the bound. None of them predicts FID. The experiments in [protocol.md](protocol.md) test each consequence separately.
