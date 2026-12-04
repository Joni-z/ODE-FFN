STATUS: DONE

## Changes

- Created `handoffs/20261205-report4-walkthrough/walkthrough.html` — self-contained Chinese walkthrough of Report4 (`91,757` bytes / `89.61 KB`, under the 300 KB limit), with three inline SVG charts, Orca theme variables with light/dark fallbacks (no `:root` redefinitions), zero `100vh`/viewport-height sizing, and zero external network requests.
- Created `handoffs/20261205-report4-walkthrough/report.md` — this report.
- No other files were created, edited, deleted, committed, or pushed.

## Checks

1. HTML size, theme-variable compliance, network/viewport audit, and SVG XML validation:
   - Command: `python3 - <<'PY' ... PY` (checking byte size, `\d+vh`, external URLs/tags, Orca `--*` variable redefinitions, `xml.etree.ElementTree.fromstring` on all `<svg>` elements, and extracting all visible numeric tokens)
   - Exit code: `0`
   - Key output:
     - `FILE_SIZE: 91757 bytes (89.61 KB)`
     - `VH_HITS: []`
     - `NET_HITS: []`
     - `ORCA_VAR_REDEFS: []`
     - `SVG_COUNT: 3` (`SVG 1`, `SVG 2`, `SVG 3`: all `valid XML`)
2. Worktree cleanliness check (`git status --short` — verified after writing this file).

## Questions

None.

## Notes

### Complete Number-to-Source Audit for `walkthrough.html`

Every empirical number, metric, hyperparameter, count, and date printed in `walkthrough.html` is listed below with its source key in `reports/report4/data/claims.json` or its exact location in `reports/report4/report4.tex` / `reports/report4/data/*.tex`.

#### 1. Recipe, protocol, and registered rules
| Printed value | Source (`claims.json` key or TeX location) |
|---|---|
| `16` (JiT-B/16) | `claims.json`: `jit-patch` (`report4.tex` L37) |
| `128` (CelebA 128×128) | `claims.json`: `image-size` (`report4.tex` L37) |
| `256` (batch size) | `claims.json`: `batch` (`report4.tex` L37) |
| `0` (weight decay) | `claims.json`: `weight-decay` (`report4.tex` L37) |
| `0` (model seed) | `claims.json`: `model-seed` (`report4.tex` L37) |
| `20` (FID eval interval) | `claims.json`: `fid-interval` (`report4.tex` L37) |
| `0.9999` (EMA decay) | `claims.json`: `ema-decay` (`report4.tex` L37) |
| `50` (Heun steps) | `claims.json`: `heun-steps` (`report4.tex` L37) |
| `50k` (FID50k image count) | `claims.json`: `fid-count` (`report4.tex` L37) |
| `5×10⁻⁵` (base FFN LR) | `claims.json`: `base-rate` (`report4.tex` L39) |
| `1.000`, `+1.000` (registered margin / E4 ceiling) | `claims.json`: `margin` (`report4.tex` L37, L41, L103, L121; `k1-4x.tex` L1) |
| `80`, `100`, `120`, `140`, `160` (epochs) | `claims.json`: `ep80`, `screen`, `ep120`, `ep140`, `final` (`report4.tex` L37–L41, L72, L103) |
| `1`, `2`, `4` (CelebA FFN LR factors) | `claims.json`: `rate-one`, `rate-two`, `scale` (`report4.tex` L59, L112) |
| `7` (learning-rate study arms) | `claims.json`: `arms` (`k1-4x.tex` L1) |
| `1` (seed count / proof reviewers / fold pairs / noise streams) | `claims.json`: `seed-count`, `proof-reviewers`, `fold-pairs`, `noise-streams` (`report4.tex` L74, L112; `k1-4x.tex` L1) |

#### 2. CelebA128 FID50k scores, screen gaps, and parameter counts
| Printed value | Source (`claims.json` key or TeX location) |
|---|---|
| `24.304` (`native` ep 160) | `claims.json`: `native-160` (`report4.tex` L39, L94; `celeba-tables.tex` L6) |
| `24.953` (`G2` ep 160) | `claims.json`: `G2-160` (`report4.tex` L95; `celeba-tables.tex` L7) |
| `25.323` (`W3` ep 160) | `claims.json`: `W3-160` (`report4.tex` L96; `celeba-tables.tex` L8) |
| `25.502` (`T` ep 160) | `claims.json`: `T-160` (`report4.tex` L97; `celeba-tables.tex` L9) |
| `25.721` (`N1i-4x` ep 160) | `claims.json`: `N1i-4x-160` (`report4.tex` L59, L98; `celeba-tables.tex` L10) |
| `26.253` (`W2` ep 160) | `claims.json`: `W2-160` (`report4.tex` L99; `celeba-tables.tex` L11) |
| `27.038` (`R1` ep 160) | `claims.json`: `R1-160` (`report4.tex` L59, L100; `celeba-tables.tex` L12) |
| `27.681` (`M4` ep 160) | `claims.json`: `M4-160` (`report4.tex` L94; `celeba-tables.tex` L13) |
| `27.789` (`K1` ep 160) | `claims.json`: `K1-160` (`report4.tex` L95; `celeba-tables.tex` L14) |
| `28.001` (`R4` ep 160) | `claims.json`: `R4-160` (`report4.tex` L96; `celeba-tables.tex` L15) |
| `28.083` (`K8` ep 160) | `claims.json`: `K8-160` (`report4.tex` L97; `celeba-tables.tex` L16) |
| `28.800` (`W1` ep 160) | `claims.json`: `W1-160` (`report4.tex` L98; `celeba-tables.tex` L17) |
| `30.852` (`N1` ep 160) | `claims.json`: `N1-160` (`report4.tex` L59, L99; `celeba-tables.tex` L18) |
| `35.918` (`native` ep 100) | `claims.json`: `native-100` (`report4.tex` L39; `celeba-tables.tex` L6) |
| `34.688` (`K1-4x` ep 100) | `claims.json`: `K1-4x-100` (`report4.tex` L39; `celeba-tables.tex` L19) |
| `35.624` (`N1i-4x` ep 100) | `celeba-tables.tex` L10 (Table 2) |
| `35.694` (`R1-4x` ep 100) | `celeba-tables.tex` L24 (Table 2) |
| `36.476` (`S4` ep 100) | `celeba-tables.tex` L23 (Table 2) |
| `36.841` (`N1i-2x` ep 100) | `celeba-tables.tex` L21 (Table 2) |
| `37.119` (`R1` ep 100) | `celeba-tables.tex` L12 (Table 2) |
| `37.925` (`K1` ep 100) | `celeba-tables.tex` L14 (Table 2) |
| `41.852` (`N1` ep 100) | `claims.json`: `N1-100` (`report4.tex` L59; `celeba-tables.tex` L18) |
| `45.266` (`N1i` ep 100) | `claims.json`: `N1i-100` (`report4.tex` L59; `celeba-tables.tex` L20) |
| `35.365` (`N2` ep 100), `36.761` (`T2` ep 100), `36.701` (`Gexp` ep 100) | `celeba-tables.tex` L22, L25, L26 (Table 2) |
| `+3.814`, `3.814` (`N1 − R1` at ep 160) | `celeba-tables.tex` L34 (Table 3) |
| `1.317` (`R1 − N1i-4x` at ep 160) | `claims.json`: `gain` (`report4.tex` L59; `celeba-tables.tex` L37 as `−1.317`) |
| `+0.070` (`R1-4x − N1i-4x` at ep 100) | `claims.json`: `linear-gap` (`report4.tex` L59; `celeba-tables.tex` L39) |
| `+0.559` (`S4 − native` at ep 100) | `claims.json`: `gate-gap` (`report4.tex` L59; `celeba-tables.tex` L38) |
| `0.936`, `−0.936` (`K1-4x` vs `N1i-4x` at ep 100) | `claims.json`: `screen-gain` (`k1-4x.tex` L1; `celeba-tables.tex` L41) |
| `1.006` (`R1-4x − K1-4x` post-hoc at ep 100) | `claims.json`: `posthoc-gain` (`k1-4x.tex` L1) |
| `1.199`, `+1.199` (`T − native` at ep 160) | `claims.json`: `twin-gap` (`report4.tex` L103) |
| `0.046` (`G2` screen miss) | `claims.json`: `g2-miss` (`report4.tex` L41) |
| `0.031` (`N1i-2x` ep-80 miss) | `claims.json`: `n1i2-miss` (`report4.tex` L41) |
| `0.064` (`K1-4x` screen miss) | `claims.json`: `k14-miss` (`report4.tex` L41) |
| `130.4`M, `106.9`M, `95.8`M (model param counts) | `claims.json`: `params-common`, `params-narrow`, `params-mlp` (`report4.tex` L89; `k1-4x.tex` L1) |
| `4,723,200`, `1,843,200` (R1 FFN params/block before & after collapse) | `claims.json`: `original-params`, `collapsed-params` (`report4.tex` L57) |

#### 3. E1–E7, E3b, and noise diagnostics
| Printed value | Source (`claims.json` key or TeX location) |
|---|---|
| `2.605×10⁻⁶` (E1 max relative velocity change) | `claims.json`: `max-velocity` (`report4.tex` L57) |
| `−0.044` (E1 FID10k change), `10k` (FID10k sample size) | `claims.json`: `collapse-delta`, `fid-mini` (`report4.tex` L57) |
| `2.648` (median κ), `2.622` (Gaussian κ), `1.027` (paired ratio) | `claims.json`: `kappa-measured`, `kappa-gaussian`, `kappa` (`report4.tex` L61) |
| `8` (E7c probe updates), `2.662`, `3.155` (output change ratio range), `3.018` (median equiv. LR mult) | `claims.json`: `probe-step`, `amp-low`, `amp-high`, `equivalent` (`report4.tex` L63) |
| `50` (E7c restart updates), `10⁻⁴` (loss change order) | `claims.json`: `restart`, `reset-order` (`report4.tex` L63) |
| `1.5`, `2.5` (E7b dense-operator output change vs native) | `claims.json`: `dense-low`, `dense-high` (`report4.tex` L105) |
| `3`, `9`, `12`, `12` (K1 folded maps at ep 100/120/140/160), `24` (total maps) | `claims.json`: `fold100`, `fold120`, `fold140`, `fold160`, `flows` (`report4.tex` L72) |
| `22` (K1-4x folded maps at ep 100), `2,094`, `6,144` (folded / total inputs) | `claims.json`: `fast-flows`, `fast-tokens`, `tokens` (`report4.tex` L72) |
| `192` (W2 rank), `1` (W2 folded maps at ep 160), `0` (M4 / W1 folded maps) | `claims.json`: `w2-rank`, `w2-folds` (`report4.tex` L72) |
| `0.3` (order band), `1` (Euler), `2` (midpoint), `4` (RK4), `3` (M4 out-of-band mid), `10` (M4 out-of-band RK4) | `claims.json`: `order-tolerance`, `euler-order`, `mid-order`, `rk-order`, `out-mid`, `out-rk` (`report4.tex` L85) |
| `−1.208` (E4 K1 FID10k), `−0.366` (E4 M4 FID10k) | `claims.json`: `volume-K1`, `volume-M4` (`report4.tex` L121) |
| `+54.693`, `54.693` (E2 K1 linear fit), `+81.346`, `81.346` (E2 M4 linear fit) | `claims.json`: `K1-fit`, `M4-fit` (`report4.tex` L123) |
| `0.05` (mixed GPU spread) | `claims.json`: `gpu-spread` (`report4.tex` L112) |
| `0.080` (native FID10k std), `0.195` (M4 FID10k std), `5` (blocks) | `claims.json`: `noise-native`, `noise-M4`, `noise-blocks` (`report4.tex` L112) |

#### 4. Synthetic tasks (Section 2, S1, S2/S2b, Tables 4–9)
| Printed value | Source (`claims.json` key or TeX location) |
|---|---|
| `2` (Ring8 dim), `8` (Ring8 modes), `64` (MLP width) | `claims.json`: `ring-dim`, `ring-modes`, `syn-width` (`report4.tex` L46) |
| `13`, `16`, `11` (Q1 threshold, checkpoints, Shared lead count) | `claims.json`: `sharing-threshold`, `checkpoints`, `lower` (`report4.tex` L46; `sharing-table.tex` L2, L9) |
| `+0.024`, `−0.003` (Table 6 Independent `D_o`, `D_p`) | `sharing-table.tex` L9 |
| `15k`, `17k`, `19k` (odd checkpoints), `+0.017` (SwiGLU Ring8), `−0.009` (Independent Ring8) | `sharing-table.tex` L22, L29, L32 (Table 7) |
| `0.071` (`20,000`), `0.091` (`83,609`), `0.085` (`69,061`), `0.043`, `0.047`, `0.052` (Table 8 equal-compute SW2 & updates) | `compute-table.tex` L8, L10, L11 (Table 8) |
| `0.237`, `0.101`, `0.090`, `0.150`, `0.071` (Table 9 midpoint Ring8 trajectory), `60,000`, `0.070` (Table 9 SwiGLU64) | `compute-table.tex` L25–L29 (Table 9) |
| `1`, `2`, `4`, `8`, `16`, `32` (S1 solver depths & refined depth), `25%`, `10%`, `8` (S1 rules & predictions) | `claims.json`: `euler`, `mid-two`, `midpoint`, `mid-eight`, `refined`, `ladder-worse`, `ladder-within`, `predictions` (`report4.tex` L81–L83; `synthetic-tables.tex` L4) |
| `16k`, `18k`, `20k` (S1/S2b checkpoints) | `claims.json`: `ladder-first`, `ladder-middle`, `ladder-last` (`synthetic-tables.tex` L2) |
| `0.109`, `0.319` (Ring8 Euler 1 native & 32-step), `0.144` (Mid 1 @32), `0.127` (Mid 2 @32), `0.091` (Mid 4 @32), `0.089` (Mid 8 @32) | `claims.json`: `ring-euler-native`, `ring-euler-fine`; `synthetic-tables.tex` L6–L10 (Table 4; polyline points also use Table 4 L6–L10) |
| `0.0625`–`8` (S2b LR multiplier grid & Ring8 SwiGLU lower edge) | `synthetic-tables.tex` L22, L30 (Table 5) |
| `1.272` (`S-R1/S-N1` Ring8), `0.991` (`S-R1/S-N1` Product16) | `claims.json`: `shell-ring`, `shell-product` (`report4.tex` L65) |
| `0.9`, `1.1` (S2b ratio thresholds) | `claims.json`: `grid-low`, `grid-high` (`report4.tex` L109) |
| `0.848`, `1.008` (Ring8 confirm / select ratios), `1.182`, `1.188` (Product16 confirm / select ratios) | `claims.json`: `ring-confirm`, `ring-select`, `product-confirm`, `product-select` (`report4.tex` L109) |

#### 5. Reference years, formula constants, identifiers, dates, and chart axis ticks
- Reference years: `2018` (`rousseau-year`), `2019` (`behrmann-year`), `2020` (`shazeer-year`) (`claims.json`: `checked_reference_years`; `references.tex` L12, L14–L15).
- Formula / theorem constants: `0`, `1`, `−1`, `2` (`‖·‖_1`, `‖·‖_2`, `h‖P‖_2 < 1`, `κ < 1`, `[0, 1]`, `q(u) = u/√(1 + c u^2)`) (`claims.json`: `entry-norm`, `spectral-norm`, `invertibility-bound`, `kappa-unit`; `report4.tex` L61, L68).
- Document/plan dates & identifiers: `4 December 2026` (`report4.tex` L30), `12 月 5 日` / `Addendum 10` / `H10` (`refine-logs/EXPERIMENT_PLAN.md` L442–L448), section/page/table/figure numbers (`1`–`10`, `p.2`–`p.7`), QA numbering (`1`–`9`), model/experiment identifiers (`P1`–`P9`, `E1`–`E7`, `E3b`, `S1`, `S2/S2b`, `W25`, `W50`, `G30`, `C8`, `SW2`, `RK4`, `R1`, `R4`, `N1`, `N1i`, `N1i-2x`, `N1i-4x`, `N2`, `S4`, `R1-4x`, `K1`, `K1-4x`, `K8`, `M4`, `W1`, `W2`, `W3`, `T`, `T2`, `G2`, `Gexp`, `Ring8`, `Product16`, `S-N1`, `S-R1`, `SwiGLU64`).
- SVG axis tick marks (visual grid only, not empirical results): `20, 22, 24, 26, 28, 30, 32, 35, 40, 45` (FID axes); `0, 6, 12, 18, 24` (folded-map axis); `0.10, 0.20, 0.30` (SW2 axis).

---

### Things in Report4 That Looked Wrong or Worth Flagging

No mathematical or numerical discrepancies were found between `report4.tex`, `reports/report4/data/*.tex`, and `claims.json`. Five minor editorial/clarity issues were noticed (left untouched per brief):

1. **Table 1 caption does not distinguish training vs. inference parameters for `R1` (`report4.tex` L89):** The caption says "Models have about 130.4M parameters except R4 (106.9M) and N1 and N1i-4x (95.8M)." This places `R1` in the ~130.4M group (its uncollapsed *training* parameter count), whereas Section 3 (E1) collapses `R1` to 95.8M *inference* parameters and `k1-4x.tex` explicitly specifies "inference parameter counts". A reader may be confused about whether `R1` has 130.4M or 95.8M parameters at inference.
2. **Three supporting-table models (`N2`, `T2`, `Gexp`) are never mentioned in the main text (`celeba-tables.tex` L22, L25, L26, L40; Figure 2):** They appear in Table 2 (and `N2` in Table 3; `T2`/`Gexp` in Figure 2) with epoch-100 scores only, without a sentence in Sections 1–6 explaining why they stopped.
3. **Uneven inline labeling of `P1`–`P9` and `E1`–`E7`/`E3b`/`S1` (`report4.tex` L43 vs. Sections 2–6):** Section 1 introduces the full index (`P1–P9`, `E1–E7`, `E3b`, `S1`, `S2/S2b`), but `E3`, `E3b`, and `E6` are discussed in Sections 4 and 6 without their inline labels (`S1` is labeled only in Table 4's caption; `P2`, `P5`, `P6`, `P7` are not labeled inline).
4. **Minor terminology drift:** Section 2 (L46) refers to Table 7's `15k/17k/19k` evaluation as "unscored checkpoints", while Table 7's caption (`sharing-table.tex` L22) calls it "odd-checkpoint follow-up". Table 9 (`compute-table.tex` L21) uses `SwiGLU64`, while Table 8 uses `SwiGLU`.
5. **Figure 1 (`report4.pdf` p. 2) x-axis start asymmetry:** `K1` starts at epoch `0`, whereas `K1-4x` starts at epoch `20` (matching E3b's saved checkpoints, though not mentioned in the caption).
