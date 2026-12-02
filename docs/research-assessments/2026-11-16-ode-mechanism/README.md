# ODE mechanism study, 16 to 18 November 2026

Synthetic Ring8 and Product16, frozen checkpoints. This index was moved here from `docs/README.md` on 2 December 2026. The rows keep their original wording, so "pending", "active" and "running" describe 17 November, not today:

- The ordinary-control comparison finished: [results](ordinary-population-results/analysis-report.md).
- The analytic-target Heun2048 cohort stopped incomplete. The user cancelled its GPU workers ([receipt](user-canceled-four-workers-20261117.json)). Its CPU control has no process running.

| Question | Evidence |
|---|---|
| Do the current ODE results beat ordinary FFNs on these exact banks? | [Registered ordinary controls](ordinary-population-protocol.md), [native execution](ordinary-population-execution.md), [fresh five-command pass](ordinary-population-fresh.json), [two-worker CPUlaunch](ordinary-population-launch.json), [bound parameter/MAC counts](ordinary-population-cost-bindings.json). Full128/2048comparison pending. |
| Can the fixed analytic predictor run faster without changing its equations? | [Measured original compilation and exact algebraic controls](analytic-runtime-results/analysis-report.md), [factorization derivation](analytic-drift-factorization.md), [exact GPU witness](analytic-factored-execution.md) |
| Can the analytic correction predict the final distributional effect? | [Complete Heun128 diagnostic](analytic-target-128-diagnostic.json), [cached four-lambda check](analytic-target-cached-continuation.json), [registered primary prediction](analytic-target-protocol.md). Heun2048 primary and full-source numerical control remain pending. |
| Why can particle predictions fail while the scalar forecast helps? | [Complete128 cached endpoint geometry](analytic-target-endpoint-geometry.json), [exact decomposition](analytic-target-cached-continuation.md#actual-endpoint-geometry-and-source-contributions). All banks, both pools, source tails and independent gradient/identity checks; no new model calls. |
| Does observer precision hold on every retained trajectory source? | [All-source protocol](analytic-target-full-probe-control.md), [CPUexecution](trajectory-reference-execution.md), [fresh readiness](trajectory-reference-readiness/fresh-summary.json), [four-worker launch](trajectory-reference-readiness/launch.json) |
| Does the target derivative explain a measured solver effect? | [Complete fresh-bank findings and six figures](target-transport-results/analysis-report.md), [full audit](target-transport-results/audit.json). Scalar/particle responses differ; original primary false and all derivative diagnostics retained. |
| Are extreme tangents genuine and sampler-stable? | [Next bounded protocol](extreme-transport-protocol.md), [prebound8cases/24roles](extreme-transport-cases.json), [fresh readiness and active CPUqueue](extreme-transport-readiness.json). |
| Can145accelerate the full-model observer? | [CUDAprotocol](hidden-defect-cuda-preparation.md), [complete receipts and fixed throughput](hidden-defect-cuda-readiness.json). Recovery directexit0; original lost child status preserved. |
| Does hidden numerical bias help the field and the generated distribution? | [Full field intervention](field-exposure-results/analysis-report.md), [crossed sampling and ordinary controls](cross-solver-results/analysis-report.md), [target-aware derivation](target-aware-bias-transport.md), [registered transport execution](target-transport-protocol.md) |
| Can the prescribed ODE defect be propagated through the complete model? | [Complete learned-field prediction](learned-defect-field-results/analysis-report.md), [conditional observer derivation](hidden-defect-transport.md), [deterministic controls](hidden-defect-controls.json). The learned-field test is complete; final target prediction remains active. |
| Is the RK4 hidden bias also accounted for? | [Fifth-degree derivation and explicit formula](rk4-defect-derivation.md), [independent deterministic controls](rk4-defect-controls.json), [complete both-solver learned-field results](learned-defect-field-results/analysis-report.md). |
| Why can field MSE and generation disagree? | [Analytic Gaussian counterexample and exact remainder decomposition](target-aware-bias-transport.md#5-keep-endpoint-transport-and-target-functional-curvature-separate), [native deterministic check](gaussian-metric-control.json). |
| Does a loss-tangent failure come from endpoint prediction or the metric? | [Source-bound cached decomposition and independent native-metric verification](metric-remainder-execution.md). [Full outputs](target-transport-results/functional-remainder/analysis-report.md) complete; the original primary decision is unchanged. |
| Why did two target-derivative gates fail? | [Cached sorting-boundary diagnosis](target-derivative-diagnosis.md), [all debugging values](metric-rank-debugging.json). [Full72case/bank diagnosis](target-transport-results/numerical/metric-rank.json) complete; original qualification stays unchanged. |
| Which part could be a new ODE-FFN contribution? | [Six-paper primary-source scope audit](literature-scope-audit.md), [coverage](literature-scope-coverage.json). Coarse solver bias is established; the unfitted target-effect prediction remains under test. |
| Does a more accurate hidden solver help generation? | [Completed equal-work RK4 comparison and figures](rk4-results/analysis-report.md), [audit](rk4-audit.json), [next full-field test](rk4-followup-protocol.md) |
| What does the ODE structure contribute? | [Falsifiable mechanism plan](research-question-card.md), [mathematics](mathematical-basis.md), [primary literature checks](literature-notes.md) |
| Which hidden feature change reaches the output? | [Complete single-layer intervention](hidden-readout-results/analysis-report.md), [energy/direction geometry](hidden-energy-results/analysis-report.md) |
| Does endpoint linearization measure generation quality? | [Actual Product16 marginal-preserving counterexample](target-geometry/product-oracle-control-results/analysis-report.md), [exact quantile/variational derivation](target-geometry/product-quantile-derivation.md) |
| Are the continuous-path measurements precise enough? | [All twelve full refinements now qualify](target-geometry/refined-trajectory-results/analysis-report.md), [current architecture decision](target-geometry/decision-after-calibration.md), [native-only qualification](target-geometry/native-time-results/analysis-report.md), [actual-model temporal aliasing](target-geometry/time-alias-results/analysis-report.md) |
| Does the FM target imply an output geometry that explains the stage result? | [Exact posterior derivation](target-geometry/derivation.md), [twelve-checkpoint observation](target-geometry/results/analysis-report.md), [complete independent all-bank confirmation](target-geometry/confirmation-results/analysis-report.md), [four-paper review](target-geometry/literature.md), [next transported-error test](target-geometry/trajectory-protocol.md) |
| Analytic ODE correction to the complete learned field (complete) | [Full field results/two figures](learned-defect-field-results/analysis-report.md), [audit](learned-defect-field-results/audit.json), [next exact runtime preparation](analytic-transport-runtime-protocol.md) |
| Full-bank outer-resolution test (complete) | [Complete results and figures](population-resolution-results/analysis-report.md), [Registered primary and32contrasts](population-resolution-protocol.md), [actual launch](population-resolution-launch.json), [fresh CUDAreceipt](population-resolution-fresh-receipt.json) |
| Completed rare-source derivative/resolution check | [All24roles and two figures](extreme-transport-results/analysis-report.md), [source/protection audit](extreme-transport-results/audit.json) |
| Does the stage-sharing comparison change optimizer coordinates? | [Completed mean-preserving control](coordinate-control/analysis-report.md), [paired-bank statistics](coordinate-control/stats-appendix.md) |
| Are the new control's sampling and density comparisons numerically qualified? | [Completed density analysis and three figures](coordinate-control/density-results/analysis-report.md), [all paired statistics](coordinate-control/density-results/stats-appendix.md), [registered protocol](coordinate-control/observation-protocol.md), [resource handoff](coordinate-control/observations/resource-handoff.md) |
| Completed matched stage-order test | [Full numerical results and figures](schedule-order/numerical-results/analysis-report.md), [paired statistics](schedule-order/numerical-results/stats-appendix.md), [registered same-P/B design](schedule-order-control.md) |
| What does stage ordering add beyond the average generator? | [Direct derivation](coordinate-control/mean-flow-derivation.md), [native diagnostic and figures](coordinate-control/schedule-decomposition/analysis-report.md), [completed numerical sweep](coordinate-control/numerical-resolution/analysis.md) |
| Does sharing reduce joint density error? | [Product16 result and geometry](density-transport/population-analysis.md), [paired statistics](density-transport/population-stats-appendix.md), [mean-update control](sharing-optimization-control.md) |
| Completed coefficient/state-flow/sharing controls | [Primary findings](primary-findings.md), [sharing analysis and figures](sharing-results/analysis-report.md), [completed numerical controls](numerical-findings.md), [completed symmetry intervention](sharing-symmetry/analysis-report.md), [density-error derivation](post-symmetry-decision.md), [numerical qualification](density-protocol.md) |

## Hidden-flow evidence

The newest hidden-flow evidence includes the [complete native-reference
qualification](hidden-surrogate-results/analysis-report.md).
The [completed fixed-first-layer distribution pilot](hidden-sampling-results/analysis-report.md)
retains the global qualification failure and separately checks generated states.
The [dimension audit and next control](direction-dimension-audit.md)
separates a63-versus1dimensional effect from a potentially special response.
That [complete control](hidden-null-results/analysis-report.md)
rejects tangential specificity. The [parameter-free bias prediction](solver-bias-results/analysis-report.md)
then predicts the trained hidden solver's numerical error, including its normal
concentration. The [uniform precision extension](hidden-sampling-extension-results/analysis-report.md)
qualifies all12 model/grid comparisons while preserving the original failures.
