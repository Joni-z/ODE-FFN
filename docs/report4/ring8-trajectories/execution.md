# Ring8 trajectory measurement

[CSV means](results.csv) · [checkpoint paths, SHA-256 digests and timing](results.json) · [registered protocol](protocol.md)

## Inputs and metrics

The run uses the first 2,048 rows of `source_0` in the archived Ring8 generation bank. Each row is converted from float32 to float64. Two consecutive batches of 1,024 follow the native CPU Heun128 sampler. The sharing study's inventory verifier checks every seed-0 checkpoint against the published path, digest, configuration and dataset identity before loading. Its model builder restores the saved weights and runtime buffers before conversion to float64. [Checkpoint records](../sharing-equivariance/results.json)

One observer records the accepted state and first-stage velocity at each time from 0 through 127/128. The endpoint at time 1 completes the 128 path segments. For each source, straightness divides the endpoint displacement by the summed segment lengths, turning averages the 127 angles between consecutive first-stage velocities in radians, and the Jacobian metric takes the square root of the mean of 128 squared Frobenius norms. Each CSV entry averages the resulting 2,048 per-source values.

The observer returns the native field on both Heun calls. Two reverse-mode passes, one per output coordinate, give the full spatial Jacobian at the accepted state. For the exact row the sampler calls the pinned NumPy `GaussianMixture.velocity` directly. AD uses the existing Torch mixture oracle at those same states. A second native solve supplies the reference endpoint for each source.

## Reproduction

Run from the repository root on the Mac mini. The producer creates new raw and table files exclusively. The verifier reads the existing evidence.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=/Users/mr.z/Projects/ODEFFN/local-archive/workspace/.venv-test/bin/python
study=studies/ring8_trajectories_20261202
"$py" "$study/measure.py" probe
"$py" "$study/measure.py" measure
"$py" "$study/verify.py"
```

Raw evidence is in `/Users/mr.z/Projects/ODEFFN/local-archive/workspace/ring8-trajectories-20261202/`. Each of the 31 NPZ files contains the accepted positions (including both endpoints), first-stage velocities, full Jacobians, reference endpoints and three per-source metrics, all in float64 and in source order. The verifier also calculates each angle independently with the 2D determinant and dot product.

## Verification and wall time

| Check | Observed |
|---|---|
| Registered checkpoint paths, SHA-256 digests and identities | 30/30 passed |
| Elementwise native endpoint equality | All 63,488 endpoints matched, including the 2,048 exact-field endpoints |
| AD Jacobian versus central differences, maximum absolute entry error | Shared at 15k, 2.794e-9. Exact field, 1.520e-9 |
| AD velocity versus the field used by the native sampler, maximum absolute error | 3.553e-15 over all predictor states |
| CSV and JSON means versus means of the saved sample metrics | Exact equality for all 93 |
| Independent NumPy reconstruction from positions, velocities and Jacobians | Largest table differences were 1.110e-16 for straightness, 3.459e-10 rad for turning and zero for Jacobian RMS |

Central differences use a coordinate step of 1e-5 and absolute and relative tolerances of 2e-6. They cover all four Jacobian entries for the first 16 sources at predictor indices 0, 32, 64, 96 and 127 for each tested field. The verifier repeats this check at the archived positions.

On 2 December 2026 the 1,024-source probe took 41.640 s for all six fields. The conservative serial projection, including the probe and a 25% margin on the projected full evaluation, was 657.529 s. The full measurement took 243.118 s on three single-thread workers. Verification took 1.90 s. Elapsed wall time from probe start to verifier completion was 384.876 s (12:26:53–12:33:18 UTC), within the 7,200 s limit.
