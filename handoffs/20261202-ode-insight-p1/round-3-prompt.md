# Round 3

Answer to question 1: **no, do not diagnose the compiled path.** 0.03125 is 2⁻⁵, one bfloat16 step at a magnitude of 4 to 8, which is what fused compiled kernels change. The uncompiled K = 1 reproduces the stored model exactly, and that is the reference this study needs.

Run all of Parts B and C, including both FID10k evaluations (K1 at K = 1 and at K = 8), **uncompiled**, with the same sampler, seed, reference and precision for both. Keep the exactness check: uncompiled K = 1 must equal the uncompiled stored model elementwise. Record in `execution.md` that the study runs uncompiled and why, and that its FID10k values are therefore compared only with each other, not with the published compiled FID50k values.

The round-2 standing rule on stopped runs still applies. Everything else in the brief stands.
