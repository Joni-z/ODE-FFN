# Draft reply to the professor's feedback on Report 3

Draft by Claude, 1 December 2026, for Zhizhe Zhang to edit and send. Every number links to committed evidence: [sharing study](README.md), [odd-checkpoint follow-up](../sharing-late/README.md), [late checkpoints at matched compute](../late-checkpoints/README.md), [Report 4](../../../reports/report4/report4.pdf).

---

Dear Professor,

Thank you for the suggestion about shared ODE iteration and equivariance. We ran the three tests you proposed, with the hypotheses and decision rules registered before training. Five models were compared: the shared state flow, independent stages, independent stages with zero-sum offsets, Free ISRU and SwiGLU. They were trained on Ring8 and on three targets with deliberately broken symmetry (two with unequal mode masses, one with shifted mode angles), with a checkpoint every 1,000 updates.

1. **Equivariance error throughout training.** The shared model has the lowest mean rotation-asymmetry over 5k–20k and the lowest value at 20k (4.682 against 5.926 ×10⁻³ for independent stages). But it is lower than independent stages at only 11 of 16 checkpoints, so the reduction is not consistent. Only SwiGLU is consistently worse.

2. **C8 projection of all models.** At 20k the generation differences disappear as you predicted: after projection all five models lie within 0.005 SW2, and the shared model's 0.024 lead over independent stages becomes −0.003. Projection improves every model 3- to 5-fold, so symmetry-breaking error dominates all of them, not only the non-shared ones.

3. **Broken symmetry.** At the 20k endpoint the advantage over independent stages does not shrink when the mode masses are made unequal (−0.007 and +0.013 SW2 at the two breaking levels). Medians over the 16k, 18k and 20k checkpoints did show the shrinkage your hypothesis predicts. We therefore registered that pattern and tested it on the 15k, 17k and 19k checkpoints, which had not been sampled. It did not replicate: on those checkpoints the shared model has no Ring8 advantage over the other ODE models (−0.009 against independent stages), and its advantage over SwiGLU persists on every target.

A related check changed how we read the Ring8 result itself. Scored at every late checkpoint, the shared state flow's Ring8 lead at matched training compute reverses against SwiGLU. The single-endpoint comparisons in Report 3 were dominated by checkpoint-to-checkpoint noise.

Our conclusion is that, at this budget and with one seed, sharing is associated with a slightly lower symmetry error, but the evidence does not support an equivariance bias as the explanation of a generation advantage. There is no robust Ring8 advantage to explain.

On CelebA128 we also traced the gap between the ODE block and SwiGLU. It comes from the narrower hidden width that the ODE operator forces at matched parameters, plus SwiGLU's gate. Removing the ODE's nonlinear response changed nothing measurable at widths 1200, 2048 and 3071. Details are in Report 4.

I would be glad to hear whether you see a different way to test the idea.

Best regards,
Zhizhe
