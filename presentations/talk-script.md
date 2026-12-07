# Talk Script · FFN for Diffusion Model

Total: 910 words (~7:00 at 130 words per minute)

## Slide 1 · FFN for Diffusion Model (0:00–0:15)

Hello everyone, I am Zhizhe Zhang. We asked what a hidden ODE adds to a transformer's feedforward network. We will reduce the block to a plain MLP and share one side finding. Let us start with our motivation.

## Slide 2 · Motivation (0:15–1:00)

A residual block is already one Euler step of an ODE. So we asked whether the feedforward network's hidden map can also be an ODE flow. We start from an ordinary FFN and replace the hidden maps before and after the activation with ODE flows. We use a linear ODE, y prime equals P y, with a learned matrix P. Its exact solution is the matrix exponential, which we truncate with a Taylor series. Order one gives a single Euler step, and higher orders add more terms. So which ODE ingredient actually improves generation? Let us test four choices, starting with Taylor order.

## Slide 3 · Taylor order (1:00–1:35)

All of our image tests use the authors' JiT-B/16 recipe on CelebA 128, with the same budget and evaluation. We track FID-50K at epoch 160, where lower is better. First, we freeze the response at the input and test Taylor orders 1, 2, 4, and 8. Higher Taylor orders do not improve FID. So we keep the cheapest choice: one Euler step. Next, we check whether the nonlinear response matters.

## Slide 4 · Nonlinearity (1:35–2:10)

Second, we ask whether the nonlinear response q matters. On CelebA, ISRU gives no FID gain. The block without q ties with ISRU and with SwiGLU. We also tested eight responses on two synthetic tasks using SW2. We tried bounded functions, unbounded activations, and no response at all. One bounded response won on the first task, while no response won on the second. No single choice won on both, so we drop q. Now let us look at the structure of the matrix P.

## Slide 5 · Operator structure (2:10–2:45)

Third, we compare operator structure at matched parameter budgets. We test a dense matrix P against a diagonal matrix P, alongside SwiGLU. Dense P uses four times the base FFN learning rate, while diagonal P and SwiGLU use the base rate. At the base rate, the diagonal model scores better. Our choice is dense P, which merges directly into the projections after training. That leads to our fourth design choice: parameter sharing.

## Slide 6 · Parameter sharing (2:45–3:20)

Fourth, we test parameter sharing between the two hidden maps. At matched parameter budgets, using two separate matrices gives a hidden width of 1200, while sharing one matrix gives width 1536. On CelebA, two separate matrices achieve lower FID. Putting all four choices together gives one Euler step, no response q, a dense matrix, and two separate matrices. What remains is simply linear factors around SiLU. Let us see why this simple block trains so well.

## Slide 7 · Effective step (3:20–4:10)

Here is the puzzle. Without q, one Euler step simply places a linear factor before and after SiLU. If we multiply those factors into the input and output weights, we get a plain MLP. After merging, it is the exact same function class. Yet the factored block trains better than that plain MLP trained directly. Why? Short restart tests show an effective step three times larger during training. A separate calculation finds a similar amplification for both measured and random gradients. In our follow-up, we are testing whether this larger effective step explains the FID gain. Now let us compare this merged MLP with SwiGLU.

## Slide 8 · Factored MLP (4:10–5:00)

This leads to our final scheme. We train the block with its linear factors, then multiply them into the input and output matrices and deploy a plain MLP. The comparison with SwiGLU is fair, using a matched training budget and the same evaluation. Our FFN uses four times the base learning rate, while SwiGLU uses the base rate. At deployment, our plain MLP matches SwiGLU in FID-50K, at 24.234 versus 24.304. At the same time, it uses 26.5% fewer inference parameters and 60.9% fewer FFN operations per token. With our main result in place, let us turn to a side finding on synthetic data.

## Slide 9 · Stage sharing (5:00–5:40)

Beyond the main line, we found a different sharing result on two synthetic tasks. Here, a four-step ODE block either shares one matrix across all four solver stages, as in a true ODE, or uses one matrix per stage. This is different from our image ablation. The shared version wins on both tasks. One task is Ring8, 8 Gaussians arranged on a circle, which is rotation-symmetric. That raised a question: is the gain from sharing a symmetry effect? Let us check where Ring8's error comes from.

## Slide 10 · Ring8 symmetry (5:40–6:25)

We checked where Ring8's error comes from and whether sharing fixes it. First, training breaks the symmetry: symmetry-breaking error grows late in training, leaving the eight modes unbalanced. Second, rotation averaging helps all four models. Averaging over the 8 rotations lowers SW2 for ODE and ordinary blocks alike. For example, ISRU-D improves from 0.133 to 0.053. Third, the evidence for a symmetry effect of sharing is mixed. The shared model has lower rotation error at only 11 of 16 checks, and its lead disappears after averaging. To wrap up, let us review our three main findings.

## Slide 11 · Findings (6:25–7:00)

To conclude, we have three findings. First, on CelebA, higher Taylor order, ISRU, and sharing gave no FID gain. Second, what remains is linear factors around SiLU. They train with a larger effective step and merge into a plain MLP that matches SwiGLU with a quarter fewer inference parameters. Third, on Ring8, rotation averaging lowered SW2 for all four models. Next, we test whether the larger step alone explains the gain of the factors. Thank you.
