Talk Script · FFN for Diffusion Model

Total: 1120 words (~8.6 minutes at 130 words per minute)

Slide 1 · FFN for Diffusion Model   0:00–0:15

Hello everyone, I am Zhizhe Zhang. Our idea is to investigate whether an ODE-inspired design works effectively under a flow matching objective. We will simplify this block step by step into a plain MLP, and finally share one side finding. Let us start with our motivation.

Slide 2 · Motivation   0:15–1:00

A residual block is already one Euler step of an ODE. So we asked whether the feedforward network's hidden map can also be an ODE flow. We start from an ordinary FFN and replace the hidden maps before and after the activation with ODE flows. We use a linear ODE, y prime equals P y, with a learned matrix P. Its exact solution is the matrix exponential, which we truncate with a Taylor series. Order one gives a single Euler step, and higher orders add more terms. So which ODE ingredient actually improves generation? Let us test four choices, starting with Taylor order.

Slide 3 · Taylor order   1:00–1:35

We test four choices: the Taylor series, the nonlinearity q, the structure of P, and shared parameters.

All image tests use the authors' JiT-B/16 recipe, trained on CelebA 128 with the exact same budget and evaluation; we look at FID-50K at epoch 160, where lower is better. First, we only vary the Taylor order. Because we use a truncated Taylor expansion, a higher order gives a more accurate ODE solution. Higher orders do not improve FID, so we keep the cheapest choice: one Euler step, y plus P q of y. Next, does q itself matter?

Slide 4 · Nonlinearity   1:35–2:10

q is an elementwise response function added inside the ODE: in both hidden maps, the equation changes from y prime equals P y to y prime equals P q of y. We originally added q so that the ODE itself would bring nonlinearity. The solution of a purely linear ODE is just a fixed matrix, e to the P, which applies the same transform no matter what the input is. Once we add q, the effective matrix varies with the input, and the ODE becomes an input-dependent nonlinear map. We first compared eight responses on two synthetic datasets, Ring8 and Product16: ISRU, tanh, arctan, softsign, erf, SiLU, GELU, and no response at all. None of them wins on both datasets: softsign is best on Ring8, while on Product16 no response is actually best. Moving to CelebA, ISRU gives no FID gain either: the block without q ties with ISRU and with SwiGLU. So we drop q. Next, let us look at the structure of the matrix P.

Slide 5 · Operator structure   2:10–2:45

Third, the structure of P. A dense P is a full matrix that mixes all hidden units with each other. A diagonal P only rescales each unit on its own, so it needs far fewer parameters, and at the same budget the diagonal model can be much wider: 3071 hidden units instead of 1200. Dense P gives the lowest FID here, level with SwiGLU, and after training it merges into the input and output weights, leaving a small plain MLP. So we keep dense P. That leads to our fourth choice: sharing.

Slide 6 · Parameter sharing   2:45–3:20

Fourth, we test parameter sharing between the two hidden maps. At matched parameter budgets, using two separate matrices gives a hidden width of 1200, while sharing one matrix gives width 1536. On CelebA, two separate matrices achieve lower FID. Putting all four choices together gives one Euler step, no response q, a dense matrix, and two separate matrices. What remains is simply linear factors around SiLU. Let us see why this simple block trains so well.

Slide 7 · Effective step   3:20–4:10

Here is the puzzle. Without q, one Euler step is just I plus P, so the block is linear factors around SiLU. Multiply them out and you get a plain MLP, the exact same function. So these factors do not add anything to what the network can represent. Yet the factored form trains better than the same MLP trained directly.
Why? Imagine a weight written as a product: one plus p, times w. During an update, both p and w move, and their changes add up in the product. So for the same gradient, it moves farther than a single weight, and at the same time moves more along directions that are already large. We measured this: each update moves the output about 3 times as far, and the same holds with random gradients, showing this comes from the factored structure itself, not from what the model learned. Raising the plain MLP's learning rate closes part of the gap, but at the same learning rate, the factored form still leads. So this ODE step gives us a better way to train the same MLP, and after training we simply merge these factors away.

Slide 8 · Factored MLP   4:10–5:00

This leads to our final scheme. We train the block with its linear factors, then multiply them into the input and output matrices and deploy a plain MLP. The comparison with SwiGLU is fair, using a matched training budget and the same evaluation. At deployment, our plain MLP matches SwiGLU in FID-50K, at 24.234 versus 24.304. At the same time, it uses 26.5% fewer inference parameters and 60.9% fewer FFN operations per token. With our main result in place, let us turn to a side finding on synthetic data.

Slide 9 · Stage sharing   5:00–5:40

Beyond the main line, we found a different sharing result on two synthetic tasks. Here, a four-step ODE block either shares one matrix across all four solver stages, as in a true ODE, or uses one matrix per stage. This is different from our image ablation. The shared version wins on both tasks. One task is Ring8, 8 Gaussians arranged on a circle, which is rotation-symmetric. That raised a question: is the gain from sharing a symmetry effect? Let us check where Ring8's error comes from.

Slide 10 · Ring8 symmetry   5:40–6:25

We checked where Ring8's error comes from and whether sharing fixes it. First, training breaks the symmetry: symmetry-breaking error grows late in training, leaving the eight modes unbalanced. Second, rotation averaging helps all four models. Averaging over the 8 rotations lowers SW2 for ODE and ordinary blocks alike. For example, ISRU-D improves from 0.133 to 0.053. Third, the evidence for a symmetry effect of sharing is mixed. The shared model has lower rotation error at only 11 of 16 checks, and its lead disappears after averaging. To wrap up, let us review our three main findings.

Slide 11 · Findings   6:25–7:00

To conclude, we have three findings. First, on CelebA, higher Taylor order, ISRU, and sharing gave no FID gain. Second, what remains is linear factors around SiLU. They train with a larger effective step and merge into a plain MLP that matches SwiGLU with a quarter fewer inference parameters. Third, on Ring8, rotation averaging lowered SW2 for all four models. Next, we test whether the larger step alone explains the gain of the factors. Thank you.
