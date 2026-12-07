<!-- Slide number: 1 -->
FFN for Diffusion Model
Zhizhe Zhang

### Notes:
Our project asked one question: what does a hidden ODE add to a transformer's feedforward network? I will take the ODE block apart along four design choices, follow the one lead it gave us into synthetic data, and end with the part that turned out to be useful: a way to train a plain MLP that matches SwiGLU with fewer parameters at inference. Every number comes from our four reports.

<!-- Slide number: 2 -->
INTRODUCTION
Motivation
A residual block is already one Euler step of an ODE: can the FFN's hidden map be an ODE flow?
![ffn-derivation](image-3)
Question: which ODE ingredient possibly improves generation?
2

### Notes:
A residual block is already one Euler step of an ODE, so we asked whether the feedforward network itself should be an ODE flow. Start from the ordinary FFN and replace the hidden maps before and after the activation by ODE flows. Take a linear ODE, y prime equals P y, with a learned matrix P. Its exact solution is the matrix exponential. We truncate the Taylor series at order K. Order one gives a single Euler step. We compare it with higher orders. Which of these ODE ingredients actually helps?

<!-- Slide number: 3 -->
PART 1 · FOUR ABLATIONS FOR ODE LAYERS
Taylor order
Taylor orders 1, 2, 4, and 8 with the response frozen at the input.
![block-axes](image-3)
CelebA · FID-50K at epoch 160 (lower is better)
![ab-accuracy](image-5)
All models: authors' JiT-B/16 recipe on CelebA 128, same budget and evaluation.
Higher order adds nothing: keep one Euler step.
3

### Notes:
First, accuracy. We freeze the diagonal response at the input and vary the Taylor order. A higher order does not improve FID. So we keep the cheapest choice, a single Euler step.

<!-- Slide number: 4 -->
PART 1 · FOUR ABLATIONS FOR ODE LAYERS
Nonlinearity
Does the response q matter? ISRU vs none on CelebA; eight responses on two synthetic tasks.
![block-axes](image-3)
CelebA · FID-50K
Synthetic · SW2, 8 responses
![ab-nonlin](image-5)
![ab-syn-responses](image-7)
All models: authors' JiT-B/16 recipe on CelebA 128, same budget and evaluation.
ISRU gave no FID gain on CelebA: drop q.
4

### Notes:
Second, the response q. On images the block without q ties with ISRU and with SwiGLU. On the synthetic tasks we tried eight responses: bounded ones like tanh, arctan, softsign and erf, unbounded SiLU and GELU, and none. Softsign is best on Ring8, none is best on Product16, and no response wins on both. So we drop q.

<!-- Slide number: 5 -->
PART 1 · FOUR ABLATIONS FOR ODE LAYERS
Operator structure
FFN learning rates are 4× base for dense P and 1× for diagonal P and SwiGLU.
![block-axes](image-3)
CelebA · FID-50K at epoch 160 (lower is better)
![ab-structure](image-5)
All models: authors' JiT-B/16 recipe on CelebA 128, same budget and evaluation.
Our choice is dense P, which merges into the projections.
5

### Notes:
Third, we compare configurations at matched parameter budgets. The dense model uses four times the base FFN learning rate. At base rate the diagonal model scores better. We use the dense model at the higher rate and merge its factors into the projections after training.

<!-- Slide number: 6 -->
PART 1 · FOUR ABLATIONS FOR ODE LAYERS
Parameter sharing
At matched budgets, hidden width is 1200 with two matrices and 1536 with one.
![block-axes](image-3)
CelebA · FID-50K at epoch 160 (lower is better)
![ab-sharing](image-5)
All models: authors' JiT-B/16 recipe on CelebA 128, same budget and evaluation.
Combined: one Euler step, no q, two dense P = linear factors around SiLU.
6

### Notes:
Fourth, sharing. At matched parameter budgets, the two-matrix configuration has lower FID. Combining the four choices, one Euler step, no response, a dense operator and two of them, leaves linear factors around SiLU. That is our block.

<!-- Slide number: 7 -->
PART 2 · OUR BLOCK
Effective step
After merging it is the same function as a plain MLP. Why do the factors train better?
![factors-eq](image-3)
![rate](image-4)
![kappa](image-5)
Effective step
×3
Similar amplification for random gradients
Same function class after merging, but a ×3 larger effective step during training.
7

### Notes:
Removing q leaves one Euler step of y prime equals P y, which is I plus P times y. So the block is W out, I plus P two, SiLU, I plus P one, W in: linear factors around SiLU. Multiplying them out gives a plain MLP with the same function. Yet the factored form trains better than that MLP trained directly. Short restarts give a threefold effective step. A separate calculation gives similar amplification for measured and random gradients. We are testing whether step size explains the FID gain.

<!-- Slide number: 8 -->
PART 2 · OUR BLOCK
Factored MLP
Matched training budgets. FFN learning rate is 4× base for our model and 1× for SwiGLU.
![scheme-diagram](image-3)
−26.5%
inference parameters
95.8M vs 130.4M
−60.9%
FFN MACs per token
1.84M vs 4.72M per block
24.234
FID-50K: matches SwiGLU
SwiGLU 24.304
Training parameters per block: 4,723,200 (ours) vs 4,723,456 (SwiGLU).
An ODE-derived MLP that matches SwiGLU with a quarter fewer inference parameters.
8

### Notes:
This gives our scheme. We train the block with its linear factors, then multiply them into the input and output matrices and deploy a plain MLP. We match the training budget and evaluation. The FFN uses four times the base learning rate in our model and the base rate in SwiGLU. The deployed model has about a quarter fewer inference parameters and about sixty percent fewer FFN operations per token, and its FID matches SwiGLU.

<!-- Slide number: 9 -->
PART 3 · SIDE FINDING: SHARING
Stage sharing
One matrix for all four solver stages, as in a true ODE, vs one matrix per stage.
Ring8 samples · SW2 (lower is better)
![ring8-panel](image-4)
![axis4-syn](image-6)
Shared wins on both tasks.
Ring8 is rotation-symmetric: is that why?
Ring8: 8 Gaussians on a circle
Question: is the gain of sharing a symmetry effect?
9

### Notes:
Beyond the main line, we found something about sharing. On two synthetic tasks, a four-step ODE block that uses one matrix at every solver stage, as a true ODE does, beats one matrix per stage, on both tasks and in all eight sample banks. This is a different kind of sharing from the image ablation. Ring8, eight Gaussians on a circle, is symmetric under rotation by 45 degrees, so the question after Report 3 was whether sharing helps because it makes the block equivariant.

<!-- Slide number: 10 -->
PART 3 · SIDE FINDING: SHARING
Ring8 symmetry
Where does the error come from, and does sharing fix it?
Ring8 SW2: trained vs averaged over 8 rotations
Training breaks the symmetry
symmetry-breaking error grows late in training
1
![c8](image-4)
Averaging lowers SW2 for all four
ISRU-D improves from 0.133 to 0.053
2
No consistent symmetry gain
lower rotation error at 11 of 16 checks
3
On Ring8, rotation averaging helps all four models.
10

### Notes:
Here is what we found. Late in training the models fit the symmetric part of the field better but break the 45-degree symmetry more, so the eight modes become unbalanced. Averaging the trained field over the eight rotations reduces SW2, and it does so for every model, ODE or ordinary. The shared model has lower rotation error at 11 of 16 checkpoints, short of the 13 we required, and its lead disappears after averaging. The tests give mixed evidence for a symmetry effect.

<!-- Slide number: 11 -->
Findings
1  On CelebA, higher Taylor order, ISRU and sharing gave no FID gain.
2  What remains, linear factors around SiLU, trains with a larger effective step and merges into a plain MLP that matches SwiGLU with a quarter fewer inference parameters.
3  On Ring8, rotation averaging lowered SW2 for all four models.
11

### Notes:
To conclude. On CelebA, higher Taylor order, ISRU and sharing gave no FID gain. What remains is linear factors around SiLU. They train with a larger effective step and merge into a plain MLP that matches SwiGLU with about a quarter fewer inference parameters. On Ring8, rotation averaging lowered SW2 for all four models. Next we test whether the larger step alone explains the gain of the factors. Thank you.
