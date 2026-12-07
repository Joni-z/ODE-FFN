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

# 中文稿

与上面的英文稿逐段对应，时间分配相同。

## 第 1 页 · FFN for Diffusion Model（0:00–0:15）

大家好，我是 Zhizhe Zhang。我们的问题是：在 transformer 的前馈网络里加一个隐藏的 ODE，到底能带来什么？我们会把这个模块一步步化简成一个普通的 MLP，最后再分享一个旁线发现。先从动机开始。

## 第 2 页 · Motivation（0:15–1:00）

残差块本身就是 ODE 的一步 Euler。所以我们想问：前馈网络的隐层映射能不能也是一个 ODE flow？我们从普通的 FFN 出发，把激活函数前后的两个隐层映射换成 ODE flow。我们用一个线性 ODE，y′ = P y，其中 P 是可学习的矩阵。它的精确解是矩阵指数，我们用泰勒级数把它截断。一阶就是一步 Euler，更高阶会加入更多项。那么，到底哪个 ODE 成分真的能改善生成？我们测试四个选择，先从泰勒阶数开始。

## 第 3 页 · Taylor order（1:00–1:35）

所有图像实验都用作者的 JiT-B/16 配方，在 CelebA 128 上训练，预算和评估完全相同。我们看第 160 个 epoch 的 FID-50K，越低越好。第一，我们把响应在输入处冻结，测试泰勒阶数 1、2、4 和 8。更高的阶数并没有改善 FID。所以我们保留最便宜的选择：一步 Euler。接下来，我们看非线性响应是否重要。

## 第 4 页 · Nonlinearity（1:35–2:10）

第二，我们问非线性响应 q 是否重要。在 CelebA 上，ISRU 没有带来 FID 提升，去掉 q 的模块和 ISRU、和 SwiGLU 都打平。我们还在两个合成任务上用 SW2 测试了八种响应，包括有界函数、无界激活，以及完全不用响应。有一种有界响应在第一个任务上最好，而不用响应在第二个任务上最好。没有一种在两个任务上都赢，所以我们去掉 q。接下来看矩阵 P 的结构。

## 第 5 页 · Operator structure（2:10–2:45）

第三，我们在参数预算对齐的条件下比较算子结构，把稠密矩阵 P 和对角矩阵 P 放在一起比较，同时对照 SwiGLU。稠密 P 使用 4 倍的基础 FFN 学习率，对角 P 和 SwiGLU 使用基础学习率。在基础学习率下，对角模型的分数更好。我们选择稠密 P，因为训练后它可以直接合并进投影矩阵。这就引出第四个设计选择：参数共享。

## 第 6 页 · Parameter sharing（2:45–3:20）

第四，我们测试两个隐层映射之间的参数共享。在参数预算对齐时，用两个独立矩阵的隐层宽度是 1200，共享一个矩阵的宽度是 1536。在 CelebA 上，两个独立矩阵的 FID 更低。把四个选择合在一起：一步 Euler、不要响应 q、稠密矩阵、两个独立矩阵，剩下的就是夹在 SiLU 两边的线性因子。我们来看为什么这个简单的模块训练得这么好。

## 第 7 页 · Effective step（3:20–4:10）

问题在这里。没有 q 之后，一步 Euler 只是在 SiLU 前后各放一个线性因子。如果把这些因子乘进输入和输出权重，就得到一个普通的 MLP。合并之后，函数类完全相同。但分解形式训练得比直接训练的同一个 MLP 更好。为什么？短程重启测试显示，训练时的有效步长大了三倍。另一项计算发现，实测梯度和随机梯度的放大效果差不多。后续我们在检验，这个更大的有效步长能否解释 FID 的提升。接下来把合并后的 MLP 和 SwiGLU 比较。

## 第 8 页 · Factored MLP（4:10–5:00）

这就得到我们最终的方案：用线性因子形式训练这个模块，然后把因子乘进输入和输出矩阵，部署一个普通 MLP。和 SwiGLU 的比较是公平的：训练预算对齐，评估方式相同。我们的 FFN 使用 4 倍基础学习率，SwiGLU 使用基础学习率。部署时，我们的普通 MLP 在 FID-50K 上和 SwiGLU 持平，24.234 对 24.304。同时，它的推理参数少 26.5%，每个 token 的 FFN 运算量少 60.9%。主结果讲完，我们来看合成数据上的一个旁线发现。

## 第 9 页 · Stage sharing（5:00–5:40）

在主线之外，我们在两个合成任务上发现了另一种共享的结果。这里，一个四步的 ODE 模块要么在四个求解阶段共用一个矩阵，就像真正的 ODE 一样，要么每个阶段各用一个矩阵。这和图像上的消融不一样。共享版本在两个任务上都赢了。其中一个任务是 Ring8：8 个高斯分布排成一圈，具有旋转对称性。于是就有了一个问题：共享带来的提升是对称性效应吗？我们来看 Ring8 的误差从哪里来。

## 第 10 页 · Ring8 symmetry（5:40–6:25）

我们检查了 Ring8 的误差来源，以及共享能否修复它。第一，训练会破坏对称性：在训练后期，破坏对称的误差在增长，八个 mode 变得不均衡。第二，旋转平均对四个模型都有帮助。在 8 个旋转方向上取平均，对 ODE 模块和普通模块都能降低 SW2，比如 ISRU-D 从 0.133 降到 0.053。第三，共享带来对称性效应的证据是混合的：共享模型只在 16 次检查中的 11 次旋转误差更低，而且取平均之后它的领先就消失了。最后，我们回顾三个主要发现。

## 第 11 页 · Findings（6:25–7:00）

总结一下，我们有三个发现。第一，在 CelebA 上，更高的泰勒阶数、ISRU 和共享都没有带来 FID 提升。第二，剩下的是夹在 SiLU 两边的线性因子。它们训练时有效步长更大，并且能合并成一个普通 MLP，以少四分之一的推理参数和 SwiGLU 持平。第三，在 Ring8 上，旋转平均降低了四个模型的 SW2。接下来，我们会检验更大的步长能否单独解释这些因子带来的提升。谢谢大家。
