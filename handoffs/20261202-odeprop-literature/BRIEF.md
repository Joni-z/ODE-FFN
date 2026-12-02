# Literature and novelty audit for the ODE property chain

2 Dec 2026 · Implementer: Claude worker · Coordinator: Claude (separate session) · Theory: [docs/report4/ode-properties/derivations.md](../../docs/report4/ode-properties/derivations.md) · Protocol: [protocol.md](../../docs/report4/ode-properties/protocol.md)

## Goal

Know what is already published for each proposition P1 to P7 and each experiment, so that the story claims only what is new, and cites what is not.

## Questions

For each of these, give the closest published result, its exact statement, and how ours differs or does not:

1. Trained networks that are not faithful to their ODE when the solver changes, and the step-size threshold: for example Ott et al. (2021) on ResNets and Neural ODEs, and later work on solver consistency and on step-size regularization.
2. Residual or Euler maps that are or are not flows, invertibility of residual networks, and folding; topological limits of ODE flows (augmented neural ODEs).
3. Linear overparameterization and its effect on training: Arora et al. (2018), ExpandNets, RepVGG, and other collapsible reparameterizations, and their application to transformer FFNs.
4. Volume and divergence of neural ODE blocks, and continuous normalizing flows with constrained divergence.
5. ODE or recurrent views of FFN layers and transformer blocks, and gated FFNs (SwiGLU, GLU) as ODE steps.
6. Parameter trade-offs between width and dense operators inside an FFN.

## Rules

- Every citation is checked by opening the paper or its abstract page in this session. Give the title, authors, venue, year, the URL you opened, and a quote of at most two sentences that supports the claim. If you could not open it, say so and mark it `UNVERIFIED`. Never cite from memory alone.
- Say plainly where our claim is already known, and where it is new. Do not call something new because you did not find it. Say how you searched.
- Keep every quoted sentence short and attributed.

## Scope

Work in your own worktree. Write only `docs/report4/ode-properties/literature.md` and `handoffs/20261202-odeprop-literature/round-1-report.md`. Use web search and fetch. No SSH, no training. Do not send project names or details to outside services beyond ordinary search terms. Do not commit, push, merge or start other agents.

## Report

`literature.md`: one table row per question (what is known, source, what is new in ours, confidence), then the checked references. At most two pages. Then `round-1-report.md` in the format of `handoffs/README.md`.
