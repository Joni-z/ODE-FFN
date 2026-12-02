# Are the shared ODE model's Ring8 trajectories straighter or smoother?

Registered 2 December 2026, before any measurement. It makes the Ring8 item of the [ODE insight protocol](../ode-insight/protocol.md) (Part 2) concrete. Engineering by a Codex worker, reading by Claude. Nothing is trained.

## Hypothesis

The shared four-step midpoint model generates Ring8 samples along straighter and smoother trajectories than the ordinary and independent-stage models. On CelebA128 no ODE block differed clearly from native SwiGLU, so a null result is expected.

## Models

The five models of the [sharing study](../sharing-equivariance/protocol.md) on symmetric Ring8, seed 0: Shared, Stage, Stage0, FreeISRU and SwiGLU. Checkpoints 15k, 16k, 17k, 18k, 19k and 20k.

## Measurement

Float64 on CPU, the study's native Heun128 sampler, and the first 2,048 base sources of bank 0 of its generation stream. Per checkpoint, the mean over samples of:

- **Straightness:** endpoint displacement over path length.
- **Turning:** mean angle between consecutive predictor velocities, in radians.
- **Jacobian norm:** root mean square over the 128 accepted states of the Frobenius norm of the exact 2 × 2 Jacobian ∂v/∂x.

The same three metrics for the exact Ring8 velocity field, with the same sampler and sources, give the scale. They are description, not a target.

## Reading, fixed now

Against each comparator c, over the six checkpoints:

- *Shared is straighter and smoother:* all three metrics favour Shared (straightness higher, turning lower, Jacobian norm lower) at 5 or 6 of the 6 checkpoints each.
- *c is straighter and smoother:* all three favour c in the same way.
- Otherwise *mixed*.

Four comparisons are made with one seed. A single positive reading is a lead, not a result.

## Limits

One seed, Ring8 only, small velocity MLPs. The six checkpoints come from one trajectory and are not independent.
