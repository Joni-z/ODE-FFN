"""Orientation of individual solver steps and of their composition."""
from ladder import np, torch

def jacobian(y, p, euler, h):
    eye = torch.eye(p.shape[0], dtype=p.dtype)
    # With column vectors, D(Pq) scales the columns of P.
    first = p * (1 + 1.2 * y.square()).pow(-1.5)[:, None, :]
    q = y * torch.rsqrt(1 + 1.2 * y.square())
    f = torch.nn.functional.linear(q, p)
    if euler:
        return eye + h * first, y + h * f
    mid = y + (h / 2) * f
    second = p * (1 + 1.2 * mid.square()).pow(-1.5)[:, None, :]
    fm = torch.nn.functional.linear(mid * torch.rsqrt(1 + 1.2 * mid.square()), p)
    return eye + h * (second @ (eye + (h / 2) * first)), y + h * fm


def step_signs(inputs, operator, euler, depth):
    p = torch.as_tensor(operator, dtype=torch.float64)
    states = torch.as_tensor(inputs, dtype=torch.float64)
    result = np.empty((len(states), depth), dtype=np.int8)
    for start in range(0, len(states), 32):
        y = states[start:start+32]
        for step in range(depth):
            j, y = jacobian(y, p, euler, 1 / depth)
            sign = torch.linalg.slogdet(j).sign
            assert torch.isfinite(sign).all()
            result[start:start+len(y), step] = sign.numpy()
    return result
