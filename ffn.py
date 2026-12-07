"""The project's only model extension: replace the official block FFN."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class FreeISRU(nn.Module):
    """Existing synthetic response; independent square maps, fixed duration0.6.

    The forward and Taylor initialization are copied from the project's
    research-cubic-split-2026-10-26/cubic_core.py. P has the professor layer's
    Linear weight distribution; old experiment RNG positions are not reused.
    """
    def __init__(self, dim):
        super().__init__()
        p = torch.empty(dim, dim)
        nn.init.kaiming_uniform_(p, a=math.sqrt(5))
        initial = torch.eye(dim) + .3 * p + .045 * (p @ p)
        self.matrix1 = nn.Parameter(initial.clone())
        self.matrix2 = nn.Parameter(initial.clone())

    def forward(self, x):
        u = F.linear(x, self.matrix1)
        return F.linear(u * torch.rsqrt(1 + 1.2 * u.square()), self.matrix2)


class ISRU_DLayer(nn.Module):
    """Taylor action of exp(P diag(d(h0))); d stays fixed within the series."""

    def __init__(self, dim: int, orders: int = 8, *, operator=None) -> None:
        super().__init__()
        if orders < 1:
            raise ValueError('Taylor order must be positive')
        self.orders = orders
        self.proj = nn.Linear(dim, dim, bias=False) if operator is None else operator

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diagonal = torch.rsqrt(1 + 1.2 * x.square())
        term = x
        out = x
        for k in range(1, self.orders + 1):
            term = self.proj(term * diagonal) / k
            out = out + term
        return out


class LinearLayer(nn.Module):
    """First-order shell with the diagonal response fixed at one."""

    def __init__(self, dim, *, operator=None):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False) if operator is None else operator

    def forward(self, y):
        return y + self.proj(y)


class MidpointLayer(nn.Module):
    """Integrate y' = P q(y) over unit time, refreshing the ISRU at each stage."""
    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.substeps = 4

    def drift(self, y):
        return self.proj(y * torch.rsqrt(1 + 1.2 * y.square()))

    def solve(self, y):
        dt = 1 / self.substeps
        for _ in range(self.substeps):
            half = y + (0.5 * dt) * self.drift(y)
            y = y + dt * self.drift(half)
        return y

    def forward(self, y):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.solve, y, use_reentrant=False, preserve_rng_state=False)
        return self.solve(y)


class TwoFlowFFN(nn.Module):
    def __init__(self, dim, hidden_dim, make_layer, *, shared=False):
        super().__init__()
        if hidden_dim < 0:
            raise ValueError('Internal width must be nonnegative')
        width = hidden_dim or dim
        self.input_proj = nn.Linear(dim, width, bias=False) if width != dim else nn.Identity()
        self.ode1 = make_layer(width)
        if not shared:
            self.ode2 = make_layer(width)
        self.output_proj = nn.Linear(width, dim, bias=False) if width != dim else nn.Identity()
        if width != dim:
            nn.init.xavier_uniform_(self.input_proj.weight)
            nn.init.xavier_uniform_(self.output_proj.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        return self.output_proj(self.ode2(F.silu(self.ode1(x))))


class ISRU_D(TwoFlowFFN):
    def __init__(self, dim: int, orders: int = 8, hidden_dim: int = 0) -> None:
        super().__init__(dim, hidden_dim, lambda width: ISRU_DLayer(width, orders))


WIDTHS = {'shared_flow': 1536, 'lowrank_flow': 2048, 'diag_flow': 3071, 'diag_linear': 3071, 'lowrank_linear': 2048}


class SharedFlowFFN(TwoFlowFFN):
    """Register one K1 operator so checkpoints and both EMAs store it once."""

    def __init__(self, dim, width):
        super().__init__(dim, width, lambda w: ISRU_DLayer(w, 1), shared=True)

    @property
    def ode2(self):
        return self.ode1


class DiagonalOperator(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.p = nn.Parameter(torch.empty(width))
        bound = 1 / math.sqrt(width)
        nn.init.uniform_(self.p, -bound, bound)

    def forward(self, y):
        return self.p * y


def lowrank_layer(width, *, linear=False):
    factors = nn.Sequential(nn.Linear(width, 192, bias=False), nn.Linear(192, width, bias=False))
    return LinearLayer(width, operator=factors) if linear else ISRU_DLayer(width, 1, operator=factors)


LR_CONTROL_PARENTS = {'swiglu_4x': 'swiglu', 'linear_shell_4x': 'linear_shell', 'isru_d_4x': 'isru_d'}


MLP_INIT_ARMS = ('mlp_init', 'mlp_init_2x', 'mlp_init_4x', 'mlp_init_3x', 'mlp_init_12x')


GATE_ARMS = ('swiglu_ode2', 'swiglu_exp')


class IntegratedGateFFN(nn.Module):
    """Reuse the initialized JiT projections and integrate only the scalar gate."""

    def __init__(self, native, arm):
        super().__init__()
        self.w12, self.w3, self.ffn_dropout = native.w12, native.w3, native.ffn_dropout
        self.training = native.training
        self.arm = arm

    def forward(self, x):
        a, v = self.w12(x).chunk(2, dim=-1)
        g = F.silu(a)
        if self.arm == 'swiglu_ode2':
            gate = ((g + 1) / 2).square()
        else:
            # CUDA autocast may evaluate exp in float32. Keep the native hidden dtype.
            gate = (g - 1).exp().to(g.dtype)
        return self.w3(self.ffn_dropout(gate * v))


@torch.no_grad()
def residual_matrix(layer):
    weight = layer.proj.weight.double()
    return torch.eye(weight.size(0), device=weight.device, dtype=weight.dtype) + weight


class LinearGateFFN(nn.Module):
    """Native SwiGLU projections with a collapsible hidden linear residual."""

    def __init__(self, native):
        super().__init__()
        self.w12, self.w3, self.ffn_dropout = native.w12, native.w3, native.ffn_dropout
        self.flow = LinearLayer(self.w3.in_features)
        self.train(native.training)

    def forward(self, x):
        a, v = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.flow(self.ffn_dropout(F.silu(a) * v)))

    @torch.no_grad()
    def collapsed(self):
        from model_jit import SwiGLUFFN

        with torch.device('meta'):
            native = SwiGLUFFN(self.w3.out_features, 3 * self.w3.in_features // 2,
                               self.ffn_dropout.p, bias=self.w3.bias is not None)
        native.to_empty(device=self.w3.weight.device).to(self.w3.weight.dtype)
        native.w12.load_state_dict(self.w12.state_dict())
        native.w3.load_state_dict(self.w3.state_dict())
        native.w3.weight.copy_(self.w3.weight.double() @ residual_matrix(self.flow))
        return native.train(self.training)


def replace_ffn(model, name, orders=8, hidden_dim=0):
    """Leave SwiGLU exactly native; replace only block.mlp for the candidate."""
    if name == 'isru_d_4x' and (orders != 1 or hidden_dim != 1200):
        raise ValueError('isru_d_4x requires order 1 and internal width 1200')
    name = LR_CONTROL_PARENTS.get(name, name)
    if name in ('linear_shell', 'mlp', 'swiglu_narrow', *MLP_INIT_ARMS) and hidden_dim != 1200:
        raise ValueError(f'{name} requires internal width 1200')
    if name in WIDTHS and hidden_dim != WIDTHS[name]:
        raise ValueError(f'{name} requires internal width {WIDTHS[name]}')
    if hidden_dim and name not in WIDTHS and name not in ('isru_d', 'midpoint', 'linear_shell', 'mlp', 'swiglu_narrow', *MLP_INIT_ARMS):
        raise ValueError('Internal ODE width requires an ODE FFN')
    if name == 'swiglu':
        return
    if name != 'swiglu_linear' and name not in WIDTHS and name not in GATE_ARMS and name not in ('isru', 'isru_d', 'midpoint', 'linear_shell', 'mlp', 'swiglu_narrow', *MLP_INIT_ARMS):
        raise ValueError(f'Unknown FFN: {name}')
    # Candidate initialization must not shift the training RNG stream.
    with torch.random.fork_rng(devices=[]):
        for block in model.blocks:
            if name == 'swiglu_linear':
                block.mlp = LinearGateFFN(block.mlp)
                continue
            if name in GATE_ARMS:
                block.mlp = IntegratedGateFFN(block.mlp, name)
                continue
            if name == 'swiglu_narrow':
                # JiT scales its constructor argument by 2/3 internally.
                native = block.mlp
                narrow = type(native)(native.w3.out_features, 3 * hidden_dim // 2, native.ffn_dropout.p)
                for proj in (narrow.w12, narrow.w3):
                    nn.init.xavier_uniform_(proj.weight)
                    nn.init.zeros_(proj.bias)
                block.mlp = narrow
                continue
            if block.mlp.ffn_dropout.p != 0:
                raise ValueError('The existing ISRU experiment requires proj_dropout=0')
            dim = block.mlp.w3.out_features
            if name == 'shared_flow':
                block.mlp = SharedFlowFFN(dim, hidden_dim)
            elif name == 'lowrank_flow':
                block.mlp = TwoFlowFFN(dim, hidden_dim, lowrank_layer)
            elif name == 'lowrank_linear':
                block.mlp = TwoFlowFFN(dim, hidden_dim, lambda w: lowrank_layer(w, linear=True))
            elif name == 'diag_flow':
                block.mlp = TwoFlowFFN(dim, hidden_dim, lambda w: ISRU_DLayer(w, 1, operator=DiagonalOperator(w)))
            elif name == 'diag_linear':
                block.mlp = TwoFlowFFN(dim, hidden_dim, lambda w: LinearLayer(w, operator=DiagonalOperator(w)))
            elif name in ('linear_shell', 'mlp', *MLP_INIT_ARMS):
                block.mlp = TwoFlowFFN(dim, hidden_dim, LinearLayer)
                if name in MLP_INIT_ARMS:
                    with torch.no_grad():
                        shell = block.mlp
                        shell.input_proj.weight.copy_(residual_matrix(shell.ode1) @ shell.input_proj.weight.double())
                        shell.output_proj.weight.copy_(shell.output_proj.weight.double() @ residual_matrix(shell.ode2))
                if name != 'linear_shell':
                    # Draw the complete R1 initialization so every block keeps its paired projections.
                    block.mlp.ode1 = nn.Identity()
                    block.mlp.ode2 = nn.Identity()
            elif name == 'midpoint':
                block.mlp = TwoFlowFFN(dim, hidden_dim, MidpointLayer)
            else:
                block.mlp = FreeISRU(dim) if name == 'isru' else ISRU_D(dim, orders, hidden_dim)
