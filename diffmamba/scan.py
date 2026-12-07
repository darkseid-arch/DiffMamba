"""Selective state recurrence with optional upstream CUDA acceleration."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def affine_prefix(a, b):
    """Inclusive scan of h[t] = a[t]*h[t-1] + b[t], h[-1]=0.

    Last axis is time. Parallel composition avoids division by small products.
    Returns prefix products and zero-initial-state prefix responses.
    """
    offset = 1
    while offset < a.shape[-1]:
        a, b = (torch.cat((a[..., :offset], a[..., offset:] * a[..., :-offset]), -1),
                torch.cat((b[..., :offset], b[..., offset:] + a[..., offset:] * b[..., :-offset]), -1))
        offset *= 2
    return a, b


def selective_scan_torch(u, delta, A, B, C, D, chunk_size=128):
    """Selective state recurrence with exponential decay and Euler input.

    u,delta: [batch,channels,length]; A: [channels,state];
    B,C: [batch,state,length]; D: [channels]. Computes in float32.
    Checkpointed chunks bound saved activation memory during training.
    """
    if chunk_size < 1 or u.shape[-1] < 1:
        raise ValueError('chunk_size and sequence length must be positive')
    u, delta, A, B, C, D = [v.float() for v in (u, delta, A, B, C, D)]
    state = u.new_zeros(u.shape[0], u.shape[1], A.shape[1])
    outputs = []

    def block(uc, dt, bc, cc, initial):
        a = torch.exp(dt[:, :, None] * A[None, :, :, None])
        b = dt[:, :, None] * bc[:, None] * uc[:, :, None]
        p, h = affine_prefix(a, b)
        h = h + p * initial[..., None]
        y = (h * cc[:, None]).sum(2) + D[None, :, None] * uc
        return y, h[..., -1]

    for start in range(0, u.shape[-1], chunk_size):
        sl = slice(start, start + chunk_size)
        inputs = (u[..., sl], delta[..., sl], B[..., sl], C[..., sl], state)
        if torch.is_grad_enabled() and any(v.requires_grad for v in inputs):
            y, state = checkpoint(block, *inputs, use_reentrant=False)
        else:
            y, state = block(*inputs)
        outputs.append(y)
    return torch.cat(outputs, -1)


class SelectiveSSM(nn.Module):
    def __init__(self, channels, state_dim=16, backend='torch', shared_readout=None):
        super().__init__()
        if backend not in ('torch', 'cuda'):
            raise ValueError('backend must be torch or cuda')
        self.backend = backend
        rank = max(1, math.ceil(channels / 16))
        self.rank, self.state_dim = rank, state_dim
        self.input_proj = nn.Conv1d(channels, rank + state_dim, 1, bias=False)
        self.readout = shared_readout if shared_readout is not None else nn.Conv1d(channels, state_dim, 1, bias=False)
        self.delta_proj = nn.Conv1d(rank, channels, 1)
        self.A_log = nn.Parameter(torch.arange(1, state_dim + 1).float().log().repeat(channels, 1))
        # Feedthrough is applied by CAMamba after directional aggregation.
        self.register_buffer('D', torch.zeros(channels))
        nn.init.constant_(self.delta_proj.bias, -3.)

    def forward(self, u):
        dt, b = self.input_proj(u).split((self.rank, self.state_dim), 1)
        c = self.readout(u)
        delta = F.softplus(self.delta_proj(dt))
        A = -self.A_log.float().exp()
        if self.backend == 'cuda':
            if not u.is_cuda:
                raise RuntimeError('CUDA scan requires a CUDA tensor; choose backend=torch on CPU')
            try:
                from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
            except ImportError as exc:
                raise RuntimeError('Install mamba-ssm for backend=cuda; see THIRD_PARTY.md') from exc
            y = selective_scan_fn(u.float(), delta.float(), A, b.float(), c.float(), self.D.float())
        else:
            y = selective_scan_torch(u, delta, A, b, c, self.D)
        return y.to(u.dtype)


