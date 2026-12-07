"""Coordinate attention, selective recurrence and four directional scans."""
import torch
from torch import nn
from .scan import SelectiveSSM


class CoordinateAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(8, channels // 32)
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.activation = nn.Hardswish()
        self.height = nn.Conv2d(hidden, channels, 1)
        self.width = nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        h, w = x.shape[-2:]
        axial = torch.cat((x.mean(-1, keepdim=True), x.mean(-2, keepdim=True).transpose(-2, -1)), dim=-2)
        y = self.activation(self.reduce(axial))
        yh, yw = y.split((h, w), dim=-2)
        return x * self.height(yh).sigmoid() * self.width(yw.transpose(-2, -1)).sigmoid()


def diagonal_orders(height, width, device):
    """Four deterministic diagonal zigzag orders; each is a permutation.

    The paper names corner-to-corner scans without specifying traversal order.
    Coordinates on each anti-diagonal are read in increasing row order.
    """
    index = torch.arange(height * width, device=device).reshape(height, width)
    y, x = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing='ij')
    order = ((y + x) * (height + 1) + y).flatten().argsort()
    forward = index.flatten()[order]
    mirrored = index.flip(-1).flatten()[order]
    return (forward, forward.flip(0), mirrored, mirrored.flip(0))


class CAMamba(nn.Module):
    def __init__(self, channels, state_dim=16, backend='torch'):
        super().__init__()
        self.pre = nn.Sequential(nn.Conv2d(channels, channels, 1, bias=False),
                                  nn.BatchNorm2d(channels), nn.SiLU())
        self.norm = nn.LayerNorm(channels)
        self.ca1, self.ca2 = CoordinateAttention(channels), CoordinateAttention(channels)
        self.linear1, self.linear2 = nn.Conv2d(channels, channels, 1), nn.Conv2d(channels, channels, 1)
        self.depthwise = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.activation = nn.SiLU()
        self.ssm1 = SelectiveSSM(channels, state_dim, backend)
        self.ssm2 = SelectiveSSM(channels, state_dim, backend)
        self.out_norm = nn.LayerNorm(channels)
        self.out = nn.Sequential(nn.Conv2d(channels, channels * 2, 1), nn.GELU(),
                                 nn.Conv2d(channels * 2, channels, 1))
        # Feedthrough is applied once per branch after directional aggregation.
        self.skip1 = nn.Parameter(torch.ones(channels))
        self.skip2 = nn.Parameter(torch.ones(channels))

    def forward(self, x):
        residual = self.pre(x) + x
        z = self.norm(residual.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        one = self.activation(self.depthwise(self.linear1(self.ca1(z))))
        two = self.activation(self.linear2(self.ca2(z)))
        b, c, h, w = two.shape
        first = self.ssm1(one.flatten(2)).reshape_as(one) + self.skip1[None, :, None, None] * one
        flat = two.flatten(2)
        scans = []
        for order in diagonal_orders(h, w, two.device):
            seq = self.ssm2(flat.index_select(-1, order))
            scans.append(seq.index_select(-1, order.argsort()))
        second = torch.stack(scans).mean(0).reshape(b, c, h, w)
        second = second + self.skip2[None, :, None, None] * two
        mixed = self.out_norm((first * second).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return residual + self.out(mixed)
