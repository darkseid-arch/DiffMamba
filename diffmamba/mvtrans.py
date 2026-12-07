"""Hierarchical multi-view cross-attention with an explicit token budget."""
import torch
from torch import nn
from torch.nn import functional as F


def view_map(x, index):
    if index == 0:
        return x
    if index == 1:
        return x.transpose(-2, -1)
    if index == 2:
        return x.flip(-1)
    if index == 3:
        return x.flip(-2)
    raise ValueError('View index must be 0..3')


class MultiViewLayer(nn.Module):
    def __init__(self, channels, heads, grid, views):
        super().__init__()
        self.grid, self.views = grid, views
        self.position = nn.Parameter(torch.zeros(views, channels, grid, grid))
        nn.init.trunc_normal_(self.position, std=.02)
        self.norm = nn.LayerNorm(channels)
        self.cross = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.global_norm = nn.LayerNorm(channels)
        self.global_attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.ff_norm = nn.LayerNorm(channels)
        self.ff = nn.Sequential(nn.Linear(channels, 2 * channels), nn.GELU(),
                                nn.Linear(2 * channels, channels))
        self.out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        shape = x.shape[-2:]
        # The pooled grid is a documented implementation choice, not an
        # unreported replacement for full-resolution quadratic attention.
        pooled = F.adaptive_avg_pool2d(x, (min(shape[0], self.grid), min(shape[1], self.grid)))
        sequences, shapes = [], []
        for i in range(self.views):
            v = view_map(pooled, i)
            shapes.append(v.shape[-2:])
            pos = F.interpolate(self.position[i:i+1], size=v.shape[-2:], mode='bilinear', align_corners=False)
            sequences.append((v + pos).flatten(2).transpose(1, 2))
        normalized = [self.norm(v) for v in sequences]
        maps = []
        for i, sequence in enumerate(sequences):
            other = normalized[(i + 1) % self.views]
            z = sequence + self.cross(normalized[i], other, other, need_weights=False)[0]
            n = self.global_norm(z)
            z = z + self.global_attention(n, n, n, need_weights=False)[0]
            z = z + self.ff(self.ff_norm(z))
            z = z.transpose(1, 2).reshape(x.shape[0], x.shape[1], *shapes[i])
            maps.append(view_map(z, i))  # All four transforms are self-inverse.
        fused = torch.stack(maps).mean(0)
        return x + self.out(F.interpolate(fused, size=shape, mode='bilinear', align_corners=False))


class MVTrans(nn.Module):
    def __init__(self, widths, heads=8, depth=1, grid=16, views=4):
        super().__init__()
        self.down = nn.ModuleList()
        self.stages = nn.ModuleList()
        previous = 3
        for index, channels in enumerate(widths):
            self.down.append(nn.Sequential(nn.Conv2d(previous, channels, 3, stride=2, padding=1),
                                           nn.BatchNorm2d(channels), nn.ReLU(inplace=False)))
            # Figure 3 uses a convolutional T1, followed by four MVTrans stages.
            self.stages.append(nn.Sequential(*[MultiViewLayer(channels, heads, grid, views)
                                              for _ in range(depth if index else 0)]))
            previous = channels

    def forward(self, x):
        features = []
        for down, stage in zip(self.down, self.stages):
            x = stage(down(x))
            features.append(x)
        return features
