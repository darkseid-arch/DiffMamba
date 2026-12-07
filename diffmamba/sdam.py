"""Bidirectional semantic alignment and similarity-weighted diffusion."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class SemanticDiffusionConv(nn.Module):
    """Equation 12 with a 3x3 neighborhood and cosine guidance similarity.

    Border neighbors are excluded. Constant U has zero diffusion response.
    No artificial noise process or stochastic denoising schedule is used.
    """
    def __init__(self):
        super().__init__()
        self.kernel = nn.Parameter(torch.ones(9) / 9)

    def forward(self, u, guidance):
        u32 = u.float()
        v = F.normalize(guidance.float(), dim=1, eps=1e-6)
        height, width = u.shape[-2:]
        padded_u = F.pad(u32, (1, 1, 1, 1))
        padded_v = F.pad(v, (1, 1, 1, 1))
        valid = F.pad(torch.ones_like(v[:, :1]), (1, 1, 1, 1))
        scores, differences = [], []
        for dy in range(3):
            for dx in range(3):
                neighbor = padded_v[:, :, dy:dy+height, dx:dx+width]
                mask = valid[:, :, dy:dy+height, dx:dx+width].bool()
                score = (v * neighbor).sum(1, keepdim=True).masked_fill(~mask, -1e4)
                scores.append(score)
                differences.append(padded_u[:, :, dy:dy+height, dx:dx+width] - u32)
        weights = torch.stack(scores, dim=2).softmax(2)
        y = torch.zeros_like(u32)
        for i, difference in enumerate(differences):
            y = y + self.kernel[i] * weights[:, :, i] * difference
        return y.to(u.dtype)


class SDAM(nn.Module):
    def __init__(self, channels, grid=16):
        super().__init__()
        self.grid = grid
        reduced = max(8, min(64, channels // 4))
        self.query = nn.Conv2d(channels, reduced, 1, bias=False)
        self.key = nn.Conv2d(channels, reduced, 1, bias=False)
        self.low_value = nn.Conv2d(channels, channels, 1, bias=False)
        self.high_value = nn.Conv2d(channels, channels, 1, bias=False)
        self.diffuse = SemanticDiffusionConv()
        # AF follows the expanded 3x3 -> 1x1 -> 3x3 stack in Figure 6.
        self.fuse = nn.Sequential(nn.Conv2d(channels * 4, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(inplace=False),
                                  nn.Conv2d(channels, channels, 1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(inplace=False),
                                  nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(channels), nn.ReLU(inplace=False))

    def forward(self, low, high, previous=None):
        size = low.shape[-2:]
        high = F.interpolate(high, size=size, mode='bilinear', align_corners=False)
        pooled_size = (min(size[0], self.grid), min(size[1], self.grid))
        l = F.adaptive_avg_pool2d(low, pooled_size)
        h = F.adaptive_avg_pool2d(high, pooled_size)
        q, k = self.query(l).flatten(2).transpose(1, 2), self.key(h).flatten(2)
        similarity = (q.float() @ k.float()) / math.sqrt(k.shape[1])
        forward = similarity.softmax(-1)
        backward = similarity.transpose(1, 2).softmax(-1)
        lv = self.low_value(l).flatten(2).transpose(1, 2)
        hv = self.high_value(h).flatten(2).transpose(1, 2)
        aligned_low = (forward.to(hv.dtype) @ hv).transpose(1, 2).reshape_as(l)
        aligned_high = (backward.to(lv.dtype) @ lv).transpose(1, 2).reshape_as(h)
        aligned_low = F.interpolate(aligned_low, size=size, mode='bilinear', align_corners=False)
        aligned_high = F.interpolate(aligned_high, size=size, mode='bilinear', align_corners=False)
        guidance = (low + high) * .5
        diffusion = self.diffuse((aligned_low + aligned_high) * .5, guidance)
        gate = diffusion.float().softmax(1).to(low.dtype) * low.shape[1]
        # Broadcast the semantic channel weights; retain full-resolution detail.
        fl = gate * (low + aligned_low)
        fh = gate * (high + aligned_high)
        context = high if previous is None else F.interpolate(previous, size=size, mode='bilinear', align_corners=False)
        return self.fuse(torch.cat((fl, fh, low, context), dim=1))
