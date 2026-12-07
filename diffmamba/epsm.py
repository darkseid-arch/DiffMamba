"""Efficient channel interaction and real-valued amplitude/phase mixing."""
import math
import torch
from torch import nn


class EPSM(nn.Module):
    def __init__(self, channels, kernel=5):
        super().__init__()
        if kernel == 0:
            kernel = int(abs((math.log2(channels) + 1) / 2))
            kernel += 1 if kernel % 2 == 0 else 0
        if kernel < 1 or kernel % 2 != 1:
            raise ValueError('ECA kernel must be positive odd, or zero for adaptive')
        self.channel = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)
        self.amplitude = nn.Conv2d(channels, channels, 1)
        self.phase = nn.Conv2d(channels, channels, 1)
        self.real_mix = nn.Conv2d(channels, channels, 1, bias=False)
        self.imag_mix = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        descriptor = x.mean((-2, -1)).unsqueeze(1)
        gate = self.channel(descriptor).sigmoid().squeeze(1)[:, :, None, None]
        # Trigonometric reductions use FP32 even under autocast.
        amplitude = self.amplitude(x).float()
        phase = self.phase(x).float()
        mixed = self.real_mix((amplitude * phase.cos()).to(x.dtype))
        mixed = mixed + self.imag_mix((amplitude * phase.sin()).to(x.dtype))
        return mixed + gate * mixed
