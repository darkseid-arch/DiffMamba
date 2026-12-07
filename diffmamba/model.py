"""DiffMamba: ResNet101/EPSM + MVTrans + SDAM + CAMamba decoder."""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .epsm import EPSM
from .mvtrans import MVTrans
from .sdam import SDAM
from .camamba import CAMamba


@dataclass
class ModelConfig:
    in_channels: int = 3
    num_classes: int = 6
    encoder: str = 'resnet101'
    widths: tuple = (64, 256, 512, 1024, 1024)
    heads: int = 8
    view_depth: int = 1
    views: int = 4
    token_grid: int = 16
    alignment_grid: int = 16
    state_dim: int = 16
    eca_kernel: int = 5
    backend: str = 'torch'
    freeze_bn: bool = True
    imagenet_normalize: bool = True


class LocalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoder_type = config.encoder
        if config.encoder == 'resnet101':
            from torchvision.models import resnet101
            self.backbone = resnet101(weights=None)
            self.backbone.fc = nn.Identity()
            source_widths = (64, 256, 512, 1024, 2048)
            self.adapters = nn.ModuleList([nn.Identity() if a == b else nn.Conv2d(a, b, 1)
                                           for a, b in zip(source_widths, config.widths)])
        elif config.encoder == 'compact':
            self.stages = nn.ModuleList()
            previous = 3
            for channels in config.widths:
                self.stages.append(nn.Sequential(nn.Conv2d(previous, channels, 3, 2, 1, bias=False),
                    nn.BatchNorm2d(channels), nn.ReLU(inplace=False),
                    nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(channels), nn.ReLU(inplace=False)))
                previous = channels
        else:
            raise ValueError('encoder must be resnet101 or compact')

    def forward(self, x):
        if self.encoder_type == 'compact':
            result = []
            for stage in self.stages:
                x = stage(x)
                result.append(x)
            return result
        r = self.backbone
        x = r.relu(r.bn1(r.conv1(x)))
        features = [x]
        x = r.maxpool(x)
        for stage in (r.layer1, r.layer2, r.layer3, r.layer4):
            x = stage(x)
            features.append(x)
        return [adapter(x) for adapter, x in zip(self.adapters, features)]


class DiffMamba(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if isinstance(config, ModelConfig) else ModelConfig(**(config or {}))
        c = self.config
        if c.in_channels != 3 or c.num_classes < 2 or len(c.widths) != 5:
            raise ValueError('Use three selected bands, >=2 classes and five stage widths')
        if c.heads < 1 or any(w < 8 or w % c.heads for w in c.widths):
            raise ValueError('Stage widths must be >=8 and divisible by heads')
        if min(c.token_grid, c.alignment_grid, c.state_dim, c.view_depth) < 1 or not 2 <= c.views <= 4:
            raise ValueError('Invalid grid, state, depth or view count')
        self.local = LocalEncoder(c)
        self.epsm = nn.ModuleList([EPSM(w, c.eca_kernel) for w in c.widths])
        self.global_encoder = MVTrans(c.widths, c.heads, c.view_depth, c.token_grid, c.views)
        self.sdam = nn.ModuleList([SDAM(w, c.alignment_grid) for w in c.widths])
        self.propagate = nn.ModuleList([nn.Conv2d(a, b, 1) for a, b in zip(c.widths[:-1], c.widths[1:])])
        self.camamba = nn.ModuleList([CAMamba(w, c.state_dim, c.backend) for w in c.widths[1:]])
        self.decode = nn.ModuleList([nn.Sequential(nn.Conv2d(a + b, a, 3, padding=1, bias=False),
            nn.BatchNorm2d(a), nn.ReLU(inplace=False)) for a, b in zip(c.widths[:-1], c.widths[1:])])
        self.head = nn.Conv2d(c.widths[0], c.num_classes, 1)
        self.boundary_head = nn.Conv2d(c.widths[0], 1, 1)
        self.register_buffer('mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))
        self.train(True)

    def train(self, mode=True):
        super().train(mode)
        if self.config.freeze_bn:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()  # Affine parameters remain trainable.
        return self

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError('Input must be BCHW with three bands and sides >=32')
        shape = image.shape[-2:]
        x = (image - self.mean) / self.std if self.config.imagenet_normalize else image
        local = [module(xi) for module, xi in zip(self.epsm, self.local(x))]
        global_features = self.global_encoder(x)
        aligned, previous = [], None
        for i, (low, high, module) in enumerate(zip(local, global_features, self.sdam)):
            context = self.propagate[i-1](previous) if i else None
            previous = module(low, high, context)
            aligned.append(previous)
        decoded = aligned[-1]
        for i in range(4, 0, -1):
            decoded = self.camamba[i-1](decoded)
            up = F.interpolate(decoded, size=aligned[i-1].shape[-2:], mode='bilinear', align_corners=False)
            decoded = self.decode[i-1](torch.cat((aligned[i-1], up), 1))
        return {'logits': F.interpolate(self.head(decoded), size=shape, mode='bilinear', align_corners=False),
                'boundary': F.interpolate(self.boundary_head(decoded), size=shape, mode='bilinear', align_corners=False)}
