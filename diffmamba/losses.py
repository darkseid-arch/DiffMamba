"""Multiclass OHEM CE and an explicitly supervised semantic boundary head."""
import math
import torch
from torch.nn import functional as F


def boundary_targets(target, ignore_index=255):
    valid = target != ignore_index
    edge = torch.zeros_like(valid)
    supported = valid.clone()
    # A label transition marks both incident pixels. A pixel next to a void
    # label is excluded from BCE rather than interpreted as a background edge.
    for dimension in (-2, -1):
        left = [slice(None)] * target.ndim
        right = [slice(None)] * target.ndim
        left[dimension], right[dimension] = slice(None, -1), slice(1, None)
        left, right = tuple(left), tuple(right)
        pair_valid = valid[left] & valid[right]
        transition = (target[left] != target[right]) & pair_valid
        edge[left] |= transition
        edge[right] |= transition
        supported[left] &= valid[right]
        supported[right] &= valid[left]
    return edge.float(), supported


def segmentation_loss(output, target, alpha=.25, ohem_ratio=.25, ohem_threshold=.7, ignore_index=255):
    if not 0 <= alpha <= 1 or not 0 < ohem_ratio <= 1 or not 0 < ohem_threshold < 1:
        raise ValueError('Invalid loss settings')
    logits = output['logits'].float()
    valid = target != ignore_index
    if valid.any():
        values = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction='none')[valid]
        count = max(1, math.ceil(values.numel() * ohem_ratio))
        sorted_loss = values.sort(descending=True).values
        cutoff = min(-math.log(ohem_threshold), float(sorted_loss[count-1].detach()))
        hard = values[values >= cutoff].mean()
    else:
        hard = logits.sum() * 0
    edge, supported = boundary_targets(target, ignore_index)
    boundary = output['boundary'].float().squeeze(1)
    if boundary.shape != target.shape:
        raise ValueError('Boundary output shape must match target')
    bce = F.binary_cross_entropy_with_logits(boundary[supported], edge[supported]) if supported.any() else boundary.sum() * 0
    loss = alpha * hard + (1 - alpha) * bce
    return loss, {'ohem_ce': float(hard.detach()), 'boundary_bce': float(bce.detach())}
