"""Original-size inference with CPU accumulation and explicit CUDA tiles."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

PALETTE = np.array([(255, 255, 255), (0, 0, 255), (0, 255, 255), (0, 255, 0),
                    (255, 255, 0), (255, 0, 0), (150, 90, 190)], dtype=np.uint8)


def positions(length, size, stride):
    if length <= size:
        return [0]
    result = list(range(0, length-size+1, stride))
    if result[-1] != length-size:
        result.append(length-size)
    return result


@torch.no_grad()
def predict(model, image, precision, size=512, mode='tile', overlap=128):
    if size < 32 or image.ndim != 3 or not 0 <= overlap < size:
        raise ValueError('Use CHW images, size>=32 and 0<=overlap<size')
    model.eval()
    device = next(model.parameters()).device
    # Large images and accumulators stay on CPU; only one tile enters the GPU.
    image = image.detach().cpu()
    h, w = image.shape[-2:]
    if mode == 'resize':
        tensor = F.interpolate(image[None], size=(size, size), mode='bilinear', align_corners=False).to(device)
        with precision.autocast():
            logits = model(tensor)['logits']
        return F.interpolate(logits.float().softmax(1).cpu(), size=(h, w), mode='bilinear', align_corners=False)[0]
    if mode != 'tile':
        raise ValueError('Inference mode must be tile or resize')
    padded = F.pad(image, (0, max(0, size-w), 0, max(0, size-h)))
    result = torch.zeros(model.config.num_classes, *padded.shape[-2:], dtype=torch.float32)
    weights = torch.zeros(1, *padded.shape[-2:])
    axis = torch.hann_window(size, periodic=False).clamp_min(.02)
    blend = axis[:, None]*axis[None, :]
    for top in positions(padded.shape[-2], size, size-overlap):
        for left in positions(padded.shape[-1], size, size-overlap):
            tile = padded[:, top:top+size, left:left+size][None].to(device)
            with precision.autocast():
                logits = model(tile)['logits']
            prob = logits.float().softmax(1)[0].cpu()
            result[:, top:top+size, left:left+size] += prob*blend
            weights[:, top:top+size, left:left+size] += blend
    return (result / weights.clamp_min(1e-8))[:, :h, :w]


def save_prediction(image, probabilities, output, palette=None, raw_offset=0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    p = probabilities.detach().cpu().numpy()
    labels = p.argmax(0).astype(np.uint8)
    np.save(output/'probabilities.npy', p.astype(np.float32))
    Image.fromarray(labels).save(output/'labels.png')
    if raw_offset:
        Image.fromarray((labels.astype(np.int64)+raw_offset).astype(np.uint8)).save(output/'raw_ids.png')
    palette = np.asarray(palette if palette is not None else PALETTE, dtype=np.uint8)
    if len(palette) < p.shape[0]:
        raise ValueError('Palette has fewer colors than classes')
    color = palette[labels]
    Image.fromarray(color).save(output/'color.png')
    display = image.detach().cpu().numpy().transpose(1, 2, 0)
    if display.shape[-1] >= 3:
        display = np.clip(display[..., :3]*255, 0, 255)
        Image.fromarray((.45*display+.55*color).astype(np.uint8)).save(output/'overlay.png')
