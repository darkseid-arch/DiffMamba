"""Train the compact complete model on procedural scenes, then export a viewer.

This script is supplied for execution on the user's target machine. It was not
executed during source preparation. Synthetic scores are not benchmark results.
"""
import argparse
import base64
import io
import json
from pathlib import Path


def image_url(array):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--backend', choices=['torch', 'cuda'], default='torch')
    parser.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'], default='fp32')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--output', default='artifacts/demo')
    args = parser.parse_args()
    from diffmamba.synthetic import make_scene, CLASSES
    from diffmamba.engine import train, read_checkpoint, make_model
    from diffmamba.inference import predict
    from gpu_runtime import Precision, require_device
    import numpy as np
    from PIL import Image
    root = Path(args.output).resolve()
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Choose a new empty output directory for the compact demo')
    root.mkdir(parents=True, exist_ok=True)
    for split, seeds in [('train', range(21, 29)), ('val', range(801, 803)), ('test', range(901, 903))]:
        rows = []
        for seed in seeds:
            rgb, target = make_scene(seed, 64)
            ip, mp = root/f'{seed}.png', root/f'{seed}_mask.png'
            Image.fromarray(rgb).save(ip)
            Image.fromarray(target.astype(np.uint8)).save(mp)
            rows.append({'image': ip.name, 'mask': mp.name, 'group': f'synthetic-{seed}'})
        (root/f'{split}.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    cfg = {'model': {'in_channels': 3, 'num_classes': 4, 'encoder': 'compact',
                    'widths': [8, 16, 24, 32, 48], 'heads': 2, 'view_depth': 1,
                    'views': 2, 'token_grid': 4, 'alignment_grid': 4, 'state_dim': 4,
                    'backend': args.backend, 'freeze_bn': True, 'imagenet_normalize': False},
           'data': {'num_classes': 4, 'class_names': CLASSES, 'train': 'train.json', 'val': 'val.json',
                    'test': 'test.json', 'label_mode': 'indexed', 'ignore_index': 255,
                    'channels': [0, 1, 2], 'image_scale': 255, 'crop_size': 64,
                    'patches_per_scene': 1, 'color_jitter': .1},
           'training': {'output': 'checkpoints', 'epochs': args.epochs, 'batch_size': 2,
                        'workers': 0, 'lr': 1e-3, 'weight_decay': 1e-3, 'seed': 42,
                        'precision': args.precision, 'alpha': .25, 'ohem_ratio': .25, 'ohem_threshold': .7, 'momentum': .9, 'poly_power': .9},
           'validation': {'size': 64, 'mode': 'resize', 'overlap': 16}}
    (root/'config.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    train(root/'config.json', args.device)
    saved = read_checkpoint(root/'checkpoints'/'best.pt')
    device = require_device(args.device)
    model = make_model(saved, device)
    rgb, target = make_scene(901, 64)  # Held out from training and validation.
    import torch
    image = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float()/255
    prob = predict(model, image, Precision(device, args.precision), 64, 'resize', 16)
    palette = [[64, 131, 72], [197, 96, 65], [177, 177, 172], [43, 100, 166]]
    payload = {'image': image_url(rgb), 'target': image_url(target.astype(np.uint8)),
               'prediction': image_url(prob.argmax(0).numpy().astype(np.uint8)),
               'classes': CLASSES, 'palette': palette,
               'caption': f'Actual compact-model prediction after {args.epochs} synthetic training epochs. Held-out procedural scene 901; no benchmark data.'}
    source = Path(__file__).with_name('demo.html').read_text(encoding='utf-8')
    marker = '<script id="demo-payload" type="application/json">null</script>'
    if marker not in source:
        raise ValueError('Demo template marker is missing')
    source = source.replace(marker, '<script id="demo-payload" type="application/json">'+json.dumps(payload)+'</script>')
    (root/'DiffMamba_Demo.html').write_text(source, encoding='utf-8')
    print(f'Open {root / "DiffMamba_Demo.html"}')


if __name__ == '__main__':
    main()
