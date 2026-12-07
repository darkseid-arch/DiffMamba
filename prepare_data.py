"""Prepare source-scene manifests, disjoint splits and lossless tiles."""
import argparse
import json
import os
from pathlib import Path
import random
import re


def write_manifest(rows, path):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    result = []
    for row in rows:
        entry = dict(row)
        for key in ('image', 'mask'):
            entry[key] = os.path.relpath(entry[key], path.parent).replace('\\', '/')
        result.append(entry)
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('manifest')
    m.add_argument('--images', required=True)
    m.add_argument('--masks', required=True)
    m.add_argument('--image-glob', default='**/*.tif')
    m.add_argument('--mask-extension', default='.tif')
    m.add_argument('--mask-suffix', default='')
    m.add_argument('--group-regex', help='First capture group identifies the original source scene')
    m.add_argument('--output', required=True)
    s = sub.add_parser('split')
    s.add_argument('--manifest', required=True)
    s.add_argument('--counts', nargs=3, type=int, help='Exact source-group counts: train val test')
    s.add_argument('--seed', type=int, default=42)
    s.add_argument('--output', required=True)
    t = sub.add_parser('tile')
    t.add_argument('--manifest', required=True)
    t.add_argument('--size', type=int, default=2048)
    t.add_argument('--stride', type=int, default=2048)
    t.add_argument('--output', required=True)
    d = sub.add_parser('synthetic')
    d.add_argument('--output', default='data/synthetic')
    d.add_argument('--size', type=int, default=64)
    args = parser.parse_args()
    from diffmamba.data import load_manifest, assert_disjoint, read_array
    if args.command == 'manifest':
        images, masks = Path(args.images).resolve(), Path(args.masks).resolve()
        rows = []
        for image in sorted(images.glob(args.image_glob)):
            if not image.is_file():
                continue
            relative = image.relative_to(images)
            mask = masks / relative.parent / (image.stem + args.mask_suffix + args.mask_extension)
            if not mask.is_file():
                raise FileNotFoundError(mask)
            match = re.search(args.group_regex, relative.as_posix()) if args.group_regex else None
            if args.group_regex and (match is None or match.lastindex is None):
                raise ValueError('group-regex must capture the original source scene ID')
            group = match.group(1) if match else relative.with_suffix('').as_posix()
            rows.append({'image': str(image), 'mask': str(mask), 'group': group})
        if not rows:
            raise ValueError('No images matched')
        write_manifest(rows, args.output)
        load_manifest(args.output)
    elif args.command == 'split':
        rows = load_manifest(args.manifest)
        groups = sorted({r['group'] for r in rows})
        if len(groups) < 3:
            raise ValueError('At least three source groups are required')
        nval, ntest = max(1, round(.2*len(groups))), max(1, round(.1*len(groups)))
        counts = args.counts or [len(groups)-nval-ntest, nval, ntest]
        if min(counts) < 1 or sum(counts) != len(groups):
            raise ValueError('Positive counts must sum to the number of source groups')
        random.Random(args.seed).shuffle(groups)
        cursor, splits = 0, []
        for split, count in zip(('train', 'val', 'test'), counts):
            selected = set(groups[cursor:cursor+count])
            part = [r for r in rows if r['group'] in selected]
            splits.append(part)
            write_manifest(part, Path(args.output)/f'{split}.json')
            cursor += count
        assert_disjoint(*splits)
    elif args.command == 'tile':
        import numpy as np
        from diffmamba.inference import positions
        if args.size < 32 or not 0 < args.stride <= args.size:
            raise ValueError('Use size>=32 and 0<stride<=size')
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        result = []
        for index, row in enumerate(load_manifest(args.manifest)):
            image, mask = read_array(row['image']), read_array(row['mask'])
            if image.ndim != 3 or image.shape[:2] != mask.shape[:2]:
                raise ValueError('Expected matching HWC image and HW/HWC raw mask')
            height, width = image.shape[:2]
            for top in positions(height, args.size, args.stride):
                for left in positions(width, args.size, args.stride):
                    name = f'{index:05d}_{top}_{left}'
                    ip, mp = output/f'{name}.npy', output/f'{name}_mask.npy'
                    if ip.exists() or mp.exists():
                        raise FileExistsError('Tile export does not overwrite files')
                    np.save(ip, image[top:top+args.size, left:left+args.size])
                    np.save(mp, mask[top:top+args.size, left:left+args.size])
                    result.append({'image': str(ip), 'mask': str(mp), 'group': row['group']})
        write_manifest(result, output/'manifest.json')
    else:
        import numpy as np
        from PIL import Image
        from diffmamba.synthetic import make_scene
        if args.size < 32:
            raise ValueError('Synthetic size must be >=32')
        output = Path(args.output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        for split, seeds in [('train', range(21, 29)), ('val', range(801, 803)), ('test', range(901, 903))]:
            rows = []
            for seed in seeds:
                image, mask = make_scene(seed, args.size)
                ip, mp = output/f'{seed}.png', output/f'{seed}_mask.png'
                if ip.exists() or mp.exists():
                    raise FileExistsError('Synthetic export requires a new output directory')
                Image.fromarray(image).save(ip)
                Image.fromarray(mask.astype(np.uint8)).save(mp)
                rows.append({'image': str(ip), 'mask': str(mp), 'group': f'synthetic-{seed}'})
            write_manifest(rows, output/'manifests'/f'{split}.json')
    print(f'Written: {args.output}')


if __name__ == '__main__':
    main()
