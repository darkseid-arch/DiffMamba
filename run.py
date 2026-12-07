"""DiffMamba training, original-size evaluation and image prediction."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    train_parser = sub.add_parser('train')
    train_parser.add_argument('--config', default='gpu_config.json')
    train_parser.add_argument('--resume')
    train_parser.add_argument('--epochs', type=int)
    train_parser.add_argument('--batch-size', type=int)
    train_parser.add_argument('--output')
    evaluation = sub.add_parser('evaluate')
    evaluation.add_argument('--checkpoint', required=True)
    evaluation.add_argument('--manifest', required=True)
    evaluation.add_argument('--output', default='artifacts/evaluation.json')
    prediction = sub.add_parser('predict')
    prediction.add_argument('--checkpoint', required=True)
    prediction.add_argument('--image', required=True)
    prediction.add_argument('--output', default='artifacts/prediction')
    for command in (train_parser, evaluation, prediction):
        command.add_argument('--device', default='cuda:0')
        command.add_argument('--backend', choices=['torch', 'cuda'])
        command.add_argument('--precision', choices=['fp32', 'fp16', 'bf16'])
    for command in (evaluation, prediction):
        command.add_argument('--size', type=int, default=256)
        command.add_argument('--mode', choices=['tile', 'resize'], default='tile')
        command.add_argument('--overlap', type=int, default=64)
    args = parser.parse_args()
    # Imports are lazy: --help does not import PyTorch or inspect GPUs.
    from diffmamba.engine import train, read_checkpoint, make_model, evaluate
    from gpu_runtime import require_device, Precision
    if args.command == 'train':
        result = train(args.config, args.device, args.resume, args.precision, args.backend,
                       args.epochs, args.batch_size, args.output)
        print(f'Checkpoints and logs: {result}')
        return
    saved = read_checkpoint(args.checkpoint)
    device = require_device(args.device)
    model = make_model(saved, device, args.backend)
    precision = Precision(device, args.precision or saved.get('precision', 'fp32'))
    data = saved['config']['data']
    if args.command == 'evaluate':
        from diffmamba.data import load_manifest, assert_disjoint
        train_manifest = data.get('train')
        # When the original train manifest remains available, reject evaluation leakage.
        if train_manifest and Path(train_manifest).is_file():
            assert_disjoint(load_manifest(train_manifest), load_manifest(args.manifest))
        result = evaluate(model, args.manifest, data, precision, args.size, args.mode, args.overlap)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print(json.dumps(result, indent=2))
    else:
        from diffmamba.data import read_image
        from diffmamba.inference import predict, save_prediction
        image = read_image(args.image, data.get('channels', [0, 1, 2]), data.get('image_scale', 255))
        prob = predict(model, image, precision, args.size, args.mode, args.overlap)
        save_prediction(image, prob, args.output, data.get('palette'), 1 if data.get('label_mode') == 'gid15' else 0)
        metadata = {'image': str(Path(args.image).resolve()), 'checkpoint': str(Path(args.checkpoint).resolve()),
                    'class_names': data.get('class_names'), 'label_mode': data.get('label_mode'),
                    'mode': args.mode, 'size': args.size, 'overlap': args.overlap,
                    'display': 'First three selected input bands; false color if bands are not RGB.'}
        (Path(args.output)/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        print(f'Prediction files: {Path(args.output).resolve()}')


if __name__ == '__main__':
    main()
