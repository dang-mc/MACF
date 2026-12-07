"""Run the MACF three-way confidence routing experiments."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .datasets import LAYOUTS, Pair, benchmark_pairs
from .settings import CONFIG_ROOT


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def write_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            for row in records:
                stream.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def datasets(parser):
    parser.add_argument('--dataset', required=True, choices=tuple(LAYOUTS))
    parser.add_argument('--dataset-root', required=True, type=Path)
    parser.add_argument('--limit', type=positive, help='Use only the first N test pairs.')


def weights(parser):
    parser.add_argument('--weights-dir', type=Path, default=Path('weights'))


def model_arguments(parser):
    weights(parser)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--source-weights', type=Path)
    parser.add_argument('--without-source', action='store_true', help='Run the two-way MACF ablation.')
    for stage in ('encoder', 'decoder', 'head'):
        parser.add_argument(f'--without-{stage}-fusion', action='store_true',
                            help=f'Bypass the {stage} fusion residual during inference.')
    defaults = json.loads((CONFIG_ROOT / 'paper.json').read_text())
    for name in ('encoder', 'decoder', 'head', 'temperature', 'luminance', 'source_offset'):
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=defaults[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    verify = commands.add_parser('verify-weights', help='Validate the included MACF weights.')
    weights(verify)
    train = commands.add_parser('train-source', help='Refit only the six Source confidence routers.')
    weights(train)
    train.add_argument('--dataset-root', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--device', default='cuda')
    train.add_argument('--steps', type=positive, default=320)
    infer = commands.add_parser('infer', help='Run one RGB/IR image pair.')
    model_arguments(infer)
    infer.add_argument('--rgb', required=True, type=Path)
    infer.add_argument('--ir', required=True, type=Path)
    infer.add_argument('--dataset', choices=tuple(LAYOUTS), default='atr-umod')
    predict = commands.add_parser('predict', help='Generate label-free test predictions.')
    model_arguments(predict)
    datasets(predict)
    default_batch = json.loads((CONFIG_ROOT / 'paper.json').read_text())['batch_size']
    predict.add_argument('--batch-size', type=positive, default=default_batch)
    predict.add_argument('--output', required=True, type=Path)
    evaluate = commands.add_parser('evaluate', help='Score frozen predictions against official thermal XML.')
    datasets(evaluate)
    evaluate.add_argument('--predictions', required=True, type=Path)
    evaluate.add_argument('--output', type=Path)
    args = parser.parse_args()

    try:
        if args.command == 'verify-weights':
            from .checkpoints import verify_weights
            for path in verify_weights(args.weights_dir):
                print(path)
            return

        if args.command == 'train-source':
            from .training import fit
            fit(args.dataset_root, args.weights_dir, args.device, args.output, args.steps)
            return

        if args.command in ('predict', 'evaluate'):
            pairs = benchmark_pairs(args.dataset_root, args.dataset, args.limit)
        if args.command == 'evaluate':
            from .metrics import evaluate
            results = evaluate(pairs, args.dataset, args.predictions)
            output = json.dumps(results, indent=2, allow_nan=False) + '\n'
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(output)
            else:
                print(output, end='')
            return

        from .inference import predict
        from .model import FusionOptions

        options = FusionOptions(encoder=args.encoder, decoder=args.decoder, head=args.head,
                                temperature=args.temperature, luminance=args.luminance,
                                source_offset=args.source_offset, source_enabled=not args.without_source,
                                encoder_enabled=not args.without_encoder_fusion,
                                decoder_enabled=not args.without_decoder_fusion,
                                head_enabled=not args.without_head_fusion)
        if args.command == 'infer':
            pairs = [Pair(args.rgb.stem, args.rgb, args.ir)]
        rows = predict(pairs, args.dataset, args.weights_dir, args.device, options,
                       args.batch_size if args.command == 'predict' else 1, args.source_weights)
        if args.command == 'infer':
            print(json.dumps(next(rows), allow_nan=False, separators=(',', ':')))
        else:
            write_jsonl(rows, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
