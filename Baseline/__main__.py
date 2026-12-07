"""Generate frozen baseline predictions for the MACF evaluation command."""

import argparse
from pathlib import Path

from macf.__main__ import datasets, positive, write_jsonl
from macf.datasets import benchmark_pairs

from .inference import METHODS, SOURCE_METHODS, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=METHODS)
    datasets(parser)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=positive)
    parser.add_argument('--weights-dir', type=Path, default=Path('weights/baselines'))
    parser.add_argument('--source-checkpoint', type=Path,
                        help='Local copy of the official COCO checkpoint and preprocessor.')
    args = parser.parse_args()
    batch_size = args.batch_size or (8 if args.method in SOURCE_METHODS else 1)
    try:
        pairs = benchmark_pairs(args.dataset_root, args.dataset, args.limit)
        rows = predict(pairs, args.method, args.device, batch_size, args.weights_dir, args.source_checkpoint)
        write_jsonl(rows, args.output)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
