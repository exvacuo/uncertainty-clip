#!/usr/bin/env python3
"""Prepare a fixed shard-level holdout from already downloaded CC12M; no downloads."""

import argparse
from pathlib import Path
from uncertainty_clip.splits import prepare_split


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--validation-shards', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    result = prepare_split(args.data_dir.expanduser().resolve(), args.validation_shards, args.seed)
    for split in ('train', 'validation'):
        row = result[split]
        print(f"{split}: {len(row['shards'])} shards, {row['samples']:,} reported pairs")
    print(args.data_dir / 'manifests/split.json')


if __name__ == '__main__':
    main()
