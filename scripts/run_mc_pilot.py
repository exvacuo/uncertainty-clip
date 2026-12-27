#!/usr/bin/env python3
"""Matched two-epoch RN50 continuation pilot, followed by ImageNet uncertainty evaluation."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys

import torch
from uncertainty_clip.splits import validate_split
from uncertainty_clip.train import manifest_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--initial-checkpoint', type=Path, required=True)
    parser.add_argument('--imagenet-val', type=Path, required=True)
    parser.add_argument('--logs', type=Path, required=True)
    parser.add_argument('--name', default='rn50-feature-pilot-v1')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    root = args.data_dir.expanduser().resolve()
    split = validate_split(root)
    if len(split['train']['shards']) < 100:
        parser.error('Pilot requires at least 100 non-held-out training shards')
    selected = sorted(random.Random(2027).sample(split['train']['shards'], 100))
    catalogue = json.loads((root / 'source.json').read_text())
    counts = {row['name']: row['samples'] for row in catalogue['shards']}
    selection = {'shards': selected, 'samples': sum(counts[name] for name in selected)}
    inputs = manifest_inputs(root, selection)
    logs = args.logs.expanduser().resolve()
    prefix = logs / args.name
    conditions = {'control': logs / f'{args.name}-control-s42',
                  'feature': logs / f'{args.name}-feature-s42'}
    if prefix.exists() or any(path.exists() for path in conditions.values()):
        parser.error('Pilot output already exists; choose a fresh --name')
    common = ['--model', 'RN50-quickgelu', '--pretrained', str(args.initial_checkpoint.resolve()),
              *inputs, '--epochs', '2', '--batch-size', '1024', '--accum-freq', '1', '--workers', '8',
              '--opt', 'adamw', '--lr', '0.00001', '--wd', '0.1', '--beta1', '0.9', '--beta2', '0.999',
              '--eps', '1e-8', '--warmup', '100', '--lr-scheduler', 'cosine', '--precision', 'amp',
              '--device', 'cuda', '--seed', '42', '--save-frequency', '1', '--save-most-recent',
              '--report-to', 'tensorboard', '--logs', str(logs)]
    commands = []
    for condition, path in conditions.items():
        extra = ['--mc-dropout', '0.1', '--mc-dropout-placement', 'feature'] if condition == 'feature' else []
        commands.append([sys.executable, '-m', 'uncertainty_clip.train', *common, '--name', path.name, *extra])
    commands.append([sys.executable, '-m', 'uncertainty_clip.evaluate_uncertainty',
        '--control', str(conditions['control'] / 'checkpoints/epoch_2.pt'),
        '--dropout', str(conditions['feature'] / 'checkpoints/epoch_2.pt'),
        '--reference', str(args.initial_checkpoint.resolve()), '--imagenet-val', str(args.imagenet_val.resolve()),
        '--passes', '20', '--batch-size', '64', '--output-dir', str(prefix / 'evaluation')])
    print(json.dumps({'pilot': 'matched continuation; fresh optimizers; no ImageNet fitting',
                      'selection': selection, 'commands': commands}, indent=2))
    if args.dry_run:
        return
    initial = torch.load(args.initial_checkpoint, map_location='cpu', weights_only=True)
    if initial['epoch'] != 32:
        raise ValueError('This pilot is defined from the completed epoch-32 baseline')
    del initial
    digest = hashlib.sha256()
    with args.initial_checkpoint.open('rb') as stream:
        while block := stream.read(8 * 1024**2):
            digest.update(block)
    prefix.mkdir(parents=True)
    (prefix / 'pilot.json').write_text(json.dumps({'initial_checkpoint': str(args.initial_checkpoint.resolve()),
        'initial_sha256': digest.hexdigest(), 'split_seed': 2027, 'selection': selection,
        'commands': commands, 'purpose': 'Single-seed fixed-budget continuation pilot; not a from-scratch recipe'}, indent=2)+'\n')
    for command in commands:
        subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
