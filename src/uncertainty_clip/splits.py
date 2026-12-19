"""Deterministic, portable CC12M shard holdouts (no image extraction)."""

import json
from pathlib import Path
import random


def make_split(catalog, names, validation_shards=10, seed=42):
    rows = {row['name']: row for row in catalog['shards']}
    names = sorted(names)
    if len(set(names)) != len(names) or not set(names) <= rows.keys():
        raise ValueError('Dataset selection must contain unique catalogued shards')
    if not 0 < validation_shards < len(names):
        raise ValueError('Hold out at least one shard and leave training shards')
    selected = set(random.Random(seed).sample(names, validation_shards))
    result = {'schema': 1, 'method': 'whole-shard-holdout', 'seed': seed,
              'repo': catalog['repo'], 'revision': catalog['revision'],
              'sample_count_basis': 'Publisher shard lengths; valid decodes checked at evaluation'}
    for split, included in [('train', False), ('validation', True)]:
        shards = [name for name in names if (name in selected) == included]
        if any(type(rows[name]['samples']) is not int or rows[name]['samples'] <= 0 for name in shards):
            raise ValueError('Shard sample counts must be positive integers')
        result[split] = {'shards': shards, 'samples': sum(rows[name]['samples'] for name in shards)}
    result['shard_sha256'] = {name: rows[name]['sha256'] for name in names}
    return result


def prepare_split(root, validation_shards=10, seed=42):
    """Use the verified selection and catalogue produced by setup_cc12m.py."""
    root = Path(root)
    source = json.loads((root / 'source.json').read_text())
    dataset = json.loads((root / 'manifests/dataset.json').read_text())
    if (source['repo'], source['revision']) != (dataset['repo'], dataset['revision']):
        raise ValueError('Dataset and source revisions disagree')
    result = make_split(source, dataset['shards'], validation_shards, seed)
    if result['train']['samples'] + result['validation']['samples'] != dataset['samples']:
        raise ValueError('Dataset count disagrees with catalogue')
    for name in dataset['shards']:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    target = root / 'manifests/split.json'
    if target.exists() and json.loads(target.read_text()) != result:
        raise ValueError('Existing split differs; archive it explicitly before defining a new experiment')
    temporary = target.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2) + '\n')
    temporary.replace(target)
    return result


def validate_split(root):
    root = Path(root)
    dataset = json.loads((root / 'manifests/dataset.json').read_text())
    split = json.loads((root / 'manifests/split.json').read_text())
    source = json.loads((root / 'source.json').read_text())
    expected = make_split(source, dataset['shards'], len(split['validation']['shards']), split['seed'])
    if split != expected or (split['repo'], split['revision']) != (dataset['repo'], dataset['revision']):
        raise ValueError('CC12M split differs from the deterministic source catalogue selection')
    if sum(split[key]['samples'] for key in ('train', 'validation')) != dataset['samples']:
        raise ValueError('CC12M split counts disagree with dataset manifest')
    return split
