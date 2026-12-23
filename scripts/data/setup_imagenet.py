#!/usr/bin/env python3
"""Prepare ImageNet-1K validation from an existing CLS-LOC ZIP; never download or extract training images."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / 'data/imagenet'


def validate_validation(root, classes=1000, per_class=50):
    folders = sorted((root / 'val').iterdir())
    if len(folders) != classes or any(not p.is_dir() or not re.fullmatch(r'n\d{8}', p.name) for p in folders):
        raise ValueError(f'Expected {classes} ImageNet synset folders in {root / "val"}')
    ids = set()
    for folder in folders:
        files = list(folder.iterdir())
        if len(files) != per_class:
            raise ValueError(f'Expected {per_class} validation images in {folder}')
        for path in files:
            match = re.fullmatch(r'ILSVRC2012_val_(\d{8})\.JPEG', path.name)
            if not path.is_file() or not match or path.stat().st_size == 0:
                raise ValueError(f'Unexpected validation image: {path}')
            index = int(match[1])
            if index in ids:
                raise ValueError(f'Duplicated ImageNet validation image: {path.name}')
            ids.add(index)
    if ids != set(range(1, classes * per_class + 1)):
        raise ValueError('Validation filenames do not cover the expected image IDs exactly')
    return {'split': 'ILSVRC2012-validation', 'classes': classes, 'samples': len(ids),
            'images_per_class': per_class, 'synsets': [p.name for p in folders],
            'class_order': 'Lexicographically sorted WordNet synsets, matching native ImageFolder',
            'images_modified': False}


def prepare_validation(archive_path, root, workers=4, classes=1000, per_class=50):
    """Use official per-image localization annotations for validation class labels."""
    with zipfile.ZipFile(archive_path) as archive:
        annotations, images = {}, {}
        for member in archive.infolist():
            annotation = re.search(r'(?:^|/)Annotations/CLS-LOC/val/(ILSVRC2012_val_\d{8})\.xml$', member.filename)
            image = re.search(r'(?:^|/)Data/CLS-LOC/val/(ILSVRC2012_val_\d{8})\.JPEG$', member.filename)
            if annotation or image:
                table, key = (annotations, annotation[1]) if annotation else (images, image[1])
                if key in table:
                    raise ValueError(f'Duplicated archive member: {key}')
                table[key] = member
        expected = {f'ILSVRC2012_val_{i:08d}' for i in range(1, classes * per_class + 1)}
        if set(annotations) != expected or set(images) != expected:
            raise ValueError('Archive must contain the complete validation images and annotations')
        labels = {}
        for key in sorted(expected):
            xml = ET.fromstring(archive.read(annotations[key]))
            synsets = {node.text for node in xml.findall('.//object/name')}
            if len(synsets) != 1 or not re.fullmatch(r'n\d{8}', next(iter(synsets)) or ''):
                raise ValueError(f'Ambiguous or invalid validation class: {key}')
            labels[key] = next(iter(synsets))
        counts = Counter(labels.values())
        if len(counts) != classes or set(counts.values()) != {per_class}:
            raise ValueError('Official validation labels do not have the expected class distribution')
        root.mkdir(parents=True, exist_ok=True)
        required = sum(row.file_size for row in images.values())
        if shutil.disk_usage(root).free < required + 1_000_000_000:
            raise RuntimeError('Insufficient disk space for validation and a 1 GB reserve')
        for synset in counts:
            (root / 'val' / synset).mkdir(parents=True, exist_ok=True)

        def extract(key):
            member = images[key]
            destination = root / 'val' / labels[key] / f'{key}.JPEG'
            if destination.exists():
                if destination.stat().st_size != member.file_size:
                    raise ValueError(f'Existing image differs; preserved: {destination}')
                return
            temporary = destination.with_suffix('.JPEG.part')
            with archive.open(member) as source, temporary.open('wb') as output:
                shutil.copyfileobj(source, output, length=1024**2)
            if temporary.stat().st_size != member.file_size:
                raise ValueError(f'Truncated image: {temporary}')
            temporary.replace(destination)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(extract, sorted(expected)), 1):
                if i % 5000 == 0:
                    print(f'Validation images ready: {i}/{len(expected)}', flush=True)
    report = validate_validation(root, classes, per_class)
    report['source_archive'] = str(archive_path.resolve())
    report['source_archive_bytes'] = archive_path.stat().st_size
    report['labels'] = 'Official CLS-LOC validation XML object synsets; one class per image'
    return report


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--manifest-dir', type=Path, help='Default: <data-dir>/manifests')
    parser.add_argument('--archive', type=Path, help='Existing imagenet-object-localization-challenge.zip')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--skip-download', action='store_true', help='Validate already prepared val/ folders only')
    parser.add_argument('--dry-run', action='store_true', help='Show plan without reading archives or creating files')
    args = parser.parse_args(arguments)
    if args.workers < 1:
        parser.error('workers must be positive')
    root = args.data_dir.expanduser().resolve()
    output = args.manifest_dir.expanduser().resolve() if args.manifest_dir else root / 'manifests'
    print(f'ImageNet dataset root: {root}')
    print(f'Manifest directory: {output}')
    print('Prepare validation only: 50,000 images / 1,000 classes; no network downloads or training extraction')
    if args.dry_run:
        return 0
    if not args.skip_download and args.archive is None:
        parser.error('Provide an existing --archive, or --skip-download to validate prepared images')
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / '.setup.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = validate_validation(root) if args.skip_download else prepare_validation(args.archive.expanduser().resolve(), root, args.workers)
            output.mkdir(parents=True, exist_ok=True)
            target = output / 'validation.json'
            temporary = target.with_suffix('.json.tmp')
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(target)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, ET.ParseError) as error:
        print(f'ImageNet preparation failed: {error}', file=sys.stderr)
        return 1
    print(f'ImageNet validation ready: {report["samples"]} images; {root / "val"}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
