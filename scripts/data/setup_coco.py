#!/usr/bin/env python3
"""Download COCO 2017 and prepare reproducible image-caption manifests."""

import argparse
from collections import defaultdict
import csv
import json
import random
import tempfile
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "coco"
BASE_URL = "http://images.cocodataset.org"
CAPTIONS = (
    "annotations/captions_train2017.json",
    "annotations/captions_val2017.json",
)


def prepare_archive(url, data_dir, split=None, keep_archives=False):
    """Resume download, extract required files, then mark completion."""
    cache = data_dir / ".downloads"
    archive = cache / url.rsplit("/", 1)[1]
    marker = archive.with_suffix(".done")
    destination = data_dir / "images" if split else data_dir
    required = (
        [destination / f"{split}2017"]
        if split
        else [data_dir / name for name in CAPTIONS]
    )
    if marker.is_file() and all(path.exists() for path in required):
        print(f"Already extracted: {archive.name}", flush=True)
        return

    cache.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        print(f"Downloading {url}\n  to {partial}", flush=True)
        subprocess.run(
            [
                "curl", "--fail", "--location", "--retry", "5",
                "--retry-delay", "3", "--connect-timeout", "30",
                "--continue-at", "-", "--output", str(partial), url,
            ],
            check=True,
        )
        partial.replace(archive)

    print(f"Extracting {archive.name} to {destination}", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        if split:
            members = zipped.infolist()
            prefix = f"{split}2017/"
            if not members or any(not item.filename.startswith(prefix) for item in members):
                raise ValueError(f"Unexpected image archive layout: {archive}")
        else:
            members = [zipped.getinfo(name) for name in CAPTIONS]

        # Validate all paths before extracting. zipfile checks CRCs as files are read.
        for item in members:
            target = (destination / item.filename).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError(f"Archive path escapes destination: {item.filename}")
        for item in members:
            zipped.extract(item, destination)

    if not all(path.exists() for path in required):
        raise ValueError(f"Expected dataset files missing after extracting {archive}")
    marker.write_text(f"Extracted from {url}\n", encoding="utf-8")
    if not keep_archives:
        archive.unlink()


def prepare_manifests(data_dir, output, validation_size=1000,
                      sources=("train", "val"), extra_train_csv=None):
    """Prepare selected splits without network access; retain old CSVs on failure."""
    output.mkdir(parents=True, exist_ok=True)
    counts = {}
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as temporary:
        staging = Path(temporary)
        for source in sources:
            annotations = data_dir / "annotations" / f"captions_{source}2017.json"
            data = json.loads(annotations.read_text())
            images = sorted(data["images"], key=lambda image: image["id"])
            captions = defaultdict(list)
            for caption in sorted(data["annotations"], key=lambda caption: caption["id"]):
                captions[caption["image_id"]].append(caption["caption"])

            if source == "train":
                splits = {"train": images}  # Use every training image.
            else:
                if not 1 <= validation_size < len(images):
                    raise ValueError("Leave images for both validation and test")
                random.Random(42).shuffle(images)
                splits = {"validation": images[:validation_size],
                          "test": images[validation_size:]}

            for split, selected in splits.items():
                count = len(selected)
                with (staging / f"{split}.csv").open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(["filepath", "title"])
                    for image in sorted(selected, key=lambda image: image["id"]):
                        path = data_dir / "images" / f"{source}2017" / image["file_name"]
                        if not path.is_file():
                            raise FileNotFoundError(path)
                        # One fixed caption per image avoids repeated images in a training batch.
                        if not captions[image["id"]]:
                            raise ValueError(f"Missing caption for COCO image {image['id']}")
                        caption = random.Random(f"42:0:{image['id']}").choice(captions[image["id"]])
                        writer.writerow([str(path.resolve()), caption])
                    if split == "train" and extra_train_csv:
                        with extra_train_csv.open(newline="", encoding="utf-8") as extra:
                            for row in csv.DictReader(extra):
                                path = extra_train_csv.parent / row["filepath"]
                                if not path.is_file():
                                    raise FileNotFoundError(path)
                                writer.writerow([str(path.resolve()), row["title"]])
                                count += 1
                counts[split] = count
        for split in counts:
            (staging / f"{split}.csv").replace(output / f"{split}.csv")
    (output / "calibration.csv").unlink(missing_ok=True)
    for split, count in counts.items():
        print(f"Saved {count} images to {output / f'{split}.csv'}", flush=True)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="COCO root (default: <repository>/data/coco)")
    parser.add_argument("--output", type=Path,
                        help="Manifest directory (default: <data-dir>/manifests)")
    parser.add_argument("--split", choices=("train", "val", "all"), default="all",
                        help="Source split to set up; val produces validation.csv and test.csv")
    parser.add_argument("--validation-size", type=int, default=1000)
    parser.add_argument("--extra-train-csv", type=Path,
                        help="Append pairs with paths relative to this manifest; use a separate --output for mixed data")
    parser.add_argument("--skip-download", action="store_true",
                        help="Prepare from existing images/annotations without network access")
    parser.add_argument("--keep-archives", action="store_true",
                        help="Keep successfully extracted ZIPs")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print downloads and manifest destinations without changing files")
    args = parser.parse_args(arguments)
    if args.validation_size < 1:
        parser.error("validation size must be positive")
    if args.extra_train_csv and args.split == "val":
        parser.error("--extra-train-csv requires --split train or all")
    data_dir = args.data_dir.expanduser().resolve()
    output = args.output.expanduser().resolve() if args.output else data_dir / "manifests"
    sources = ("train", "val") if args.split == "all" else (args.split,)
    downloads = [
        (f"{BASE_URL}/annotations/annotations_trainval2017.zip", None),
        *((f"{BASE_URL}/zips/{split}2017.zip", split) for split in sources),
    ]
    splits = (["train"] if "train" in sources else []) + (["validation", "test"] if "val" in sources else [])
    print(f"COCO dataset root: {data_dir}", flush=True)
    if args.dry_run:
        if not args.skip_download:
            for url, split in downloads:
                target = data_dir / "images" / f"{split}2017" if split else data_dir / "annotations"
                print(f"Download {url}\n  -> {target}")
        for split in splits:
            print(f"Prepare {split} -> {output / f'{split}.csv'}")
        return 0
    if not args.skip_download and shutil.which("curl") is None:
        parser.error("curl is required for downloading; use --skip-download for existing data")
    try:
        if not args.skip_download:
            for url, split in downloads:
                prepare_archive(url, data_dir, split, args.keep_archives)
        prepare_manifests(data_dir, output, args.validation_size, sources,
                          args.extra_train_csv.expanduser().resolve() if args.extra_train_csv else None)
    except KeyboardInterrupt:
        print("\nInterrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, subprocess.CalledProcessError) as error:
        print(f"COCO setup failed: {error}", file=sys.stderr)
        print("Downloaded assets and existing manifests were retained. See scripts/data/README.md for recovery.", file=sys.stderr)
        return 1
    print(f"COCO ready; manifests in {output}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
