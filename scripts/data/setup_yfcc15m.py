#!/usr/bin/env python3
"""Download original-caption YFCC15M images and prepare an OpenCLIP training CSV."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import html
import io
from itertools import islice
import json
from pathlib import Path
import random
import re
import sys
import tarfile
import tempfile
from urllib.parse import unquote_plus, urlsplit, urlunsplit
from urllib.request import urlopen

from PIL import Image


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data/yfcc15m"
METADATA_URL = ("https://huggingface.co/datasets/mehdidc/yfcc15m/resolve/"
                "7ef74d0624efc36c16fe3b82aa5438f7c7260706/yfcc15m.csv")
FLICKR_ID = re.compile(r"/(\d+)_[^/]+$")
HTML_TAG = re.compile(r"<[^>]+>")
FIELDS = ("filepath", "title", "photo_id", "source_url", "license_url")


def coco_photo_ids(archive_path):
    filenames = {f"annotations/captions_{split}2017.json" for split in ("train", "val")}
    ids = set()
    with tarfile.open(archive_path, "r|*") as archive:
        for member in archive:
            name = member.name.removeprefix("./")
            if name in filenames:
                images = json.load(archive.extractfile(member))["images"]
                for image in images:
                    match = FLICKR_ID.search(urlsplit(image.get("flickr_url") or "").path)
                    if match:
                        ids.add(match[1])
                filenames.remove(name)
                if not filenames:
                    return ids
    raise ValueError(f"COCO archive is missing annotations: {sorted(filenames)}")


def fetch_metadata(path):
    """Use Hugging Face's revision-aware downloader and resumable local cache."""
    from huggingface_hub import hf_hub_download

    hf_hub_download(repo_id="mehdidc/yfcc15m", repo_type="dataset",
                    revision="7ef74d0624efc36c16fe3b82aa5438f7c7260706", filename="yfcc15m.csv",
                    local_dir=path.parent)


def clean_caption(value):
    return " ".join(HTML_TAG.sub(" ", html.unescape(unquote_plus(value or ""))).split())


def candidates(metadata, excluded, seed, stats):
    # Full CSV parsing preserves quoted multiline descriptions, unlike byte windows.
    csv.field_size_limit(sys.maxsize)
    with metadata.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"photoid", "downloadurl", "title"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing metadata columns: {sorted(required - set(reader.fieldnames or []))}")
        seen = set()
        for row in reader:
            stats["metadata_rows"] += 1
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed metadata at CSV line {reader.line_num}")
            photo_id = row["photoid"]
            if not photo_id.isascii() or not photo_id.isdecimal():
                stats["invalid_ids"] += 1
                continue
            if photo_id in seen or photo_id in excluded:
                stats["duplicate_or_excluded"] += 1
                continue
            seen.add(photo_id)
            texts = [clean_caption(row.get(field)) for field in ("title", "description")]
            texts = [text for text in texts if text]
            caption = random.Random(f"{seed}:{photo_id}").choice(texts) if texts else ""
            if not caption:
                stats["empty_captions"] += 1
                continue
            parts = urlsplit(row["downloadurl"])
            url = urlunsplit(parts._replace(scheme="https")) if parts.hostname and (
                parts.hostname == "staticflickr.com" or parts.hostname.endswith(".staticflickr.com")) else None
            yield (photo_id, caption, url, row.get("pageurl", ""), row.get("licenseurl", ""))


def validate_image(path):
    try:
        with Image.open(path) as image:
            image.load()
            return min(image.size) >= 96
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def ensure_image(candidate, data_dir, skip_download, max_image_size):
    photo_id, caption, url, page, license_url = candidate
    path = data_dir / "images" / f"{photo_id}.jpg"
    if path.is_file() and validate_image(path):
        return {"filepath": str(path), "title": caption, "photo_id": photo_id,
                "source_url": page, "license_url": license_url}
    if skip_download or url is None:
        return None
    try:
        with urlopen(url, timeout=15) as response:
            payload = response.read(5_000_001)
        if len(payload) > 5_000_000:
            return None
        with Image.open(io.BytesIO(payload)) as image:
            if min(image.size) < 96:
                return None
            image.load()
            if max_image_size or image.format != "JPEG":
                image = image.convert("RGB")
                if max_image_size:
                    image.thumbnail((max_image_size, max_image_size), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=85)
                payload = buffer.getvalue()
        temporary = path.with_suffix(".jpg.part")
        temporary.write_bytes(payload)
        temporary.replace(path)
        return {"filepath": str(path), "title": caption, "photo_id": photo_id,
                "source_url": page, "license_url": license_url}
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def prepare(args, metadata, data_dir, output):
    excluded = coco_photo_ids(args.coco_archive) if args.coco_archive else set()
    stats = dict.fromkeys(("metadata_rows", "invalid_ids", "duplicate_or_excluded", "empty_captions",
                          "unavailable_images", "accepted"), 0)
    settings = {"max_image_size": args.max_image_size}
    options_path = data_dir / ".downloads/image-options.json"
    if options_path.is_file() and json.loads(options_path.read_text()) != settings:
        raise ValueError("Image resize settings changed; use a different --data-dir")
    (data_dir / "images").mkdir(parents=True, exist_ok=True)
    options_path.parent.mkdir(parents=True, exist_ok=True)
    options_path.write_text(json.dumps(settings) + "\n")
    output.parent.mkdir(parents=True, exist_ok=True)
    iterator = candidates(metadata, excluded, args.seed, stats)
    fetch = partial(ensure_image, data_dir=data_dir, skip_download=args.skip_download,
                    max_image_size=args.max_image_size)
    with tempfile.TemporaryDirectory(prefix=".yfcc-", dir=output.parent) as temporary, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        staged = Path(temporary) / "train.csv"
        with staged.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            while True:
                # Bound downloaded image buffers and pending requests, including on Python 3.11.
                budget = args.count - stats["accepted"] if args.count else 128
                batch = list(islice(iterator, min(128, budget)))
                if not batch:
                    break
                for row in pool.map(fetch, batch):
                    if row is None:
                        stats["unavailable_images"] += 1
                        continue
                    if args.relative_paths:
                        row["filepath"] = str(Path(row["filepath"]).relative_to(data_dir))
                    writer.writerow(row)
                    stats["accepted"] += 1
                    if stats["accepted"] % 1000 == 0:
                        print(f"Prepared {stats['accepted']:,} image-caption pairs", flush=True)
                if args.count and stats["accepted"] >= args.count:
                    break
        if not stats["accepted"] or (args.count and stats["accepted"] < args.count):
            raise RuntimeError(f"Prepared {stats['accepted']:,} pairs; requested {args.count or 'at least one'}. "
                               "Existing manifest retained; downloaded images can be reused on retry.")
        report = {**stats, "metadata": str(metadata),
                  "metadata_source": METADATA_URL if args.metadata is None else "local file",
                  "caption_source": "original",
                  "seed": args.seed, "max_image_size": args.max_image_size,
                  "count_limit": args.count, "relative_paths": args.relative_paths, "coco_archive": str(args.coco_archive) if args.coco_archive else None}
        staged.replace(output)
        output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Training manifest: {output}", flush=True)


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Dataset root")
    parser.add_argument("--metadata", type=Path, help="Use a local CSV instead of downloading pinned metadata")
    destinations = parser.add_mutually_exclusive_group()
    destinations.add_argument("--manifest-dir", type=Path, metavar="DIRECTORY",
                              help="Manifest directory; defaults to <data-dir>/manifests")
    destinations.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--count", type=int, help="Stop after this many successful pairs; default processes all metadata")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent image download workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--coco-archive", type=Path, help="Optionally exclude COCO Flickr IDs using a COCO tar archive")
    parser.add_argument("--max-image-size", type=int, help="Resize long edge before storage; default keeps original resolution")
    parser.add_argument("--relative-paths", action="store_true",
                        help="Write image paths relative to data-dir for portable archives; train from that directory")
    parser.add_argument("--skip-download", action="store_true", help="Use existing local data without network access")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without network access or file changes")
    args = parser.parse_args(arguments)
    if args.workers < 1 or (args.count is not None and args.count < 1):
        parser.error("workers and count must be positive")
    if args.max_image_size is not None and args.max_image_size < 224:
        parser.error("maximum image size must be at least 224")
    data_dir = args.data_dir.expanduser().resolve()
    metadata = args.metadata.expanduser().resolve() if args.metadata else data_dir / ".downloads/yfcc15m.csv"
    manifest_dir = args.manifest_dir.expanduser().resolve() if args.manifest_dir else data_dir / "manifests"
    output = args.output.expanduser().resolve() if args.output else manifest_dir / "train.csv"
    if output == metadata:
        parser.error("output must not overwrite metadata")
    if args.dry_run:
        print(f"Metadata: {metadata} ({'local input' if args.metadata else METADATA_URL})")
        print(f"Images: {data_dir / 'images'}")
        print(f"Manifest: {output}")
        print(f"Original captions; count: {args.count or 'all available'}")
        return 0
    try:
        if args.metadata is not None or args.skip_download:
            if not metadata.is_file():
                raise FileNotFoundError(f"Metadata is missing: {metadata}")
        else:
            fetch_metadata(metadata)
        prepare(args, metadata, data_dir, output)
    except KeyboardInterrupt:
        print("Interrupted. Cached images remain available for the next run.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        print(f"YFCC setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
