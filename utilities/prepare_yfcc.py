"""Download a reproducible YFCC15M sample as image-caption pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
import hashlib
import html
import io
import json
from pathlib import Path
import random
import re
import tarfile
from urllib.parse import unquote_plus, urlsplit, urlunsplit
from urllib.request import Request, urlopen

from PIL import Image


METADATA_URL = ("https://huggingface.co/datasets/mehdidc/yfcc15m/resolve/"
                "7ef74d0624efc36c16fe3b82aa5438f7c7260706/yfcc15m.csv")
METADATA_SIZE = 9_976_506_589
RANGE_SIZE = 16 * 1024 * 1024
FLICKR_ID = re.compile(r"/(\d+)_[^/]+$")
HTML_TAG = re.compile(r"<[^>]+>")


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


def read_range(start, length):
    request = Request(METADATA_URL, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urlopen(request, timeout=60) as response:
        if response.status != 206:
            raise ValueError("YFCC metadata server did not honor the byte range")
        return response.read().decode("utf-8", errors="replace").splitlines()


def candidates(excluded, seed, range_count):
    header = next(csv.reader(read_range(0, 4096)[:1]))
    rng = random.Random(seed)
    rows = []
    for index in range(range_count):
        # Take one window from each equally sized segment of the pinned CSV.
        start = rng.randrange(index * METADATA_SIZE // range_count,
                              (index + 1) * METADATA_SIZE // range_count - RANGE_SIZE)
        for row in csv.reader(read_range(start, RANGE_SIZE)[1:-1]):
            if len(row) != len(header):
                continue
            entry = dict(zip(header, row))
            photo_id = entry["photoid"]
            if not photo_id.isascii() or not photo_id.isdecimal() or photo_id in excluded:
                continue
            url = urlsplit(entry["downloadurl"])
            if not url.hostname or not url.hostname.endswith(".staticflickr.com"):
                continue
            caption = " ".join(
                HTML_TAG.sub(" ", html.unescape(unquote_plus(entry[field])))
                for field in ("title", "description")
            )
            caption = " ".join(caption.split())[:800]
            if len(caption.split()) < 3:
                continue
            excluded.add(photo_id)
            rows.append((photo_id, caption, urlunsplit(url._replace(scheme="https")),
                         entry["pageurl"], entry["licenseurl"]))
    rng.shuffle(rows)
    return rows


def download(candidate, max_size=None):
    try:
        with urlopen(candidate[2], timeout=10) as response:
            if response.headers.get_content_type() != "image/jpeg":
                return None
            payload = response.read(5_000_001)
        if len(payload) > 5_000_000:
            return None
        with Image.open(io.BytesIO(payload)) as image:
            if min(image.size) < 96:
                return None
            image.load()
            if max_size:
                image = image.convert("RGB")
                image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                output = io.BytesIO()
                image.save(output, format="JPEG", quality=85)
                payload = output.getvalue()
        return payload
    except (OSError, ValueError, Image.DecompressionBombError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--metadata-ranges", type=int, default=12)
    parser.add_argument("--max-image-size", type=int, help="Resize long edge to this size before storing")
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or not 1 <= args.metadata_ranges <= 100:
        parser.error("count and workers must be positive; use 1–100 metadata ranges")
    if args.max_image_size is not None and args.max_image_size < 224:
        parser.error("maximum image size must be at least 224")

    rows = candidates(coco_photo_ids(args.coco_archive), args.seed, args.metadata_ranges)
    print(f"Selected {len(rows):,} candidate photos", flush=True)
    images = args.output / "images"
    images.mkdir(parents=True, exist_ok=True)
    hashes = set()
    accepted = 0
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream, \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        writer = csv.writer(stream)
        writer.writerow(["filepath", "title", "photo_id", "source_url", "license_url"])
        for offset in range(0, len(rows), 256):
            batch = rows[offset:offset + 256]
            fetch = partial(download, max_size=args.max_image_size)
            for (photo_id, caption, _, page, license_url), payload in zip(batch, pool.map(fetch, batch)):
                if payload is None:
                    continue
                digest = hashlib.sha256(payload).digest()
                if digest in hashes:
                    continue
                hashes.add(digest)
                path = images / f"{photo_id}.jpg"
                path.write_bytes(payload)
                writer.writerow([str(path.relative_to(args.output)), caption, photo_id, page, license_url])
                accepted += 1
                if accepted % 1000 == 0:
                    print(f"Downloaded {accepted:,}/{args.count:,} pairs", flush=True)
                if accepted == args.count:
                    return
    raise RuntimeError(f"Downloaded {accepted:,} of {args.count:,} requested pairs")


if __name__ == "__main__":
    main()
