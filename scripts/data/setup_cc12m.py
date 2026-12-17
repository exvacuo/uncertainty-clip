#!/usr/bin/env python3
"""Download a pinned CC12M release as native WebDataset TARs; never extract images."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.request import urlopen


REPO = "pixparse/cc12m-wds"
REVISION = "796118f2eabdb9984f23f7f15d1e74d388612fc6"
SHARD_COUNT = 2176
SAMPLE_COUNT = 10968539
TOTAL_BYTES = 1182794567680
SOURCE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "cc12m"


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_url_json(url):
    with urlopen(url, timeout=60) as response:
        return json.load(response)


def validate_catalog(catalog):
    if (catalog["repo"], catalog["revision"]) != (REPO, REVISION):
        raise ValueError("Source catalogue does not match the pinned CC12M release")
    rows = catalog["shards"]
    expected = [f"cc12m-train-{i:04d}.tar" for i in range(SHARD_COUNT)]
    if [row["name"] for row in rows] != expected:
        raise ValueError("Source catalogue has missing, duplicated or unexpected shards")
    for row in rows:
        if (not re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
                or not isinstance(row["bytes"], int) or row["bytes"] <= 0
                or not isinstance(row["samples"], int) or row["samples"] <= 0):
            raise ValueError("Invalid source checksum, size or sample count")
    if (sum(row["bytes"] for row in rows), sum(row["samples"] for row in rows)) != (TOTAL_BYTES, SAMPLE_COUNT):
        raise ValueError("Source totals differ from the audited pinned release")
    return catalog


def load_catalog(root, offline=False):
    path = root / "source.json"
    if path.exists():
        return validate_catalog(json.loads(path.read_text()))
    if offline:
        raise FileNotFoundError("Offline verification needs an existing source.json")
    api = f"https://huggingface.co/api/datasets/{REPO}/revision/{REVISION}?blobs=true"
    metadata = read_url_json(api)
    if metadata["sha"] != REVISION:
        raise ValueError("Repository API returned an unexpected revision")
    info = read_url_json(f"{SOURCE}/_info.json")["splits"]["train"]
    if len(info["filenames"]) != len(info["shard_lengths"]):
        raise ValueError("Publisher shard counts are inconsistent")
    counts = dict(zip(info["filenames"], info["shard_lengths"]))
    if len(counts) != SHARD_COUNT or info["num_samples"] != SAMPLE_COUNT:
        raise ValueError("Unexpected publisher sample metadata")
    rows = sorted([
        {"name": row["rfilename"], "bytes": row["size"],
         "sha256": row["lfs"]["sha256"], "samples": counts[row["rfilename"]]}
        for row in metadata["siblings"] if row["rfilename"].endswith(".tar")
    ], key=lambda row: row["name"])
    catalog = validate_catalog({"repo": REPO, "revision": REVISION, "shards": rows})
    write_json(path, catalog)
    return catalog


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def receipt(path, row):
    stat = path.stat()
    return {"sha256": row["sha256"], "bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns}


def prepare_shard(row, root, *, verify=False, offline=False, reserve=0):
    path = root / row["name"]
    marker = path.with_suffix(".verified.json")
    if path.is_symlink() or marker.is_symlink():
        raise ValueError(f"Refusing a symlink dataset destination: {path}")
    if path.exists():
        if path.stat().st_size != row["bytes"]:
            raise ValueError(f"Existing shard has the wrong size; preserved for inspection: {path}")
        if not verify and marker.exists():
            saved = json.loads(marker.read_text())
            if saved == receipt(path, row):
                return
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Existing shard failed SHA256; preserved for inspection: {path}")
    else:
        if offline:
            raise FileNotFoundError(f"Missing shard in offline mode: {path}")
        partial = path.with_suffix(".tar.part")
        if partial.is_symlink():
            raise ValueError(f"Refusing a symlink partial download: {partial}")
        size = partial.stat().st_size if partial.exists() else 0
        if size > row["bytes"]:
            raise ValueError(f"Oversized partial download; preserved for inspection: {partial}")
        if shutil.disk_usage(root).free < row["bytes"] - size + reserve:
            raise RuntimeError("Not enough disk space for the next shard and free-space reserve")
        if size < row["bytes"]:
            print(f"Downloading {row['name']} ({row['bytes']:,} bytes)", flush=True)
            subprocess.run([
                "curl", "--fail", "--location", "--retry", "5",
                "--retry-delay", "3", "--connect-timeout", "30",
                "--speed-time", "120", "--speed-limit", "1024",
                "--continue-at", "-", "--output", str(partial),
                f"{SOURCE}/{row['name']}",
            ], check=True)
        if partial.stat().st_size != row["bytes"] or sha256(partial) != row["sha256"]:
            raise ValueError(f"Download failed size/SHA256 verification; partial preserved: {partial}")
        partial.replace(path)
    write_json(marker, receipt(path, row))


def prepare(root, indices, *, workers=4, verify=False, offline=False, reserve=0, manifest_dir=None):
    catalog = load_catalog(root, offline=offline)
    rows = [catalog["shards"][i] for i in indices]
    remaining = 0
    for row in rows:
        path = root / row["name"]
        partial = path.with_suffix(".tar.part")
        if not path.exists():
            remaining += max(0, row["bytes"] - (partial.stat().st_size if partial.exists() else 0))
    if not offline and shutil.disk_usage(root).free < remaining + reserve:
        raise RuntimeError(f"Insufficient free disk: {remaining:,} download bytes plus {reserve:,} reserve required")
    if remaining and not offline and not shutil.which("curl"):
        raise RuntimeError("curl is required for resumable shard downloads")

    def run(row):
        prepare_shard(row, root, verify=verify, offline=offline, reserve=reserve)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run, row) for row in rows]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            # At most the in-flight workers finish; do not download the rest after failure.
            raise
    # Publish training inputs only after every selected shard has been verified.
    names = [row["name"] for row in rows]
    train_data = "::".join(str(root / name) for name in names)
    if indices == list(range(indices[0], indices[-1] + 1)):
        train_data = str(root / f"cc12m-train-{{{indices[0]:04d}..{indices[-1]:04d}}}.tar")
    result = {"repo": REPO, "revision": REVISION,
              "complete_release": len(rows) == SHARD_COUNT,
              "shards": names, "samples": sum(row["samples"] for row in rows),
              "bytes": sum(row["bytes"] for row in rows),
              "openclip_args": ["--dataset-type", "webdataset", "--train-data", train_data,
                                "--train-num-samples", str(sum(row["samples"] for row in rows))],
              "sample_count_basis": "Publisher shard lengths; byte integrity verified, samples not recounted"}
    output = manifest_dir if manifest_dir is not None else root / "manifests"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "dataset.json", result)
    print(f"CC12M ready: {len(rows)} TARs, {result['samples']:,} reported pairs; {output / 'dataset.json'}")
    return result


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Dataset root")
    parser.add_argument("--manifest-dir", type=Path, metavar="DIRECTORY",
                        help="Manifest directory; defaults to <data-dir>/manifests")
    parser.add_argument("--shards", type=int, nargs="+", help="Zero-based shard indices (default: all 2176)")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent download workers")
    parser.add_argument("--min-free-gb", type=float, default=50, help="Free disk reserve in decimal GB")
    parser.add_argument("--verify", action="store_true", help="Rehash even previously verified TARs")
    parser.add_argument("--skip-download", action="store_true", help="Use existing local data without network access")
    parser.add_argument("--dry-run", action="store_true", help="Show plan without network access or file changes")
    args = parser.parse_args(arguments)
    indices = sorted(args.shards if args.shards is not None else range(SHARD_COUNT))
    if (not indices or len(set(indices)) != len(indices) or indices[0] < 0 or indices[-1] >= SHARD_COUNT
            or args.workers < 1 or not 0 <= args.min_free_gb < float("inf")):
        parser.error("Use unique shard indices 0..2175, positive workers and a finite nonnegative disk reserve")
    root = args.data_dir.expanduser().resolve()
    output = args.manifest_dir.expanduser().resolve() if args.manifest_dir else root / "manifests"
    # OpenCLIP expands brace/:: expressions in paths; reject ambiguous destinations.
    if any(token in str(root) for token in ("{", "}", "::")):
        parser.error("Dataset path cannot contain braces or ::")
    print(f"CC12M source: {REPO}@{REVISION}\nDataset root: {root}\nManifest directory: {output}\nSelected TARs: {len(indices)} / {SHARD_COUNT}")
    if args.dry_run:
        print(f"Full release: {SAMPLE_COUNT:,} pairs, {TOTAL_BYTES:,} bytes; no extraction or image conversion")
        return 0
    try:
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".setup.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Another CC12M setup process is using this directory") from None
            prepare(root, indices, workers=args.workers, verify=args.verify,
                    offline=args.skip_download, reserve=int(args.min_free_gb * 1_000_000_000),
                    manifest_dir=output)
    except KeyboardInterrupt:
        print("Interrupted. Rerun the same command to resume.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        print(f"CC12M setup failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
