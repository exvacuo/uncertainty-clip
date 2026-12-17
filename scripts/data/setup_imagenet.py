"""Placeholder for ImageNet setup; download and preparation are not implemented."""

import argparse
from pathlib import Path


def main(arguments=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[2] / "data" / "imagenet",
                        help="Dataset root (reserved for future setup)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Show plan without network access or file changes")
    args = parser.parse_args(arguments)
    print(f"ImageNet dataset root: {args.data_dir.expanduser().resolve()}")
    print("ImageNet setup is deferred. This placeholder does not download or prepare data.")
    return 0 if args.dry_run else 1


if __name__ == "__main__":
    raise SystemExit(main())
