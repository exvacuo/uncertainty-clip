"""Placeholder for ImageNet setup; download and preparation are not implemented."""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print("ImageNet setup is deferred. This placeholder does not download or prepare data.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
