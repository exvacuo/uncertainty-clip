"""Native OpenCLIP ImageNet evaluation with NumPy-compatible scalar extraction."""

import sys
from unittest.mock import patch

import open_clip_train.main as native
from open_clip_train import zero_shot


def accuracy(output, target, topk=(1,)):
    """Native top-k hit counts; .item() avoids float(one-element NumPy array)."""
    predictions = output.topk(max(topk), dim=1).indices.T
    correct = predictions.eq(target.reshape(1, -1))
    return [float(correct[:k].sum().item()) for k in topk]


def main(argv=None):
    with patch.object(zero_shot, 'accuracy', accuracy):
        return native.main(sys.argv[1:] if argv is None else argv)


if __name__ == '__main__':
    raise SystemExit(main())
