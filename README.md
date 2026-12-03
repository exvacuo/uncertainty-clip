# Uncertainty estimation with CLIP

Train CLIP models with OpenCLIP's native trainer and study uncertainty across
independent models and stochastic predictions. Project code handles dataset
setup and experiment launching; OpenCLIP supplies models, preprocessing,
tokenization, loss, optimization, evaluation and checkpoints.

The current launcher trains **three zero-dropout ViT-B/32 models**, with seeds
42, 43 and 44. The intended setup of two standard models and one MC-dropout
model is not implemented yet. ImageNet setup is a placeholder.

## Setup

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

This installs the package from `src/` in editable mode. Dependencies are locked;
the training implementation uses OpenCLIP 3.2.0 and PyTorch 2.8.0. Default training
requires CUDA; the tests run on CPU with tiny local fixtures.

## Project structure

```text
src/uncertainty_clip/
  train.py                 Thin entry point for OpenCLIP's native trainer
scripts/
  train_models.py          Sequential three-model launcher
  data/
    setup_coco.py          Download, extract and prepare COCO
    setup_yfcc15m.py        Download images and prepare original-caption YFCC
    setup_imagenet.py       Placeholder only
    README.md              Dataset options, sources and recovery
  slurm/                   Cluster launchers
tests/                    Data setup, packaging and training/resume checks
docs/                     Training guide and research notes
data/                     Local datasets and manifests; gitignored
runs/                     Checkpoints and logs; gitignored
```

Run the commands below from the repository root. Package imports also work
outside it, but relative data and output paths resolve from the working directory.

## Dataset setup

Each supported dataset has one setup command:

```bash
uv run python scripts/data/setup_coco.py
uv run python scripts/data/setup_yfcc15m.py
```

COCO setup downloads the official 2017 images and caption annotations. YFCC setup
uses a pinned metadata snapshot from Hugging Face and downloads available images
from Flickr, retaining original captions and source/license URLs. The metadata
mirror and surviving downloads do not guarantee the complete original 15M subset;
the output report records the actual recovered counts.

```text
data/
  coco/
    images/
    annotations/
    manifests/{train,validation,test}.csv
  yfcc15m/
    images/
    manifests/train.csv
    manifests/train.json
```

Use `--dry-run` to inspect setup without downloading or writing files. Use
`--skip-download` to prepare existing assets without network access. For a small
YFCC pipeline check, add `--count 1000`; this selects a successful prefix, not a
random sample. `--data-dir` changes the dataset root.

Manifests use absolute image paths by default. Regenerate them after moving
assets; moving an old CSV does not fix its paths. See the
[data setup guide](scripts/data/README.md) for all options and cluster usage.

## Training

Train one randomly initialized model on the prepared COCO manifests:

```bash
uv run python -m uncertainty_clip.train --name baseline-42 --seed 42
```

Train all three independent baseline models:

```bash
uv run python scripts/train_models.py --epochs 100
```

The single-model default is three epochs; the ensemble launcher defaults to 100
and resumes each member from its latest checkpoint. Additional arguments are
forwarded to OpenCLIP, including `--model RN50` or `--model ViT-B-16`. No pretrained
weights are requested unless supplied explicitly.

To train on YFCC while using COCO for held-out retrieval evaluation:

```bash
uv run python -m uncertainty_clip.train \
  --train-data data/yfcc15m/manifests/train.csv \
  --val-data data/coco/manifests/validation.csv \
  --name yfcc-baseline-42 --seed 42
```

This is cross-dataset evaluation. Use an appropriate disjoint validation set for
the intended experiment, and exclude overlap before relying on its results.

Defaults include batch size 128, AdamW, learning rate `5e-4`, weight decay `0.2`,
20 optimizer warmup steps, cosine scheduling and CUDA AMP. These are starting
settings, not a validated full-YFCC training recipe. Measure throughput and
memory on the intended GPU before choosing the full experiment budget.

## Evaluation and outputs

The default COCO protocol uses all 118,287 train2017 images for training, and
splits val2017 into 1,000 validation and 4,000 test images with seed 42. Each image
has one fixed caption. This is a custom split, not the Karpathy or all-caption
COCO retrieval benchmark.

OpenCLIP records validation loss and bidirectional retrieval Recall@1, @5 and
@10. It saves epoch checkpoints and `epoch_latest.pt`; choose a checkpoint using
validation before final test evaluation. There is no custom early stopping or
automatic best-checkpoint selection.

Single-model outputs default to `runs/<name>/`; ensemble outputs go to
`runs/openclip-suite/baseline-<seed>/`. Resume a single run with `--resume latest`
and the same run name/settings. Checkpoints from the older custom or Hugging Face
training implementations require their corresponding code.

See the [training guide](docs/training.md) for detailed commands and TensorBoard.

## Uncertainty work remaining

MC dropout requires training the third model with a specified dropout placement
and rate, then running repeated inference with dropout active and gradients off.
Repeated prediction and ensemble aggregation are not implemented. For RN50,
BatchNorm must remain in evaluation mode during stochastic inference. Patch
dropout and attention/feature dropout are different experiment choices.

## Verification

```bash
uv run python -m unittest discover -s tests -v
```

Tests exercise dataset setup with local fixtures, cached reruns, failure
preservation, package imports, and real OpenCLIP training, validation and resume.
They do not download full datasets or establish GPU throughput or convergence.

Training reference: [OpenCLIP 3.2.0](https://github.com/mlfoundations/open_clip/tree/v3.2.0).
