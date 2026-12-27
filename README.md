# Uncertainty estimation with CLIP

Research on image–text and zero-shot uncertainty using independent CLIP models
and Monte Carlo dropout. Training uses **native OpenCLIP**; project code prepares
data, defines held-out splits and evaluates retrieval.

## Current status — 26 December 2026

- **Configured baseline:** `RN50-quickgelu`, trained from scratch on CC12M. Two
  ordinary runs use seeds **42/43**. The intended third model is undecided.
- **Data downloaded:** pinned `pixparse/cc12m-wds`, **2,176 verified TARs**, about
  **1.183 TB**, **10,968,539 publisher-reported image–caption pairs** on Hábrók.
- **Fixed split:** **10,918,130 training pairs** in 2,166 shards; **50,409 held-out
  pairs** in ten shards. Both split and COCO Karpathy manifests are now prepared
  on Hábrók. [Exact holdout](configs/cc12m-holdout.json).
- **Validation:** held-out CC12M contrastive loss and COCO Karpathy all-caption
  retrieval each epoch. COCO test is excluded from training monitoring.
- **Seed 42 finished all 32 epochs** on 25 December at 05:54 CET (final job
  **36102798**, verified 26 December through SFTP). `epoch_32.pt` is saved.
  Seed 43 has not been started by this submission.
- **Epoch-32 COCO validation R@1:** **33.90% / 23.88%**, image→text / text→image.
  [Full training results](docs/assets/cc12m-seed42-results.json).
- **ImageNet at epoch 24:** **32.53% top-1 / 60.59% top-5** on the full 50K set
  with 80 prompts. [Verified report](docs/assets/imagenet-epoch24.json).
  Epoch 32 has not yet been evaluated on ImageNet or the COCO test split.
- **MC dropout is experimental.** Our RN50 modification hurt COCO accuracy;
  neither its full-scale training recipe nor transferable calibration is validated.

## Install

Python **3.11+**, [uv](https://docs.astral.sh/uv/), and a CUDA GPU for training.
Dependencies are locked to OpenCLIP **3.2.0** and PyTorch **2.8.0**.

```bash
uv sync --locked
```

## Prepare the training inputs

Run from the repository root on Hábrók. Reuse the downloaded TARs; do not extract
CC12M images or download the corpus again just to create the split.

```bash
export CLIP_DATA_ROOT="/scratch/$USER/clip/data"
uv run --locked python scripts/data/split_cc12m.py \
  --data-dir "$CLIP_DATA_ROOT/cc12m"
```

The splitter uses the verified catalogue and dataset manifest, keeps the TARs
unchanged, and writes portable train/validation lists to `manifests/split.json`.
It refuses to overwrite a different split. Both model seeds use the same holdout.

Prepare COCO Karpathy validation/test manifests from existing COCO2017 images
and the pinned `annotations/dataset_coco.json`:

```bash
uv run --locked python scripts/data/setup_coco.py \
  --data-dir "$CLIP_DATA_ROOT/coco" --protocol karpathy --skip-download
```

If images or annotations are missing, omit `--skip-download` to fetch them.
`--karpathy-json PATH` can select an existing copy of the pinned annotations.
The preparer maps original Karpathy image IDs to existing COCO2017 files and
preserves all supplied captions. It writes **5K validation / 5K test** JSON
manifests. Its default `custom` protocol retains the historical one-caption CSV
workflow; full CC12M training uses **`--protocol karpathy`**.

If preparing CC12M on a new filesystem, use the reproducible downloader explicitly:

```bash
uv run --locked python scripts/data/setup_cc12m.py --dry-run
# Only when a new dataset copy is needed:
uv run --locked python scripts/data/setup_cc12m.py --data-dir /allocated/path/cc12m --workers 8
```

The downloader pins revision `796118f2eabdb9984f23f7f15d1e74d388612fc6`, resumes
partial transfers and verifies SHA-256 checksums. `--skip-download --verify`
rehashes existing files. Source counts are publisher metadata, not an independent
decode audit. [Storage, sources and format](docs/webdataset.md).

## Train the ordinary baseline

The fixed launcher is [scripts/train_cc12m.sh](scripts/train_cc12m.sh):

| Setting | `cc12m-rn50-baseline-v2` |
| --- | --- |
| Model | RN50-quickgelu; image and text encoders trained from scratch |
| Batch / accumulation | Physical **1,024**, accumulation **1**, one GPU |
| Epochs / workers | **32 / 8** |
| Optimizer | AdamW, LR **5e-4**, weight decay **0.1**, betas **0.9/0.999**, epsilon **1e-8** |
| Schedule | **10,000 update** warmup, cosine decay |
| Precision | CUDA AMP; no added dropout or gradient clipping |
| Validation / checkpoints | Every epoch; checkpoints also retain latest |

This hardware profile targets a **96 GB GPU**. The RTX PRO 6000 benchmark measured
**1,062 pairs/s** and **78.16 GiB reserved** at batch 1,024. The reduced training
split projects to **3.81 compute-days/model**, **7.61 days for two sequential runs**,
excluding queues, evaluation, checkpointing and interruptions. These are short-run
projections, not a completed training result or a convergence guarantee.
[Benchmark evidence](docs/assets/training-benchmark.json).

The seed-42 job above is already submitted. For reproduction or a new seed,
after preparing inputs, submit **one** run from the repository root:

```bash
sbatch scripts/slurm/habrok_train_cc12m.sbatch 42
```

The job requests one RTX PRO 6000, 12 CPUs, 64 GB host RAM and 71 hours. It checks
for the environment and manifests before starting. Set `CLIP_DATA_ROOT`,
`CLIP_COCO_VAL`, `CLIP_LOGS` or `CLIP_PYTHON` to change site paths. The current
seed-42 submission overrides its partition/walltime to `gpumedium` / 23 hours and
uses the existing tested environment; its frozen source is commit `dbbc39b`.

A full run exceeds one job's wall limit. Re-submit after the previous job ends:
it resumes the latest completed epoch under the same run name. **Keep the total
schedule at 32 epochs** across submissions. A partial interrupted epoch is rerun;
native checkpoints do not preserve exact mid-epoch worker/RNG state. Seed **43**
starts the second independent baseline. Never run two jobs against one run name.

For an already allocated GPU, the same recipe can run directly:

```bash
bash scripts/train_cc12m.sh \
  --data-dir "$CLIP_DATA_ROOT/cc12m" \
  --coco-val "$CLIP_DATA_ROOT/coco/manifests/karpathy-val.json" \
  --name cc12m-rn50-v2-s42 --seed 42
```

Only data/run options are accepted; the fixed launcher rejects recipe overrides
and dropout. Use `--resume latest` explicitly for direct-launch resume.

Dataset preparers use `--manifest-dir DIR` for custom manifest destinations.
The YFCC15M downloader is retained for reference; the active training data is CC12M.

## ImageNet zero-shot evaluation

Use the native OpenCLIP evaluator: **50,000 ImageNet-1K validation images**, all
**1,000 classes**, and the original **80 prompt templates**. Each class prototype
is the normalized mean of normalized prompt embeddings. Report top-1/top-5 with
224-pixel deterministic validation preprocessing, without ImageNet fine-tuning.
Class names and all templates were checked against the historical OpenCLIP
reference. This is classification accuracy, separate from COCO retrieval R@1.

Hábrók provides an existing shared CLS-LOC archive. Prepare validation only;
training images are neither downloaded nor extracted:

```bash
uv run --locked python scripts/data/setup_imagenet.py \
  --archive /scratch/public/ImageNet/imagenet-object-localization-challenge.zip \
  --data-dir "$CLIP_DATA_ROOT/imagenet" --workers 4
```

Labels come from the official per-image validation XML annotations. Preparation
requires exactly 1,000 classes × 50 images, verifies complete image IDs, keeps
original image bytes and writes native `val/<WordNet-synset>/` folders.
`--skip-download` validates an already prepared directory; `--dry-run` changes nothing.

Evaluate an immutable checkpoint separately from the active training job:

```bash
sbatch scripts/slurm/habrok_eval_imagenet.sbatch \
  /scratch/$USER/clip/runs/cc12m-rn50-v2-s42/checkpoints/epoch_24.pt \
  imagenet-rn50-s42-e24
```

The job uses **FP32**, batch 128, four workers and any one allocated CUDA GPU.
A small compatibility entry point replaces only native top-k scalar extraction
with `.item()`; OpenCLIP 3.2.0's NumPy conversion fails in the Hábrók environment.
The classifier, preprocessing, data loader and scoring loop remain native.
Set `CLIP_PYTHON` to an existing tested environment and `CLIP_IMAGENET_VAL` for
a different validation root. Native reports are saved under
`/scratch/$USER/clip/evaluations/<name>/checkpoints/results.jsonl`. Epoch 24 is an
interim checkpoint; it must not be presented as the final epoch-32 model.

## What the project adds to OpenCLIP

- `train.py`: manifest inputs and the optional experimental dropout adapter.
- `evaluate.py`: streaming CC12M held-out loss and multi-caption COCO retrieval;
  also evaluates saved ordinary checkpoints independently.
- `splits.py`: fixed, disjoint shard lists; no image duplication or extraction.
- **Native OpenCLIP:** training loop, loss, optimizer, backward, AMP, training logs,
  TensorBoard and checkpoint/resume. There is no custom training diagnostics module.

Validation uses a fixed-order stream and batch size. Reports are written to
`<run>/checkpoints/validation.jsonl` and TensorBoard. Native training logs include
sampled loss, LR, logit scale, throughput and input waiting. The native CLI remains
available through `uv run --locked python -m uncertainty_clip.train --help`.

## Model choice and uncertainty findings

**RN50 is an established CLIP backbone**, released by
[OpenAI](https://github.com/openai/CLIP) and trained on YFCC15M by
[OpenCLIP](https://github.com/mlfoundations/open_clip/blob/v0.2-weights/README.md).
It is a defensible research baseline; this does not establish that it is the best
backbone for our uncertainty method. OpenCLIP's current highlighted releases
include ViT and ConvNeXt families. [Model overview](https://github.com/mlfoundations/open_clip).

`RN50-quickgelu` keeps CLIP's modified ResNet-50 visual encoder and uses QuickGELU
in the text transformer. It matches the original activation convention used by
our reference and timings. It is not a dropout model or a proven improvement over
GELU; modern native PyTorch GELU can be faster. Historical COCO pilots used `RN50`
with GELU, so new architecture comparisons must keep the activation matched.
[Activation notes](https://github.com/mlfoundations/open_clip#pretrained-models).

Our **51-site visual spatial-dropout** pilot on COCO produced:

| Condition | Image→text R@1 | Text→image R@1 |
| --- | ---: | ---: |
| Ordinary RN50 | 11.4% | 10.6% |
| Dropout-trained, deterministic | 5.8% | 5.9% |
| Dropout-trained, MC100 | 6.6% | 7.0% |

These are one-seed results on a **custom 1K-image, one-caption pool**, not the new
Karpathy evaluation or CC12M results. More MC passes did not recover the baseline;
more training data has not been demonstrated to solve the problem.
[Tracked reports](docs/assets/mc-dropout-results.json).

Published [uCLIP](https://proceedings.mlr.press/v286/gomez25a.html) instead uses
MC inference on pretrained ViT CLIP. It gives a more direct transformer precedent,
not a validated dropout-enabled CC12M pretraining recipe. The current launcher
remains RN50; no architecture switch has been made. [MC method and open decisions](docs/mc-dropout.md).

## Verification and research records

```bash
uv run --locked python -m unittest discover -s tests -v
# In an allocated GPU job, check the tiny end-to-end CUDA/AMP path:
CLIP_TEST_DEVICE=cuda uv run --locked python -m unittest discover -s tests -p test_evaluation.py -v
```

**61 local tests passed**, including native TAR training/resume, both validation
paths, matched continuation initialization and MC inference with frozen buffers. Full-corpus duplicate-image checks and CC12M/COCO overlap audits remain open.

| Path | Purpose |
| --- | --- |
| `src/uncertainty_clip/` | Trainer adapter, evaluation, splits and experimental dropout |
| `scripts/data/` | CC12M/COCO preparation; YFCC reference downloader; local ImageNet validation preparation |
| `scripts/slurm/` | Reproducible dataset-preparation and baseline-training jobs |
| `configs/` | Exact held-out shard selection/counts |
| `tests/` | Local fixtures, native integration and CLI checks |
| `data/`, `runs/` | Ignored datasets and experiment outputs; not backed up by Git |

- [Training protocol](docs/training.md): parameter rationale, evaluation, timing and resume.
- [Dataset comparison](docs/dataset-comparison.md): sources, published results and suitability.
- [WebDataset](docs/webdataset.md): TAR storage, loading and hosting findings.
- [MC Dropout](docs/mc-dropout.md): architecture, literature and experimental results.
- [Uncertainty evaluation](docs/uncertainty-evaluation.md): implemented matched feature-dropout pilot, ImageNet MC evaluator, metrics and launch commands.
- [Progress](docs/progress.md): research history, decisions, completed work and blockers.
