# Uncertainty estimation with CLIP

Study uncertainty in RN50 CLIP using independent models and Monte Carlo dropout.
OpenCLIP supplies the native model, preprocessing, contrastive loss, optimizer
and training loop. Project code handles dataset preparation and a small dropout
adapter. The research goal is uncertainty estimation; large-scale pretraining
supports that goal.

## Current state — 19 December 2026

- **Target:** three RN50 models; two ordinary seeds (42/43) are fixed. The third
  model remains undecided; the current dropout recipe is not selected for production.
- **Data direction:** CC12M alone, stored locally as WebDataset TAR shards on Hábrók.
  SSH access is restored. The scratch filesystem reports **2.5 T**; the user
  reports a one-million-file allowance. CC12M preparation completed successfully
  as job **35869091**: all 2,176 TARs verified and the final manifest is ready.
- **Completed:** COCO baseline/dropout comparisons, 20-/100-pass MC evaluation,
  compression sensitivity tests, hosted-streaming checks and workstation benchmarks.
- **Result:** the current dropout recipe substantially reduces COCO retrieval
  accuracy. It is experimental and needs a controlled follow-up before full training.
- **Not completed:** full CC12M/YFCC pretraining, a validated final dropout recipe,
  RN50 ensemble aggregation, or transferable uncertainty calibration.
- **Training:** one run per invocation through `python -m uncertainty_clip.train`.
  The automatic three-baseline launcher has been removed; the final dropout
  architecture remains under evaluation.

## Research documents

| Document | What it answers |
| --- | --- |
| [Dataset comparison](docs/dataset-comparison.md) | Why CC12M; published RN50 results; storage, recipes and measured compute projections |
| [WebDataset](docs/webdataset.md) | Verified hosted image sources; shards, shuffle buffers and batches; local loading on Hábrók |
| [Training audit](docs/training.md) | Fixed baseline recipe, parameter review, data compatibility and measured training estimates |
| [MC Dropout](docs/mc-dropout.md) | Theory, published precedents, our exact architecture, results and unresolved causes of degradation |
| [Project progress](docs/progress.md) | Completed work, findings, decisions, blockers and next steps |

## Setup and layout

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
```

Dependencies include OpenCLIP 3.2.0 and PyTorch 2.8.0. The package is installed
from `src/` in editable mode. Default training uses CUDA; tests use small CPU fixtures.

```text
src/uncertainty_clip/     Native trainer adapter, RN50 dropout, image preparation helpers
scripts/data/            CC12M/COCO/YFCC preparation; ImageNet placeholder
tests/                  Dataset, packaging, dropout and training/resume checks
docs/                   Research documents and supporting figures
data/                   Local datasets and manifests (gitignored)
runs/                   Experimental evidence and checkpoints (gitignored)
```

## Existing entry points

Inspect dataset preparation without downloads:

```bash
uv run python scripts/data/setup_coco.py --dry-run
uv run python scripts/data/setup_yfcc15m.py --dry-run
uv run python scripts/data/setup_cc12m.py --dry-run
```

COCO, YFCC and CC12M share these options:

| Flag | Meaning |
| --- | --- |
| `--data-dir PATH` | Dataset root; default `<repository>/data/<dataset>` |
| `--manifest-dir PATH` | Generated manifests; default `<data-dir>/manifests` |
| `--workers N` | Download/preparation concurrency; default 4 |
| `--skip-download` | Use existing local data without network access |
| `--dry-run` | Show the plan without network access or file changes |

Dataset-specific flags remain separate: COCO `--split train/validation/all`,
YFCC `--count`, CC12M `--shards` and `--verify`. Legacy `--output` remains accepted
for COCO/YFCC, but new commands use `--manifest-dir` consistently as a directory.
ImageNet remains a placeholder with `--data-dir` and `--dry-run` only.

CC12M setup downloads the pinned pixparse release directly as TAR shards, with
resumable transfers and SHA-256 verification. It keeps images/captions packed
and unchanged. Choose the destination explicitly before running a download:

```bash
uv run python scripts/data/setup_cc12m.py --data-dir /allocated/path/cc12m --workers 8
```

Use `--shards 0 1` for a selected subset, `--workers 4` for download concurrency,
and `--skip-download --verify` to rehash existing files offline. `source.json`
records pinned checksums/counts; `manifests/dataset.json` records the verified selection
and native OpenCLIP arguments. Subset counts come from publisher metadata.
Completed downloads resume without rehashing unless `--verify` is given; changed
files are rechecked. The command keeps a 50 GB free-disk reserve by default;
check your user quota as well as filesystem space. A failed transfer preserves
partial files and does not publish an incomplete training manifest.

COCO setup downloads official images/annotations and writes CSV manifests. The
older YFCC command recovers loose images from Flickr URLs; it is **not the planned
CC12M shard workflow**. The earlier YFCC ZIP/compression experiment is no longer
an active setup command; compression was not validated through matched training.
ImageNet preparation remains a placeholder.

Run one model with explicit dataset inputs and native OpenCLIP options:

```bash
uv run python -m uncertainty_clip.train \
  --train-data data/coco/manifests/train.csv \
  --val-data data/coco/manifests/validation.csv \
  --name rn50-baseline-42 --seed 42 --epochs 1 --batch-size 128
```

This is a one-epoch example, not the final CC12M recipe. For prepared CC12M,
`manifests/dataset.json` contains the exact native WebDataset input arguments.

For prepared CC12M, one dataset directory supplies the native TAR paths/count:

```bash
bash scripts/train_cc12m.sh \
  --data-dir /scratch/s5840767/clip/data/cc12m \
  --coco-val /scratch/s5840767/clip/data/coco/manifests/karpathy-val.json \
  --name cc12m-rn50-v2-s42 --seed 42
```

Recipe **cc12m-rn50-baseline-v2** fixes RN50-quickgelu, physical batch **1,024**,
accumulation **1**, eight workers, **32 epochs**, AdamW LR **5e-4**, weight decay
**0.1**, **10,000** warmup updates and cosine decay, with CUDA AMP. It targets a
**96 GB GPU**; it is not a recipe for a 24 GB card. The launcher accepts only
required data/validation/name plus seed (42/43), logs and resume options.
It rejects dropout and recipe overrides. This is a fixed experiment rather than
a demonstrated optimum. [Protocol, evidence and Slurm/resume instructions](docs/training.md).
Before full training, run `scripts/data/split_cc12m.py` on the prepared dataset
and `scripts/data/setup_coco.py --protocol karpathy` (use `--skip-download` and
`--karpathy-json` for existing local data). [Preparation commands](docs/training.md).
The fixed CC12M holdout has **50,409 pairs**; training retains **10,918,130**.
Every epoch reports held-out loss and COCO Karpathy all-caption retrieval.
Training, backward, optimizer, AMP handling and training logs stay native OpenCLIP.

The adapter accepts native OpenCLIP arguments. `--mc-dropout 0.1` enables the
current experimental visual dropout recipe, trained from scratch on a single
GPU/process. It is not a recommendation to launch full pretraining.

Project defaults are only **RN50**, logs under `runs/`, and the CSV column/separator
conventions. All training settings use native OpenCLIP defaults unless explicitly
passed: choose epochs, batch, optimizer, warmup and schedule for the experiment.
Resume is explicit with `--resume latest`; no dataset is selected automatically.
MC runs require `--name` so their dropout recipe can be saved and checked.
Use `uv run python -m uncertainty_clip.train --help` for native training options.

COCO setup retains the old custom CSV protocol by default for historical pilots.
Production v2 uses `--protocol karpathy`: 5K validation / 5K test images, all
captions, resolved against existing COCO2017 files. Test is excluded from training
monitoring. Historical MC results retain their original custom evaluation protocol.

## Hábrók dataset preparation

From the repository root, submit the reproducible CPU-only download job:

```bash
sbatch scripts/slurm/habrok_prepare_cc12m.sbatch
```

It runs the same CC12M command with eight workers, writes to
`/scratch/$USER/clip/data/cc12m`, and requests four CPUs, 4 GB RAM and a 12-hour
limit. Set `CLIP_DATA_ROOT` to change the parent dataset directory. No GPU or
model training is requested. Re-running resumes verified/partial downloads.

The 17 December submission is job **35869091**; its exact script snapshots and
hashes are retained on Hábrók under `clip/jobs/cc12m-20261217/`. Logs are under
`clip/records/cc12m-download-20261217/`. Obsolete YFCC subset archives/probe data
were removed before submission; COCO was retained for evaluation.

## Measured training feasibility

The reserved Hábrók RTX PRO 6000 benchmark passed all eight ordinary/dropout
conditions on real local CC12M. Selected physical batch 1,024 measured **1,062.2
pairs/s**, **78.16 GiB reserved**, projecting to approximately **3.81 compute-days per baseline**
or **7.61 days for two sequential runs** after excluding the new holdout. Queue, validation, checkpointing and
interruptions add time. Input wait was below 1%; the local TAR pipeline kept up.
The dropout case reserved 94.1 GiB and remains experimental. Full pretraining
has not started. [Tracked evidence and limitations](docs/training.md).

## Verification and preserved evidence

```bash
uv run python -m unittest discover -s tests -v
```

Obsolete pilot drivers and legacy Slurm launchers were removed on 12 December.
Their exact pre-cleanup code, tests and documentation are preserved locally in
`runs/research-archive-20261212/`, with hashes and a tracked-change patch.
Original reports/checkpoints remain in their existing `runs/` directories.
These ignored artifacts are local evidence, **not a published backup**. Compact
[training measurements](docs/assets/training-benchmark.json) and
[RN50 dropout results](docs/assets/mc-dropout-results.json) are tracked for review.

Training reference: [OpenCLIP 3.2.0](https://github.com/mlfoundations/open_clip/tree/v3.2.0).
