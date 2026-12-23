# Fixed CC12M baseline recipe

Updated **19 December 2026** as `cc12m-rn50-baseline-v2` against OpenCLIP
3.2.0 and PyTorch 2.8.0. This fixes a reproducible experiment, not a proven
CC12M optimum or convergence guarantee. **Seed 42 started on 19 December; 24
epochs were saved at the 23 December check.** The active run uses frozen source
`dbbc39b`; separate ImageNet evaluation does not modify that training job.

Two ordinary RN50 models, seeds **42 and 43**, are confirmed. The third model
remains undecided: the current MC Dropout variant is not selected for production.
See [dropout evidence and proposed ablation](mc-dropout.md).

v2 adds a fixed CC12M holdout and all-caption Karpathy evaluation. It supersedes
v1's custom COCO-only validation; do not resume v1 runs with v2 settings.

## Prepare inputs (no training)

```bash
uv sync --locked
uv run --locked python scripts/data/split_cc12m.py \
  --data-dir /scratch/s5840767/clip/data/cc12m
# Use existing COCO2017 images; provide the pinned Karpathy annotations locally:
uv run --locked python scripts/data/setup_coco.py \
  --data-dir /scratch/s5840767/clip/data/coco --protocol karpathy \
  --skip-download --karpathy-json /path/to/dataset_coco.json
```

The splitter reads the verified `source.json` and `manifests/dataset.json`, writes
`manifests/split.json`, and refuses to replace a different split. It does not
extract, copy or download images. Seed 42 selects ten whole validation shards;
[their exact IDs/counts/checksums are tracked](../configs/cc12m-holdout.json).
Training shard order is sorted before native shuffling. Both model seeds use
the same held-out split. Shard separation does not prove image deduplication.

Karpathy source: [original annotation archive](https://cs.stanford.edu/people/karpathy/deepimagesent/caption_datasets.zip),
member `dataset_coco.json`, SHA-256
`2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d`.
With downloads enabled, `setup_coco.py --protocol karpathy` downloads that metadata
and missing official COCO2017 image archives. `--skip-download` requires existing
images/annotations. Image IDs map the COCO2014-derived split onto COCO2017 image
files, avoiding a second image copy. All val/test files must exist before manifests
are published. Existing custom CSV files are preserved as historical protocol.

## Run the fixed recipe

```bash
bash scripts/train_cc12m.sh \
  --data-dir /scratch/s5840767/clip/data/cc12m \
  --coco-val /scratch/s5840767/clip/data/coco/manifests/karpathy-val.json \
  --name cc12m-rn50-v2-s42 --seed 42
```

[The launcher](../scripts/train_cc12m.sh) accepts only data/run options:
`--data-dir`, `--coco-val`, `--name`, `--seed` (42/43), `--logs`, `--resume`.
The first three are required. Recipe overrides and dropout are rejected; changing
an architectural or optimization setting defines a new experiment. Use the native
`python -m uncertainty_clip.train` interface for separate research experiments.

| Setting | Fixed v2 value |
| --- | --- |
| Model | RN50-quickgelu, both encoders trained from scratch |
| Hardware profile | One 96 GB CUDA GPU; measured RTX PRO 6000 Blackwell Server Edition |
| Physical / contrastive batch | 1,024 / 1,024; accumulation 1 |
| Workers | 8 |
| Epochs | 32; report final epoch, no automatic early stopping |
| Objective | Native symmetric CLIP contrastive loss; learned/clamped logit scale |
| Optimizer | AdamW, LR 0.0005, weight decay 0.1 |
| Betas / epsilon | 0.9, 0.999 / 1e-8 |
| Schedule | Cosine; 10,000 optimizer-update warmup |
| Precision / clipping | CUDA AMP / no gradient clipping |
| Seeds | Independent ordinary runs 42 and 43 |
| Data sampling | Local TARs; native shard/sample shuffling; resampling off; no mixing |
| Validation | CC12M holdout loss and Karpathy COCO retrieval, every epoch; monitoring only |
| Checkpoints | Every epoch plus latest; retain params.txt and code/lockfile revision |
| Logs | Native logs and TensorBoard |
| Resume | Explicit `--resume latest`; Slurm template requests this for fresh/resumed jobs |

**Rationale:** the historical OpenCLIP YFCC RN50 recipe used global batch 1,024,
32 epochs, AdamW, LR 5e-4 and weight decay 0.1. We retain that reference while
using one physical batch to avoid native cache/replay differences. This does not
reproduce eight-GPU BatchNorm or establish the released CC12M checkpoint's recipe.
[Historical reference](https://github.com/mlfoundations/open_clip/blob/v0.2-weights/README.md#sample-running-code),
[pinned parameters](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip_train/params.py).

`RN50` uses GELU in the text tower; `RN50-quickgelu` uses QuickGELU. Historical
COCO quality experiments used RN50; current benchmark/production v2 use
RN50-quickgelu. Keep the activation fixed across future matched comparisons.

## Input and evaluation protocol

Pinned CC12M source: `pixparse/cc12m-wds`, revision
`796118f2eabdb9984f23f7f15d1e74d388612fc6`.
All **2,176 TARs** passed SHA-256 verification; publisher metadata reports
**10,968,539 pairs**, **1,182,794,567,680 bytes**. This verifies archive bytes,
not corpus-wide decode health or an independently recounted number of valid pairs.

With `--coco-val`, `--data-dir` uses disjoint train/validation lists from
`manifests/split.json`, verifies the deterministic selection against the catalogue,
and passes those inputs to native WebDataset loaders. The generic adapter without
`--coco-val` retains the unsplit dataset interface for research experiments.

Native image training preprocessing uses bicubic random resized crops to 224,
scale 0.9–1.0, aspect ratio 3/4–4/3, RGB and CLIP normalization. No extra flip,
colour jitter or grayscale augmentation is added. Validation uses resize/centre
crop. Text is padded/truncated to 77 tokens. Keep the hosted images unchanged to
preserve crop options. [Transforms](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/transform.py).

**CC12M:** 2,166 training shards / **10,918,130 reported pairs**;
10 validation shards / **50,409 pairs**. Native training rounding yields
**10,664 updates/epoch**, **341,248 over 32 epochs**, nominally **10,919,936
pairs/epoch**. Warmup spans about **0.938 epochs**. Worker-length rounding,
rollover and skipped corrupt training records prevent an exact-once guarantee.
Keep worker count, batch, sample count and schedule fixed across resumes.

**CC12M diagnostics:** native loader and deterministic validation preprocessing,
single ordered worker stream, fixed batch 1,024: 49 full batches plus 233 pairs.
Evaluation computes FP32 in-batch symmetric cross entropy without retaining all
features or building a 50K×50K retrieval matrix. `full_batch_loss` is the primary
consistent-negative-pool diagnostic; `loss` also includes the smaller final batch.
Both are sample-weighted, and the actual decoded count must equal the manifest.
A missing/corrupt validation sample causes failure rather than a silently changed
pool. Validation runs at native epoch boundaries. COCO manifest paths are checked
before launch; full CC12M decoding happens during validation. Train loss is sampled
by native logging with random augmentation and
training-mode BatchNorm; a gap to validation loss is not solely overfitting.

**COCO:** fixed Karpathy **5,000 validation / 5,000 test images**, with every
supplied caption (usually five, occasionally six). Multi-positive image→text
retrieval counts any associated caption as correct; text→image uses its image.
Metrics are R@1/5/10 in both directions over the full 5K image / ~25K caption pool,
not averages over 1K folds. Published comparisons must match the exact caption
pool; exactly-five-caption variants differ. Chunked scoring limits memory. COCO validation runs
separately after held-out CC12M loss; the optimization loop stays native.
Final epoch 32 remains the predeclared baseline endpoint; test is never loaded by
the training command. Do not compare these scores directly with historical custom
1K one-caption COCO results. CC12M/evaluation image-overlap auditing remains open.

Native OpenCLIP handles training, backward, optimizer steps, AMP, training logs,
TensorBoard and checkpoints without a project training wrapper. Its logs include
sampled training loss, LR, logit scale, data waiting and throughput. Project code
only adapts validation: streaming CC12M loss and multi-caption COCO retrieval.
Validation reports go to `<run>/checkpoints/validation.jsonl` and TensorBoard.
There are no custom gradient hooks, AMP counters, memory telemetry, initial
model-evaluation passes or extra training-recipe files. Preserve native
`params.txt`, the Git revision and data manifests; keep the fixed settings and
32-epoch schedule unchanged when resuming.

## Measured feasibility and estimates

Reserved job **35874769** completed in 9m48s on `roodborst3`: one RTX PRO 6000
Blackwell Server Edition, 12 CPUs, 32 GB host RAM, actual local CC12M TARs.
After five warmup updates, each condition measured approximately 45 seconds.
All eight conditions passed: both encoders/temperature changed, parameters
remained finite, measured optimizer updates matched accumulation cycles, and
native logs contained no nonfinite losses. Input wait was **0.06–0.45%**.

| Physical batch × accumulation | Ordinary pairs/s / reserved GiB | Experimental dropout pairs/s / reserved GiB | Ordinary / dropout days for 32 epochs |
| --- | ---: | ---: | ---: |
| 128 × 8 | 917.1 / 11.40 | 852.1 / 14.03 | 4.43 / 4.77 |
| 256 × 1 | 1,112.4 / 20.91 | 1,040.6 / 26.14 | 3.65 / 3.90 |
| 512 × 1 | 1,081.4 / 40.02 | 1,009.3 / 50.38 | 3.76 / 4.02 |
| **1,024 × 1: baseline v2** | **1,062.2 / 78.16** | 962.0 / 94.10 | **3.82** / 4.22 |

For the reduced v2 training count, the same measured rate projects to **3.81
compute-days/model**, **7.61 sequential days for two baselines**, or **3.81 days
on two independently available equal GPUs**. The table retains full-corpus v1
projections for historical comparison.
Formula: `training pairs × epochs / measured pairs/s` (rounded loader budget is slightly larger). Excludes queue delays,
validation, checkpointing, interruptions and sustained-I/O variability. Short
benchmarks establish feasibility, not long-run stability or final accuracy.
Dropout's 94.10 GiB leaves little memory margin and is not the selected third model.

Historical alternatives: local L40S at 128×8 reached 504.5/468.3 pairs/s
ordinary/dropout (8.05/8.67 days); synthetic RTX 3090 at 128×8 reached
352.1/330.5 (11.54/12.29 days). These are different hardware/input conditions,
not A100 estimates. Interrupted shared-L40S attempts are excluded. The A100
reservation was cancelled before allocation; no new A100 timing was measured.

[Tracked measurements, exclusions and projections](assets/training-benchmark.json).
Historical three-model projections in that artifact describe the experimental
suite, not approval of its dropout architecture.

CPU compatibility job **35872796** also completed four updates/eight real CC12M
pairs per ordinary/dropout tiny CLIP model, with finite changes to both encoders
and temperature, plus CSV validation on two real pairs. Its deliberate overlap
only tests engineering. [Compatibility report](assets/webdataset-check.json).

## Slurm and resume

The GPU long wall limit observed during the audit was three days, shorter than
the projected full run. The [Slurm template](../scripts/slurm/habrok_train_cc12m.sbatch)
requests a 71-hour chunk and resumes the same named run:

```bash
uv sync --locked
# After preparing the fixed validation manifest, submit from the repository root:
sbatch scripts/slurm/habrok_train_cc12m.sbatch 42
# Re-submit after the job ends until epoch 32; use seed 43 for the second model.
```

The template requests one `rtx_pro_6000`, 12 CPUs and 64 GB host RAM. Set
`CLIP_DATA_ROOT`, `CLIP_COCO_VAL`, `CLIP_LOGS` or `CLIP_PYTHON` for site paths.
GPU type/partition availability and queues remain scheduler constraints.
It checks environment and validation availability before model launch. Nothing
is submitted automatically by installing or invoking tests.

**Keep `--epochs 32` across every chunk.** Shortening it changes cosine decay.
Native epoch checkpoints save model, optimizer and AMP scaler; they do not save
complete worker/RNG state or exact mid-epoch position. A wall-limit interruption
can discard the current partial epoch. Re-submit only after the previous run
ends; do not run two jobs against one named checkpoint directory. Native CUDA
settings do not promise bitwise reproducibility. Retaining all epoch checkpoints
plus latest is approximately 40 GB/model (about 102M parameters plus Adam state).

## Why dropout remains experimental

The current 51-site spatial-dropout recipe lost substantial COCO accuracy.
More data has not been shown to fix that. MC100 improved the same dropout
checkpoint slightly but did not recover baseline accuracy or useful selective risk.
A proposed smaller late-feature intervention has not been implemented or validated.

Native accumulation caches features then replays forwards. Dropout masks differ,
BatchNorm updates on both passes, and temperature gradients differ from a physical
large batch. A deterministic toy check isolates that last distinction; it is not
proof of a cause for earlier COCO degradation, which used accumulation 1.
[Check](assets/accumulation-check.json),
[native loop](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip_train/train.py).
RN50 visual gradient checkpointing is not implemented natively. Production v2
uses accumulation 1; research MC runs remain single-process and explicitly named.

Before selecting model three, compare no dropout, current spatial dropout and a
small late-feature candidate under matched data/activation/batch/schedule and
seeds; evaluate accuracy, NLL, calibration and risk–coverage together. No full
MC pretraining is approved by this recipe.

## Final COCO test (only after recipe/model decisions)

```bash
uv run --locked python -m uncertainty_clip.evaluate \
  --model RN50-quickgelu --checkpoint runs/cc12m-rn50-v2-s42/checkpoints/epoch_32.pt \
  --coco-data /scratch/s5840767/clip/data/coco/manifests/karpathy-test.json \
  --split test --output runs/cc12m-rn50-v2-s42/coco-test.json
```

This standalone evaluator is for ordinary CLIP, not MC inference. It loads a local
checkpoint strictly and uses the same deterministic preprocessing and all-caption
metrics as monitoring. No pretrained weights are downloaded.

## Preparation status

Local tests exercise real tiny CLIP training from TARs, both validation paths,
checkpoint saving and interrupted/resumed native optimization. Real pinned metadata determines the committed holdout and epoch counts.
On 19 December, Hábrók SSH rejected noninteractive authentication; no remote
manifests were generated and no full training was submitted in this update.
After restoring SSH, prepare the manifests and run this check in an allocated GPU
job before submitting a full run (small local fixtures, no corpus download):

```bash
CLIP_TEST_DEVICE=cuda uv run --locked python -m unittest discover \
  -s tests -p test_evaluation.py -v
```

This exercises CUDA/AMP with tiny CLIP; full RN50 GPU capacity and real local-TAR
throughput were measured in the earlier benchmark. It is not a full-corpus decode
audit or a convergence test. Duplicate-image and CC12M/COCO overlap audits remain
separate unresolved evaluation checks.

## ImageNet paper-protocol comparison — 23 December

Use native `open_clip_train.main` with `--resume epoch_24.pt --imagenet-val PATH`,
no training input, RN50-quickgelu, FP32 and deterministic 224-pixel preprocessing.
The 1,000 class names and all 80 prompt templates exactly match the historical
OpenCLIP reference. Report zero-shot top-1/top-5 on the complete 50K ILSVRC2012
validation set; no classifier fitting or ImageNet fine-tuning. The native evaluator
averages normalized prompt embeddings and renormalizes each class prototype.

The local-archive ImageNet preparer extracts only validation JPEGs, labels them
from official CLS-LOC XML synsets, requires 1,000×50 images and preserves bytes.
[Preparation and evaluation commands](../README.md#imagenet-zero-shot-evaluation),
[native evaluator](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip_train/zero_shot.py),
[historical reference](https://github.com/mlfoundations/open_clip/blob/v0.2-weights/src/training/zero_shot.py).

An epoch-24 score is interim. Comparison to published YFCC/CC12M checkpoints matches
the evaluation protocol, not necessarily training data recovery or optimization.
