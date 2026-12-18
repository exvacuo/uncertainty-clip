# Fixed CC12M baseline recipe

Established **18 December 2026** as `cc12m-rn50-baseline-v1` against OpenCLIP
3.2.0 and PyTorch 2.8.0. This fixes a reproducible experiment, not a proven
CC12M optimum or convergence guarantee. **No full pretraining has started.**

Two ordinary RN50 models, seeds **42 and 43**, are confirmed. The third model
remains undecided: the current MC Dropout variant is not selected for production.
See [dropout evidence and proposed ablation](mc-dropout.md).

## Run the fixed recipe

```bash
bash scripts/train_cc12m.sh \
  --data-dir /scratch/s5840767/clip/data/cc12m \
  --val-data /scratch/s5840767/clip/data/coco/manifests/validation.csv \
  --name cc12m-rn50-v1-s42 --seed 42
```

[The launcher](../scripts/train_cc12m.sh) accepts only data/run options:
`--data-dir`, `--val-data`, `--name`, `--seed` (42/43), `--logs`, `--resume`.
The first three are required. Recipe overrides and dropout are rejected; changing
an architectural or optimization setting defines a new experiment. Use the native
`python -m uncertainty_clip.train` interface for separate research experiments.

| Setting | Fixed v1 value |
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
| Validation | Fixed COCO validation manifest, every epoch, monitoring only |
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
COCO quality experiments used RN50; current benchmark/production v1 use
RN50-quickgelu. Keep the activation fixed across future matched comparisons.

## Input and evaluation protocol

Pinned CC12M source: `pixparse/cc12m-wds`, revision
`796118f2eabdb9984f23f7f15d1e74d388612fc6`.
All **2,176 TARs** passed SHA-256 verification; publisher metadata reports
**10,968,539 pairs**, **1,182,794,567,680 bytes**. This verifies archive bytes,
not corpus-wide decode health or an independently recounted number of valid pairs.

`--data-dir` validates portable shard names/existence and the positive sample
count in `manifests/dataset.json`. It ignores stored absolute `openclip_args`.
Native `--dataset-type auto` selects TAR training and CSV validation separately;
explicit `webdataset` would incorrectly force that reader on CSV validation.

Native image training preprocessing uses bicubic random resized crops to 224,
scale 0.9–1.0, aspect ratio 3/4–4/3, RGB and CLIP normalization. No extra flip,
colour jitter or grayscale augmentation is added. Validation uses resize/centre
crop. Text is padded/truncated to 77 tokens. Keep the hosted images unchanged to
preserve crop options. [Transforms](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip/transform.py).

The current COCO preparer uses all train2017 images and shuffles val2017 with
seed 42 into **1,000 validation / 4,000 test images**, one fixed caption/image.
For CC12M training, use only validation for monitoring; final epoch 32 is the
predeclared baseline endpoint. Keep test untouched during model/recipe decisions.
This custom one-caption protocol is **not Karpathy/all-caption retrieval**.
Train/evaluation image-overlap auditing remains necessary before clean published
claims. The fixed validation manifest still needs preparation on Hábrók.

Native rounding with one GPU, eight workers and physical batch 1,024 produces
**10,712 updates/epoch**, **342,784 across 32 epochs**, nominally **10,969,088
pairs/epoch**. Warmup spans about **0.934 epochs**. Worker-length rounding,
rollover and corrupt-sample handlers prevent an exact-once coverage guarantee.
Keep worker count, batch, sample count and schedule unchanged when resuming.
[Loader implementation](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip_train/data.py).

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
| **1,024 × 1: baseline v1** | **1,062.2 / 78.16** | 962.0 / 94.10 | **3.82** / 4.22 |

Baseline v1 projects to **3.82 compute-days/model**, **7.65 sequential days for
two baselines**, or **3.82 days on two independently available equal GPUs**.
Formula: `reported pairs × epochs / measured pairs/s`. Excludes queue delays,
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
`CLIP_DATA_ROOT`, `CLIP_VAL_DATA`, `CLIP_LOGS` or `CLIP_PYTHON` for site paths.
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
RN50 visual gradient checkpointing is not implemented natively. Production v1
uses accumulation 1; research MC runs remain single-process and explicitly named.

Before selecting model three, compare no dropout, current spatial dropout and a
small late-feature candidate under matched data/activation/batch/schedule and
seeds; evaluate accuracy, NLL, calibration and risk–coverage together. No full
MC pretraining is approved by this recipe.
