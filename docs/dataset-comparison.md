# Dataset choice and training feasibility

Updated 17 December 2026. Target: two ordinary RN50 CLIP models and one
MC-dropout variant, followed by uncertainty evaluation. **CC12M alone is the
preferred large training dataset; no mixture is planned.** Full training has not
started. The user reports 2.5 TB and one million filesystem files on Hábrók;
SSH access and a scratch filesystem reporting 2.5 T were checked on 17 December;
the quota output did not print an explicit file limit.

## Decision and available data

| Dataset | Hosted training content | Archive payload | Role / decision |
| --- | --- | ---: | --- |
| [CC12M, pixparse](https://huggingface.co/datasets/pixparse/cc12m-wds) | 10,968,539 recovered image–caption pairs; 2,176 TARs | 1.183 TB | Preferred: download native shards once and train locally |
| [CC3M, pixparse](https://huggingface.co/datasets/pixparse/cc3m-wds) | 2,905,954 training pairs; 576 train TARs | 279.8 GB train; 281.0 GB with validation | Smaller fallback for method development |
| [Original-caption YFCC subset](https://huggingface.co/datasets/dalle-mini/YFCC100M_OpenAI_subset) | 14,808,859 train / 16,374 validation images; 4,094 ZIPs overall | 1.917 TB including validation | Feasible fallback with incremental ZIP-to-TAR repacking |
| [Recaptioned YFCC candidate](https://huggingface.co/datasets/Leonardo6/yfcc15m) | Roughly 15M indexed samples; 151 TARs | 1.198 TB | Different supervision; provenance/membership not fully audited; not selected |
| [COCO 2017](https://cocodataset.org/#download) | 118,287 train / 5,000 validation images, human captions | Approximately 20 GB source downloads | Controlled pilots and held-out retrieval; limited sole pretraining source |
| [ImageNet-1K](https://www.image-net.org/challenges/LSVRC/2012/) | Class-labelled images | Previously observed shared archive ~158 GiB | Zero-shot classification evaluation; setup still a placeholder |

Sizes are decimal archive bytes, not extracted storage requirements. Hosted
recovered subsets differ from nominal dataset sizes. Source revisions and
historical counts are recorded in [the source data](assets/dataset-comparison-data.json);
new source verification and alternatives are in [WebDataset](webdataset.md).

**Why CC12M:** usable image bytes and captions already packaged for native
OpenCLIP; less storage than this original-caption YFCC release; published RN50
precedent. This is a practical choice, not proof that CC12M is intrinsically
better under every matched training budget.

- **Official CC12M is URLs/captions, not pixels.** A verified image mirror avoids
  relying on the survival of every original URL. “CC” means Conceptual Captions,
  not Creative Commons. Mirror availability does not grant blanket image rights.
  [Official release / FAQ](https://github.com/google-research-datasets/conceptual-12m#faqs).
- **YFCC has multiple filtered/recaptioned releases.** The original-caption mirror
  contains actual JPEGs. Its nine extra TARs are not the complete release; the
  ZIP collection is the relevant source. Do not silently substitute synthetic
  captions for original titles/descriptions.
  [Original mirror](https://huggingface.co/datasets/dalle-mini/YFCC100M_OpenAI_subset),
  [explicit recaptioning release](https://huggingface.co/datasets/Kaichengalex/YFCC15M).
- **Evaluation:** choose disjoint validation for selection, keep test data untouched,
  and assess train/evaluation overlap. COCO retrieval and ImageNet zero-shot
  classification answer different questions; neither alone demonstrates useful
  uncertainty or calibration that transfers across tasks.

## Published ordinary CLIP RN50 reference results

| Training data | Backbone | ImageNet zero-shot top-1 | Context |
| --- | --- | ---: | --- |
| Conceptual Captions 2.5M subset | RN50 | 19.46% | Ordinary CLIP baseline in ProtoCLIP repository; global batch 512 |
| CC12M | RN50 QuickGELU | 36.47% | OpenCLIP released-checkpoint benchmark |
| YFCC15M | RN50 QuickGELU | 32.75% | OpenCLIP released-checkpoint benchmark |

Sources: [authors' CC2.5M baseline](https://github.com/megvii-research/protoclip#multi-gpu-training),
[OpenCLIP evaluation table](https://raw.githubusercontent.com/mlfoundations/open_clip/main/docs/openclip_results.csv).
These are **external results, not ours**, and are not a controlled comparison
of dataset effects: recovered data, schedules and evaluation settings can differ.
The ordinary CLIP row is separate from the ProtoCLIP method. No SLIP objective
is proposed here.

## Training recipe: historical references and current decision

| Setting | Published YFCC RN50 reference | Published CC2.5M ordinary CLIP | Historical COCO pilot settings |
| --- | --- | --- | --- |
| Global contrastive batch | 1,024 = 128 × 8 GPUs | 512 = 64 × 8 GPUs | 128 on one GPU |
| Epochs | 32 | 32 | Wrapper 3; completed comparison 20 |
| Learning rate | 5e-4 | 5e-4 | 5e-4 |
| Weight decay | 0.1 | 0.5 | 0.2 |
| Warmup steps | 10,000 | 15,625 | 20 |
| Gradient clipping | Not specified in reference command | Norm 10 | Norm 1 |

Sources: [historical YFCC command and checkpoint notes](https://github.com/mlfoundations/open_clip/blob/v0.2-weights/README.md#sample-running-code),
[CC2.5M baseline command](https://github.com/megvii-research/protoclip#multi-gpu-training).
The historical YFCC optimizer is AdamW, β1=.9, β2=.999, ε=1e-8, cosine decay.
[Implementation](https://github.com/mlfoundations/open_clip/blob/v0.2-weights/src/training/main.py),
[parameter defaults](https://github.com/mlfoundations/open_clip/blob/v0.2-weights/src/training/params.py).
**The exact full recipe for the released CC12M checkpoint remains unverified.**
The YFCC recipe is a benchmark reference, not an automatically validated CC12M recipe.
The current training entrypoint no longer injects the historical pilot settings;
training flags are passed explicitly to native OpenCLIP.

- Physical batch, effective contrastive batch, shard size and shuffle buffer are
  independent settings. CLIP batch B supplies B−1 in-batch negative captions per
  image; choosing 128 as the complete negative pool changes the learning problem.
- Native feature accumulation makes the contrastive pool
  `physical batch × GPU count × accum-freq`. Ordinary accumulation of independent
  small-batch losses does not achieve the same thing.
- Our earlier corrected workstation timing used physical 128 × accumulation 8 on one GPU. This caches
  features and recomputes forwards; it does not reproduce all properties of
  physical 1,024 or eight GPUs. RN50 BatchNorm sees microbatches and updates on
  both forwards. Dropout masks are not replayed between cached/recomputed forwards.
  [Pinned native implementation](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip_train/train.py).
- Keep native 224-pixel preprocessing and the same model activation, data,
  optimizer and schedule across conditions. Prefer a small controlled check over
  a full hyperparameter grid. The fixed baseline now uses physical 1,024 with
  accumulation 1 on a 96 GB GPU. Dropout remains experimental and single-process.

## Measured hardware feasibility and conditional training time

**Workstation inspected previously:** i9-12900K, ~62 GiB RAM, two RTX 3090
24 GB cards and one RTX 5060 Ti 16 GB. Home had ~144 GiB free; this is separate
from the newly reported Hábrók allocation. No current hardware availability is
implied by these historical measurements.

The 10 December benchmark used RN50-quickgelu, AMP, physical batch 128,
accumulation 8, four workers and the YFCC-reference nominal schedule. Short
synthetic runs isolate compute; they do not train a useful model or measure
local CC12M disk delivery. All measured cycles performed optimizer updates.

| Condition | Pairs/s | Seconds / 1,024-pair update | Peak reserved VRAM |
| --- | ---: | ---: | ---: |
| RTX 3090, ordinary | 352.1 | 2.91 | 11.24 GiB |
| RTX 3090, dropout p=.1 | 330.5 | 3.10 | 13.95 GiB |
| RTX 5060 Ti, ordinary | 222.9 | 4.59 | 11.23 GiB |

For **32 epochs**, extrapolating these separately measured rates:

| Training source | Ordinary / one 3090 | Dropout / one 3090 | Three models sequentially / one 3090 | Ideal calendar / three workstation GPUs |
| --- | ---: | ---: | ---: | ---: |
| CC12M mirror, 10.97M pairs | 11.5 days | 12.3 days | 35.4 days | 18.2 days |
| YFCC mirror, 14.81M train pairs | 15.6 days | 16.6 days | 47.8 days | 24.6 days |

Formula: `days = pairs × epochs / measured_pairs_per_second / 86,400`.
The ideal three-GPU scenario assigns one ordinary model to the slower 5060 Ti,
another ordinary model to a 3090 and dropout to the other 3090. Rates were
measured separately; simultaneous shared-I/O performance was not tested.
These estimates exclude validation, checkpoints, data preparation, queues and
interruptions. They are **not Hábrók A100 estimates**. The older A100 batch-128
COCO timing cannot establish the effective-batch-1,024 speed.

Evidence: [benchmark verification](../runs/workstation-benchmark-20261210/verification.json),
[raw rates and YFCC projections](../runs/workstation-benchmark-20261210/estimates.json),
[executed driver](../runs/workstation-benchmark-20261210/benchmark_driver_executed.py).

**Previous external streaming bottleneck:** on 4 December, native hosted CC12M
training reached only **23.6 pairs/s**, with **94.7% exposed data wait**, versus
458.6 synthetic pairs/s at physical batch 128 without accumulation. The dropout
hosted attempt timed out before its first batch. No buffer occupancy was measured;
network, decoding and worker ordering were not separately isolated. Increasing
workers was not proven to resolve it. Local TAR storage removes the recurring
internet dependency but still needs a local loading benchmark.
[Hosted report](../runs/workstation-benchmark-20261204/cc12m-b128-uncapped.json).

## Storage decision and compression findings

- **Preferred:** download ~1.183 TB of ready-made CC12M TARs once. Thousands of
  filesystem files fit comfortably under one million; do not extract all pairs.
  Retain space for checkpoints, evaluation data, temporary downloads and quota margin.
- **YFCC fallback:** ~1.917 TB ZIPs plus a complete TAR copy would exceed 2.5 TB.
  Convert a bounded number of ZIPs at a time, validate TAR output, then remove
  staging copies. Repacking JPEG bytes does not require resizing/recompression.
- **Compression is not currently necessary to fit CC12M.** The publisher already
  resizes large images to shortest edge 512; preserving those hosted bytes avoids
  further image changes. It does not recover the original web-resolution pixels.

Our 1,000-pair compression pilot measured **inference sensitivity of a pretrained
OpenAI RN50**, not training quality. Selected I2T/T2I Recall@1:

| Input | I2T | T2I |
| --- | ---: | ---: |
| Original | 50.6% | 46.3% |
| Longest edge 224, lossless encoding | 48.2% | 44.9% |
| Longest edge 224, WebP quality 60 | 44.3% | 40.5% |
| Longest edge 224, WebP quality 40 | 36.9% | 39.3% |

That 50.6% is **not our from-scratch COCO result**. Longest-edge 224 can create a
224×149 image that is then upsampled/cropped, unlike retaining native random-crop
options from a larger source. Resize-before-training changes the augmentation
space even with lossless encoding. The earlier ~70.6 GB projection came from
only 992 YFCC pairs at WebP40 and does not establish a safe training recipe.
[Full compression results](../runs/compression-quality/summary.json),
[resize controls](../runs/compression-quality/coco1000-controls/report.json).

## Remaining decisions

1. CC12M download completed on 17 December as job **35869091**. All 2,176
   shards passed SHA-256 verification; the complete output manifest is ready.
   A real local-TAR/CSV-validation compatibility check passed with tiny CLIP models.
   Full RN50 local-input throughput checks now pass; image-overlap auditing remains pending.
2. Define disjoint validation/test and overlap checks before selecting checkpoints.
3. Use measured Hábrók local-TAR throughput for projections; short tests do not
   guarantee sustained full-run speed or convergence.
4. Resolve the third model using matched
   controlled experiments before committing to three full training runs.
5. Keep uncertainty evaluation central: [MC Dropout findings](mc-dropout.md),
   [data delivery plan](webdataset.md), [project progress](progress.md).

The [training audit](training.md) contains the explicit reference command, current
parameter review, compatibility evidence and limitations of the time projections.

**New Hábrók measurement:** real local CC12M on an L40S reached 504.5 pairs/s
ordinary and 468.3 pairs/s with current dropout at physical 128 × accumulation 8.
Conditional 32-epoch projections are 8.05/8.67 days per model; all three sequentially
24.78 days. Input wait was about 0.4%. These are short measured windows on that
specific GPU, not A100 estimates. Reserved RTX PRO 6000 job **35874769** subsequently completed all eight checks.
At reference 128×8 it measured 917.1/852.1 pairs/s ordinary/dropout, projecting
to **4.43/4.77 days per 32-epoch model**, or **13.63 days for all three sequentially**.
These estimates exclude queue and other overhead and apply to that GPU, not A100.
See [training audit](training.md) for exclusions, validation and raw reports.

**Fixed baseline decision (18 December):** RN50-quickgelu, physical batch 1,024,
accumulation 1, 32 epochs, two ordinary seeds 42/43. Measured rate 1,062.2 pairs/s,
78.16 GiB reserved on RTX PRO 6000: approximately **3.82 compute-days/model**,
**7.65 sequential days for the two baselines**. Current dropout is not selected
for production; historical three-model projections above are conditional only.
[Full fixed protocol](training.md), [tracked evidence](assets/training-benchmark.json).
