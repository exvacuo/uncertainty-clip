# Project progress

Updated **19 December 2026**.

## Current status

- **Goal:** uncertainty estimation for CLIP, followed by calibration that can
  transfer to new datasets and tasks.
- **Models:** RN50 with native OpenCLIP; fixed baseline suite is two ordinary models
  (seeds 42/43); the third model remains undecided. Current dropout is experimental. Each run uses the native training
  entrypoint with explicit settings; the automatic ensemble launcher was removed.
- **Dataset:** CC12M alone, stored locally as WebDataset TAR shards on Hábrók.
- **Infrastructure:** Hábrók SSH access restored; scratch reports a 2.5 T
  filesystem. The reported one-million-file allowance was not explicitly printed
  by the quota command.
- **Preparation:** CC12M download completed successfully (job **35869091**).
  All **2,176 TARs passed SHA-256 verification**: 1.183 TB, 10,968,539 publisher-reported
  pairs. Data is at `/scratch/s5840767/clip/data/cc12m`; the final manifest is ready.
  Full CC12M/YFCC model pretraining has not started.
- **Main blocker:** the tested RN50 dropout recipe reduces retrieval accuracy.
  Its cause and a suitable replacement remain unresolved.

## Completed

- Adopted native OpenCLIP training and organized project code under `src/`.
- Consolidated COCO preparation; added YFCC preparation and an ImageNet placeholder.
- Implemented RN50 visual dropout and MC inference with frozen BatchNorm.
- Completed COCO baseline/dropout comparisons and 20-/100-pass MC evaluation.
- Evaluated earlier ViT ensembles and uncertainty measures.
- Checked compression sensitivity, hosted WebDataset compatibility and workstation
  compute/memory feasibility.
- Verified CC12M image-hosting sources and a matching backup mirror.
- Added pinned CC12M TAR preparation with resumed downloads, SHA-256 verification,
  offline checks and native OpenCLIP input manifests.
- Removed obsolete experiment runners, legacy launchers and old Hábrók run files;
  retained reports, configurations and source snapshots.
- **52 tests passed**, covering manifest-driven training inputs, fixed recipe
  enforcement, dataset interfaces, native training/resume, CLI exit status and fixtures.
- Checked real CC12M TAR training plus CSV validation on Hábrók with tiny ordinary
  and dropout-enabled CLIP models; both encoders and temperature updated with finite values.

## Research findings

### RN50 dropout

Full COCO training, seed 42, 20 epochs, batch 128. Evaluation uses a custom
1,000-pair, one-caption retrieval pool.

| Condition | Image→text R@1 | Text→image R@1 |
| --- | ---: | ---: |
| Ordinary RN50 | 11.4% | 10.6% |
| Dropout-trained, deterministic | 5.8% | 5.9% |
| MC20 | 6.4% | 6.2% |
| MC100 | 6.6% | 7.0% |

- MC averaging partly improves the dropout checkpoint but leaves a substantial
  gap to the ordinary model. More passes do not resolve the problem.
- Lower ECE coexists with worse NLL and selective risk; useful uncertainty has
  not been demonstrated.
- Published CLIP MC Dropout exists, but the verified transformer method differs
  from our RN50 spatial-dropout recipe.
- More training data is not an established fix. Placement, rate, BatchNorm and
  the training recipe need a controlled comparison.

Evidence: [tracked full-COCO and MC100 reports](assets/mc-dropout-results.json),
[method and literature](mc-dropout.md).

### Data and training pipeline

- Selected CC12M release: **10,968,539 reported pairs, 2,176 TARs, 1.183 TB**.
  PumeTu matches the pixparse shard filenames/published hashes; LAION is another
  pixel-hosting candidate; airesearch is incomplete.
- Keep TARs packed to satisfy the file quota. Additional compression is not
  necessary for the selected release to fit the reported allocation.
- Hosted training compatibility passed, but the tested public-network route
  showed substantial input waiting. Full RN50 local TAR benchmarks now pass,
  with less than 1% input wait on the measured L40S and RTX PRO conditions.
- Compression tests evaluated pretrained-model inference only. They do not
  establish compression's effect on training quality.
- Physical batch 128 fitting VRAM does not justify choosing global batch 128.
  Effective contrastive batch 1,024 was benchmarked using native accumulation;
  production v1 now uses physical batch 1,024 and accumulation 1, avoiding replay.

Details: [dataset comparison](dataset-comparison.md), [WebDataset](webdataset.md).

## Milestones

| Date | Progress / decision | Evidence |
| --- | --- | --- |
| 5–13 October | Built the environment and COCO pipeline; adopted OpenCLIP. | Commits `3e91a8a`, `3a8f6f9`, `4ba1da2` |
| 27 October | Tiny ViT fitted training pairs but generalized poorly. | [Notes](../runs/m3-learning-demo/meeting_notes.md) |
| 1 November | Verified ViT training on the RTX 2080. | [Report](../runs/rtx2080-benchmark/report.md) |
| Early November | Evaluated ViT ensemble/MC predictions; ensemble confidence intervals overlapped and MC error detection was unconvincing. | [Report](../runs/heldout-performance/report.md) |
| 10–14 November | Explored trainer abstractions and checkpoint selection; retained native OpenCLIP as the current direction. | Commits `c015330`, `cd5b586`, `6b44c60` |
| 17–24 November | Added RN50 and YFCC configurations. A completed YFCC one-million-pair outcome remains unverified. | Commits `68b0a0a`, `7f8de0c`, `5896926`, `d4895a9`, `c32e8cb` |
| 3 December | Consolidated `src/`, dataset preparation and tests. | Commit `c215632` |
| 3–4 December | Implemented 51-site visual dropout; the 10K COCO pilot showed degradation. | [Report](../runs/rn50-mc-coco10k-35239656/report.json) |
| 4 December | Completed full-COCO RN50 and MC100 comparisons; degradation persisted. | [Report](../runs/rn50-mc100-fullcoco20-35239750/report.json) |
| 4 December | Verified small hosted TAR/ZIP-to-TAR training proofs. | [CC3M](../runs/cc3m-stream-smoke/report.json), [YFCC ZIP](../runs/yfcc-source-search/native-zip-stream-report.json) |
| 4 December | Tested resizing/compression; corrected the interpretation to inference sensitivity only. | [Results](../runs/compression-quality/summary.json), [controls](../runs/compression-quality/coco1000-controls/report.json) |
| 4 December | Inspected the workstation and identified a hosted CC12M delivery bottleneck. | [Report](../runs/workstation-benchmark-20261204/cc12m-b128-uncapped.json) |
| 4–10 December | Considered owned hosting and requested institutional storage; no paid bucket provisioned. | [Dataset comparison](dataset-comparison.md) |
| 10 December | Corrected the effective-batch benchmark to 1,024 and checked optimizer updates. | [Verification](../runs/workstation-benchmark-20261210/verification.json) |
| 11–12 December | Reported storage allocation made local TARs practical; preferred CC12M without mixing. | [Data plan](webdataset.md) |
| 12 December | Audited sources and MC literature; removed obsolete local setups while preserving evidence. | [Source audit](assets/cc12m-source-audit.json), [snapshot](../runs/research-archive-20261212/README.md) |
| 17 December | Restored Hábrók access, removed old remote runs and added reproducible CC12M preparation. No dataset download started. | [Cleanup record](../runs/habrok-cleanup-20261217/completed.json), [setup script](../scripts/data/setup_cc12m.py) |
| 17 December | Standardized dataset CLI flags and manifest directories; checked CC12M download concurrency on Hábrók. Eight workers were fastest tested; temporary samples removed. | [Report](../runs/habrok-concurrency-20261217/report.json), [shared interface tests](../tests/test_dataset_cli.py) |
| 17 December | Simplified training to one native entrypoint, removed obsolete YFCC data and submitted the CC12M preparation job. Initial shards downloaded and passed SHA-256 verification. | [Submission](../runs/cc12m-download-20261217/submission.json), [cleanup](../runs/cc12m-download-20261217/dataset-cleanup.json), [Slurm script](../scripts/slurm/habrok_prepare_cc12m.sbatch) |

Download completion: [verified release manifest](../runs/cc12m-download-20261217/dataset.json),
[job completion](../runs/cc12m-download-20261217/completion.json).

## Training audit

- Added `--data-dir` to read the prepared manifest, avoiding manual shard/count duplication.
- Added a readable native reference recipe; no automatic multi-run orchestration.
- Fixed CSV validation reader selection and MC detection of Slurm/MPI launches.
- Reviewed optimizer, warmup, augmentation, epoch rounding, checkpointing and resume.
- Confirmed native accumulation differs from physical-batch optimization; dropout
  and BatchNorm treatment remain a method decision.
- Completed clean ordinary/dropout RN50 reference benchmarks on Hábrók’s L40S
  with real local CC12M; both encoders updated with finite parameters. Input wait
  was below 1% in the measured windows. Interrupted shared-GPU attempts were excluded.
- A100 allocation was delayed; its queued job was cancelled before allocation.
  Reserved RTX PRO benchmark **35874769** completed; all eight ordinary/dropout
  conditions passed, including physical batches 256/512/1,024. Full pretraining
  has not started. Selected baseline v1: physical 1,024, accumulation 1,
  32 epochs, seeds 42/43; current dropout is not promoted.

Details and engineering evidence: [training audit](training.md),
[Hábrók compatibility check](assets/webdataset-check.json).

## Baseline decision — 18 December

- Fixed `cc12m-rn50-baseline-v1`: RN50-quickgelu, physical 1,024, no accumulation,
  32 epochs, AdamW LR 5e-4/WD 0.1, 10,000 warmup updates, cosine, AMP, eight workers.
- Two ordinary seeds 42/43; third model undecided. Current dropout remains experimental.
- On measured RTX PRO hardware: 78.16 GiB reserved, 1,062.2 pairs/s; about 3.82
  compute-days per baseline. These are projections, not completed training runs.
- Validation manifest preparation and evaluation overlap audit remain open. No
  full training submitted. Preserve the 32-epoch schedule across Slurm chunks.
- Added tracked compact [benchmark](assets/training-benchmark.json) and
  [dropout](assets/mc-dropout-results.json) evidence for remote readers.

## Training diagnostics — 19 December

- Prepared baseline v2 with a deterministic 10-shard CC12M holdout: **50,409 pairs**;
  **10,918,130 training pairs** remain. Split IDs/counts/hashes are tracked in
  [configuration](../configs/cc12m-holdout.json); no image extraction or copying.
- Added streaming held-out loss, fixed validation negatives, strict decode-count
  checks, sampled gradient norms, AMP update/skip counters and GPU memory diagnostics.
- Added pinned Karpathy preparation using existing COCO2017 images and bounded
  all-caption retrieval. Historical custom evaluation reports remain unchanged.
- Passed native tiny-CLIP TAR training, both validations, simulated interruption,
  checkpoint resume and changed-recipe rejection.
- v2 geometry: **10,664 updates/epoch**, **341,248 total**; approximately **3.81
  compute-days per model**, excluding monitoring/queue/checkpoint overhead.
- Remote preparation is blocked by Hábrók SSH authentication. No full training
  launched. Target-GPU/AMP smoke check and image-overlap audits remain pending.

## Training simplification — 19 December

- Removed the custom diagnostics module, epoch/backward wrappers, optimizer hooks,
  gradient sampling, AMP counters, GPU-memory telemetry and extra recipe files.
- Native OpenCLIP owns optimization, AMP, training logs, TensorBoard and checkpoints.
- Kept only streaming CC12M held-out loss and COCO retrieval in `evaluate.py`;
  split validation lives in `splits.py`. Removed the redundant `--diagnostics` flag.
- Native epoch-boundary validation writes `validation.jsonl`. Initial custom
  evaluation passes and custom resume-recipe enforcement were removed.
- **52 tests passed**, including native TAR training/resume and both evaluations.
- Hábrók still rejects noninteractive SSH authentication; remote manifest readiness
  cannot be verified and no training job was submitted.

## Legacy interface cleanup — 19 December

- Removed unused COCO dataset mixing (`--extra-train-csv`).
- Removed hidden `--output` aliases from COCO/YFCC preparation; use
  `--manifest-dir` consistently. Evaluation's `--output` remains its report path.
- Updated the package description; retained YFCC15M preparation and its tests for
  reference, the ImageNet placeholder, and existing experiment records.

## Seed-42 submission — 19 December

- Restored authenticated SSH; found no existing account jobs or seed-42 checkpoints.
- Deployed immutable source `dbbc39b` to
  `/scratch/s5840767/clip/jobs/cc12m-rn50-v2-dbbc39b`, retaining source/script hashes.
- Reused the benchmark environment (OpenCLIP 3.2.0, torch 2.8.0, torchvision 0.23.0,
  WebDataset 0.2.86); no dependency installation or dataset re-download.
- Prepared the exact CC12M split and extracted only the 10K Karpathy evaluation
  images from the existing COCO archive. Original archives retained.
- Preparation job **35980155 completed**, including all six CPU evaluation/native
  training/resume tests. Earlier preparation **35980138** failed on an archive
  filename mismatch, which was corrected before the successful retry.
- Submitted seed-42 job **35980156**, one RTX PRO 6000, 12 CPUs, 64 GB host RAM,
  23-hour `gpumedium` chunk. The 71-hour queue forecast was 23 December; the medium
  forecast was **19 December, 19:47 CET**. Current state: **PENDING / Resources**.
- A tiny CUDA/AMP integration check precedes full training. Model/optimizer/data
  geometry remain the fixed v2 recipe; no MC or seed-43 training submitted.
- Continuation controller **35980226** runs after the GPU chunk, then requests
  another serial 23-hour chunk only if a completed checkpoint advances and epoch
  32 is not reached. Cancelled/failed chunks and no progress stop continuation.
  Five local controller checks passed without submitting jobs.
- Weights: `/scratch/s5840767/clip/runs/cc12m-rn50-v2-s42/checkpoints/`.
  No full-model optimizer updates observed at this status check; start/queue
  estimates are not completed training results.
- Local launch records: `runs/cc12m-train-20261219/` (ignored). Remote preparation,
  launch/controller scripts and logs reside in the immutable source directory.

## ImageNet paper-protocol evaluation — 23 December

- Implemented local ImageNet validation preparation from the institutional shared
  CLS-LOC ZIP; no network download or training-image extraction.
- Preparation **36092835 completed**: 50,000 images / 1,000 synset classes, exactly
  50 per class, official validation XML labels and unchanged JPEG bytes.
- Checked all 1,000 class names and 80 prompt templates against the historical
  OpenCLIP reference; both match the pinned 3.2.0 implementation exactly.
- Selected immutable **epoch 24**, RN50-quickgelu, FP32, 224-pixel native validation
  preprocessing, batch 128, four workers, no ImageNet fitting or fine-tuning.
- Native evaluation **36092850** failed before scoring: its conversion of a
  one-element NumPy array to float is incompatible with NumPy 2.4.6.
- Added a process-scoped `.item()` compatibility adapter for the same top-k hit
  counts. Native model, classifier, loader and scoring loop are retained; the
  shared environment and active training were not modified.
- **56 local tests** and two Hábrók compatibility checks passed. Retry **36093313**
  **completed** on a V100, 23 December 14:49–14:58 CET, in 9m20s.
- Retrieved the result through permitted SFTP on 24 December during interactive
  SSH maintenance: **ImageNet top-1 32.53%, top-5 60.59%**. Full 50K validation,
  1,000 classes, 80 prompts; epoch 24, without ImageNet fine-tuning.
  [Tracked report](assets/imagenet-epoch24.json). This is not a final epoch-32 score.
- An additional-step capacity probe was refused by TaskProlog; the parent training
  job remained running and advancing. Evaluation stays in its independent queue.
- Source: `93dc56b`; records under `runs/imagenet-check-20261223/` (ignored) and
  `/scratch/s5840767/clip/jobs/imagenet-e24-20261223-retry` on Hábrók.

## Seed 42 completed — verified 26 December

- Final continuation **36102798 completed** on 25 December at 05:54 CET.
  All **32 epochs** and `epoch_32.pt` are saved; verified through permitted SFTP.
- Epoch-32 COCO validation R@1: **33.90% image→text / 23.88% text→image**.
  Full-batch CC12M held-out loss **0.968**, worse than epoch 24's 0.842.
- [Complete validation history](assets/cc12m-seed42-results.json). Final ImageNet
  and COCO test evaluation are not completed; ImageNet 32.53% belongs to epoch 24.
- Seed 43 and the experimental MC model have not been trained by this submission.

## Next MC experiment — protocol prepared

- Reviewed the existing 51-site spatial-dropout implementation and earlier quality
  degradation; it remains experimental and no full MC run has been launched.
- Added an architecture-independent evaluation protocol with ordinary-confidence
  controls, deterministic versus MC inference, error detection, selective risk,
  probability scoring, sampling cost and held-out transfer checks.
- Model route remains to be chosen: a matched RN50 training pilot or reproduction
  of pretrained ViT MC inference. A strong-baseline continuation pilot would need
  explicit support because the current MC adapter rejects pretrained initialization.
- [Protocol](uncertainty-evaluation.md). No training recipe, architecture, optimizer
  or running job was changed.

## Matched RN50 feature-dropout pilot implemented

- Added a reproducible continuation pilot from seed 42's epoch-32 checkpoint:
  ordinary control versus one elementwise dropout layer after image pooling and
  projection, before feature normalization. Probability 0.1; text dropout disabled.
- Both conditions use fresh native OpenCLIP optimizers, the same 100 training TARs
  selected with seed 2027, two epochs, physical batch 1024, AMP, learning rate
  1e-5 and 100 warmup steps. Held-out shards are excluded. This is a fine-tuning
  experiment, not a validated from-scratch MC recipe.
- Added ImageNet evaluation of the original checkpoint, continued control,
  dropout-disabled candidate and 20-pass MC candidate. Reports include accuracy,
  NLL, Brier, ECE, error detection, risk–coverage, reliability bins, paired image
  bootstrap intervals and inference time. No calibration fitting is performed.
- All **61 local tests pass**, including native continuation from identical weights
  with empty optimizer states, stochastic inference, frozen BatchNorm buffers,
  tied-score metrics and the pilot dry run. Slurm shell syntax passes.
- **Not submitted:** Hábrók currently disables interactive SSH/job submission for
  urgent security maintenance. File transfer alone cannot launch the pilot.
- [Recipe and commands](uncertainty-evaluation.md#implemented-pilot-v1).

## Next steps

- [x] Select the pinned source/destination and submit the CC12M download job.
- [x] Confirm all CC12M shards downloaded, verified and recorded in the final manifest.
- [x] Measure local reference-model input delivery on Hábrók.
- [x] Complete reserved-GPU larger-batch measurements and verify native updates.
- [x] Define fixed CC12M holdout and Karpathy validation/test preparation.
- [x] Generate CC12M/COCO manifests on Hábrók and pass remote CPU integration tests.
- [x] Submit seed 42 with serial checkpoint continuation.
- [x] Confirm CUDA/AMP check and full-model updates (24 completed epochs observed).
- [x] Complete paper-protocol ImageNet zero-shot evaluation of epoch 24.
- [ ] Audit duplicate images across CC12M splits and overlap with evaluation images.
- [ ] Compare ordinary RN50, existing spatial dropout and a smaller dropout intervention.
- [x] Fix baseline v1 batch, accumulation, optimizer and warmup recipe.
- [x] Freeze the two ordinary seeds and add a fixed recipe plus Slurm/resume template.
- [ ] Select and validate the third model before freezing its recipe.
- [ ] Train selected models and evaluate uncertainty across held-out tasks and datasets.

Keep future updates focused on **completed changes, findings, decisions, blockers,
next steps and evidence**. Reports under `runs/` are local and ignored by Git;
retain a separate results archive for sharing or submission.
