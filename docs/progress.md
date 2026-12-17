# Project progress

Updated **17 December 2026**.

## Current status

- **Goal:** uncertainty estimation for CLIP, followed by calibration that can
  transfer to new datasets and tasks.
- **Models:** RN50 with native OpenCLIP; intended suite is two ordinary models
  and one validated MC Dropout variant. Each run uses the native training
  entrypoint with explicit settings; the automatic ensemble launcher was removed.
- **Dataset:** CC12M alone, stored locally as WebDataset TAR shards on Hábrók.
- **Infrastructure:** Hábrók SSH access restored; scratch reports a 2.5 T
  filesystem. The reported one-million-file allowance was not explicitly printed
  by the quota command.
- **Preparation:** CC12M download is running on Hábrók as job **35869091**,
  with eight workers writing native TARs to `/scratch/s5840767/clip/data/cc12m`.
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
- **36 tests passed**, covering shared dataset interfaces, native training/resume
  and local data fixtures.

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

Evidence: [full-COCO report](../runs/rn50-mc-fullcoco20-35239750/report.json),
[MC100 report](../runs/rn50-mc100-fullcoco20-35239750/report.json),
[method and literature](mc-dropout.md).

### Data and training pipeline

- Selected CC12M release: **10,968,539 reported pairs, 2,176 TARs, 1.183 TB**.
  PumeTu matches the pixparse shard filenames/published hashes; LAION is another
  pixel-hosting candidate; airesearch is incomplete.
- Keep TARs packed to satisfy the file quota. Additional compression is not
  necessary for the selected release to fit the reported allocation.
- Hosted training compatibility passed, but the tested public-network route
  showed substantial input waiting. Local-shard delivery remains unmeasured.
- Compression tests evaluated pretrained-model inference only. They do not
  establish compression's effect on training quality.
- Physical batch 128 fitting VRAM does not justify choosing global batch 128.
  Effective contrastive batch 1,024 was benchmarked using native accumulation;
  dropout-mask and BatchNorm semantics still need validation.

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

## Next steps

- [x] Select the pinned source/destination and submit the CC12M download job.
- [ ] Confirm download completion and final checksum manifest; measure local input delivery on Hábrók.
- [ ] Define disjoint validation/test splits and train/evaluation overlap checks.
- [ ] Compare ordinary RN50, existing spatial dropout and a smaller dropout intervention.
- [ ] Resolve the final batch, accumulation, optimizer and warmup recipe.
- [ ] Freeze explicit configurations for two ordinary runs and the selected dropout variant.
- [ ] Train selected models and evaluate uncertainty across held-out tasks and datasets.

Keep future updates focused on **completed changes, findings, decisions, blockers,
next steps and evidence**. Reports under `runs/` are local and ignored by Git;
retain a separate results archive for sharing or submission.
