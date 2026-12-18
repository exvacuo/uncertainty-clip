# WebDataset and the CC12M data plan

Verified 12 December 2026. **Recommendation: download the existing CC12M TAR shards to Hábrók, keep them packed, and use OpenCLIP's native loader.** The reported allocation of 2.5 TB and one million files removes the need to stream the full corpus over the public internet every epoch. SSH access and a scratch filesystem reporting 2.5 T were checked on 17 December. The explicit file limit was not printed by the quota command; local full-RN50 benchmarks now show less than 1% input wait; see the [fixed recipe and measurements](training.md).

## What the format does

A WebDataset shard is a TAR archive containing many samples. Files belonging to one sample share a key:

```text
cc12m-train-0000.tar
  000000001.jpg    image bytes
  000000001.txt    caption
  000000001.json   metadata
  000000003.jpg
  000000003.txt
  000000003.json
```

Keep the TAR intact. Its internal entries do not each become a filesystem file/inode. TAR packaging does not itself resize or recompress images. Sequential archive reading reduces small-file metadata operations. WebDataset supports local files and remote streams; it is a storage/reading format, not a requirement to use remote hosting during training. See the [official format introduction](https://github.com/webdataset/webdataset#the-webdataset-format).

## Verified hosted sources

Sizes below sum TAR sizes from the live Hugging Face repository API, in decimal TB. These are stored-image releases, not estimates of downloading today's original URLs.

| Source | Files and size | Finding / decision |
| --- | --- | --- |
| [pixparse/cc12m-wds](https://huggingface.co/datasets/pixparse/cc12m-wds) | 2,176 TARs; 1,182,794,567,680 bytes (1.183 TB) | First choice. Publisher reports 10,968,539 recovered pairs. `_info.json` gives per-shard lengths. Native `.jpg`, `.txt`, `.json` confirmed. |
| [PumeTu/General-WebDataset](https://huggingface.co/datasets/PumeTu/General-WebDataset) | 2,176 TARs; same bytes | Backup mirror: all TAR filenames and published SHA256 hashes match pixparse exactly. Same corpus, not extra examples. |
| [laion/conceptual-captions-12m-webdataset](https://huggingface.co/datasets/laion/conceptual-captions-12m-webdataset) | 1,100 TARs; 1,244,033,466,880 bytes (1.244 TB) | Actual JPEG/caption/JSON pairs confirmed. No dataset card or authoritative total sample count found; preprocessing and complete coverage remain unverified. Secondary candidate. |
| [airesearch/General-WebDataset](https://huggingface.co/datasets/airesearch/General-WebDataset) | 1,146 TARs; 622,661,130,240 bytes | Incomplete mirror despite its copied card claiming 2,176 shards. Do not select as the full corpus. |
| [Official Google CC12M](https://github.com/google-research-datasets/conceptual-12m#download) | URL/caption TSV, plus image hashes | Metadata, not hosted pixels. Recovering images now encounters dead links. |
| [RISys-Lab/CC12M-original](https://huggingface.co/datasets/RISys-Lab/CC12M-original) | Caption/annotation Parquet | Explicitly excludes raw images; points users to pixparse for pixels. |

The pixparse publisher resized images whose shortest edge exceeded 512 pixels to a shortest edge of 512. Preserve those hosted JPEG bytes; this is not a pristine original-resolution web crawl. The nominal CC12M dataset has 12.4 million pairs, so report the recovered release count rather than calling our downloaded corpus exactly 12 million. The [publisher card and metadata](https://huggingface.co/datasets/pixparse/cc12m-wds/blob/796118f2eabdb9984f23f7f15d1e74d388612fc6/_info.json) specify this release.

**Rights:** CC means Conceptual Captions, not Creative Commons. A third-party image mirror does not establish a blanket license for every image. Google's [FAQ](https://github.com/google-research-datasets/conceptual-12m#faqs) explains that Google does not own the images and therefore distributes URLs rather than pixels. Record source terms and attribution; do not claim CC12M avoids image-rights limitations.

## From disk to training

```mermaid
flowchart LR
  A[Hosted CC12M TARs] -->|One download| B[Hábrók: local TAR shards]
  B --> C[Shuffle shard order / assign workers]
  C --> D[Read image-caption pairs]
  D --> E[Per-worker sample shuffle buffer in RAM]
  E --> F[Decode, augment, tokenize]
  F --> G[Physical batches: e.g. 128 pairs]
  G --> H[CLIP loss and optimizer updates]
```

- **Shard:** disk packaging; roughly 5,000 pairs on average in the pixparse release.
- **Shuffle buffer:** a bounded pool of individual encoded samples in each worker's RAM. Randomly emit an example, remove it, and replenish from the incoming stream. This mixes nearby shards, not all 11 million examples uniformly at once.
- **Physical batch:** examples processed together by the GPU. It is independent of shard size.
- **Effective contrastive batch:** the examples included in the contrastive comparison; native OpenCLIP accumulation can enlarge it, with extra computation. Ordinary gradient accumulation alone does not enlarge the negative pool.

OpenCLIP 3.2.0 already implements shard assignment, buffering, decoding and batching. Its default sample buffer is 5,000 with an initial fill of 1,000 per worker, before image decoding; RAM also includes decoded prefetched batches. More workers multiply memory use. No custom buffer or training loop is needed. With shard resampling disabled, shards are traversed without replacement, but worker/full-batch epoch rounding can still repeat or omit samples; do not promise exactly-once coverage from the word “epoch.” See the [pinned native loader](https://github.com/mlfoundations/open_clip/blob/v3.2.0/src/open_clip_train/data.py).

## Reproducible preparation command

Implementation: [setup_cc12m.py](../scripts/data/setup_cc12m.py). The script lives
in this repository and runs on either the workstation or Hábrók. The full
download completed on 17 December as job **35869091** (exit 0). All 2,176 TARs
passed SHA-256 verification; no partial downloads remain. The exact deployed
scripts are snapshotted on Hábrók.

```bash
# Inspect without network access or file changes.
uv run python scripts/data/setup_cc12m.py --dry-run

# Download all pinned shards only when deliberately invoked.
uv run python scripts/data/setup_cc12m.py --data-dir /allocated/path/cc12m --workers 8

# Optional selected-shard download; not a representative training experiment.
uv run python scripts/data/setup_cc12m.py --data-dir /allocated/path/cc12m --shards 0 1

# Offline full checksum verification of that same selection.
uv run python scripts/data/setup_cc12m.py --data-dir /allocated/path/cc12m --shards 0 1 --skip-download --verify
```

- Downloads directly with resumable `curl`; no full Hugging Face cache copy or extraction.
- Pins the audited revision, expected 2,176 shards, byte totals and publisher counts.
- Saves `source.json` with each SHA-256/size/count; verifies downloads before publication.
- Saves `manifests/dataset.json` only once every selected shard is verified. It contains exact
  selected paths, reported sample count and native `openclip_args`.
- Existing corrupt files are preserved and rejected. Unfinished downloads remain `.part`.
- Defaults to four download workers and a 50 GB free-space reserve. Filesystem free
  space is not necessarily the user's quota; check the quota independently.
- Reruns trust verification receipts when file size/timestamps are unchanged;
  `--verify` forces a fresh checksum. `--skip-download` uses cached metadata offline.
- Like COCO/YFCC, accepts `--data-dir`, `--manifest-dir`, `--workers`,
  `--skip-download` and `--dry-run`. Custom manifests are always a directory,
  selected with `--manifest-dir`.

## Deployment steps

1. Check actual disk/file quotas and permitted transfer location. Pin pixparse revision `796118f2eabdb9984f23f7f15d1e74d388612fc6`.
2. Download TARs directly into the final dataset directory; retain `_info.json`, revision and expected hashes. Resume partial transfers. Keep Hugging Face caches and partial files on the allocated storage and account for their space.
3. Validate downloaded file sizes/hashes and image-caption readability; record corrupt/skipped sample counts. Do not extract millions of images or create a second complete copy.
4. Pass these native data arguments alongside a separately reviewed training recipe:

   ```text
   --dataset-type webdataset
   --train-data '/allocated/path/cc12m/cc12m-train-{0000..2175}.tar'
   --train-num-samples 10968539
   ```

5. If any samples/shards are excluded for validation or overlap removal, regenerate the manifest/count and use the revised count. CC12M's release has no separate validation split. Keep COCO validation/test roles explicit and audit overlap before final evaluation.
6. Local full-RN50 throughput has now been measured successfully; sustained full-run behaviour remains to be verified. Earlier public-network streaming reached only about 23.6 pairs/s in [one workstation test](../runs/workstation-benchmark-20261204/cc12m-b128-uncapped.json); that is evidence against relying on that measured remote path, not a measurement of Hábrók local TAR performance.

The TARs use about 1.183 TB and 2,176 filesystem files, leaving approximately 1.317 TB of a decimal 2.5 TB allocation for evaluation data, checkpoints, staging and other usage. Reserve real headroom and check quota units/current usage. TARs do not solve insufficient byte capacity, only file count and access-pattern problems.

At a sustained aggregate 25 / 50 / 100 MB/s, the data-only transfer takes approximately 13.1 / 6.6 / 3.3 hours. These are arithmetic scenarios, not measured Hábrók download times; retries and verification add time.

### Hábrók concurrency check — 17 December

Short bounded HTTP-range reads from the pinned CC12M source into scratch on
`gpu1.hb.hpc.rug.nl`, two ten-second trials per setting:

| Concurrent downloads | Trial rates (decimal MB/s) | Mean MB/s |
| --- | --- | ---: |
| 1 | 41.5 / 55.0 | 48.3 |
| 2 | 75.2 / 87.2 | 81.2 |
| 4 | 92.2 / 96.6 | 94.4 |
| 8 | 110.9 / 109.7 | 110.3 |

**Eight was the fastest setting tested**, about 17% above four. Use `--workers 8`
on this measured route; the common script default stays four. This is not a
proof of optimal concurrency or sustained full-corpus speed. The ranges were
64 MiB each, trial order was reversed for the second pass, and rates include
connection setup and scratch writes but exclude checksum hashing. Requests still
in flight at the deadline were stopped; valid partial-response bytes count in
the rates. No unexpected HTTP failures were observed.

The probe transferred about 6.7 GB, removed all temporary range files, retained
no complete shard, used no GPU and did not start dataset preparation. At the
measured eight-worker rate, payload-only arithmetic is roughly three hours for
the release; a full download plus verification may differ.
[Raw report](../runs/habrok-concurrency-20261217/report.json),
[executed probe](../runs/habrok-concurrency-20261217/benchmark.py).

This delivery route has external precedent: [MLCommons' text-to-image benchmark instructions](https://github.com/mlcommons/training/blob/master/text_to_image/README.md) download the pixparse release before preparing their benchmark subset. Their task and preprocessing differ from ours; this supports the source's practical use, not a CLIP accuracy claim. An [HPC I/O thesis](https://hps.vi4io.org/_media/research/theses/abdullah_amawi_optimizing_i_o_performance_of_scalable_ml_workflows_in_hpc_systems.pdf) also studies CC12M and WebDataset specifically in relation to small-file/inode constraints. Its reported dataset size is a different preparation and should not replace this release's measured bytes.

## ZIP fallback and open checks

- If a preferred release exists only as ZIP: download one bounded chunk, read members directly, copy original image bytes and captions into a temporary TAR, validate it, atomically publish it, then remove the completed staging ZIP. Never materialize the whole loose-image tree or retain two full corpus copies.
- Historical YFCC compression preparation resized/re-encoded images. That experiment is no longer an active setup command; do not reuse that behavior for byte-preserving CC12M preparation.
- Full download/verification completed; the final manifest is published. A bounded
  tiny-CLIP CPU check passed with native local-TAR training and CSV validation for
  ordinary/dropout conditions. No full model pretraining was started. Image-overlap
  audit and full RN50 local-input throughput remain pending. See [training audit](training.md).

## Audit record

The compact [machine-readable source audit](assets/cc12m-source-audit.json) records the verified revisions, counts, bytes, full mirror hash comparison, bounded pixel probes and remaining limitations.

The check used [repository metadata with file sizes and LFS SHA256 values](https://huggingface.co/api/datasets/pixparse/cc12m-wds?blobs=true), not the limited dataset viewer's estimated row count. HTTP range reads of at most 2 MiB from the first pixparse and LAION archives confirmed actual JPEG headers and paired text/JSON without saving a shard. This establishes access/schema, not complete-corpus integrity or sustained throughput.

Pinned alternative revisions: PumeTu `61d9608766ead8472f5b130fdfdc26b488e94472`; LAION `12cbcaa8bbf2fbda7bc213e611d1a269b48ab5c9`; airesearch `53193cfbd13cb840bf29eca1b80354c979e1a046`. Counts/hash comparisons can be reproduced through each repository's `/api/datasets/{owner}/{name}?blobs=true` response.

## Full RN50 local-data check

The reference RN50-quickgelu and current dropout model completed clean GPU
benchmark runs on Hábrók’s L40S using these local TARs. Throughput was 504.5/468.3
pairs/s, with about 0.4% exposed input wait. This is stronger evidence than the
older tiny-model compatibility check, though still a short window. The reserved RTX PRO 6000 benchmark also completed all eight conditions, with
0.06–0.45% input wait and finite native updates in both encoders. Larger batches
up to 1,024 loaded successfully; VRAM headroom remains a separate choice.
[Evidence and parameters](training.md).
