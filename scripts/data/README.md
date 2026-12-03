# Dataset setup

Standalone download and preparation commands live in `scripts/data/`. Training
uses the installed package in `src/uncertainty_clip/`. Images, annotations and
manifests live under the dataset name, independently of the training library.
Run `uv sync --locked` before the examples.

## COCO 2017: one setup command

From the repository root:

```bash
uv run python scripts/data/setup_coco.py
```

This downloads and extracts the official caption annotations and train/validation
images, then writes the three training/evaluation CSVs. It requires `curl` for
downloading and otherwise uses only Python's standard library.

```text
data/coco/
├── images/
│   ├── train2017/
│   └── val2017/
├── annotations/
│   ├── captions_train2017.json
│   └── captions_val2017.json
├── manifests/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
└── .downloads/                 # Partial downloads and completion markers
```

The default root is `<repository>/data/coco`, including when the script is
invoked from another working directory. `--data-dir` changes the asset root and
the default manifest destination together. Use `--output` to override only the
manifest directory. When training with an external root, supply its manifests
through `--train-data` and `--val-data` or the corresponding environment variables.

```bash
# Set up everything at another location.
uv run python scripts/data/setup_coco.py --data-dir /scratch/datasets/coco

# Regenerate CSVs from existing images/annotations without network access.
uv run python scripts/data/setup_coco.py --skip-download

# Set up validation/test only; training images are not needed.
uv run python scripts/data/setup_coco.py --split val

# Add training images and its manifest later.
uv run python scripts/data/setup_coco.py --split train

# Print URLs and CSV destinations without changing anything.
uv run python scripts/data/setup_coco.py --dry-run
```

COCO train2017 supplies every training image. COCO val2017 is split using seed
42 into 1,000 validation and 4,000 test images. `--validation-size` overrides the
validation count. Each image gets one fixed caption. This is the existing custom
COCO 2017 protocol, not the Karpathy or all-caption retrieval benchmark.

CSV paths are absolute; rerun with `--skip-download` after moving the assets.
Missing images or captions fail preparation before replacing any existing CSVs.
Partial setup updates only the requested source split's CSVs. Raw assets and
existing CSVs are retained after download or preparation failures. A failure
while replacing completed CSVs can leave some splits updated; rerun after fixing
the underlying filesystem issue.

The full setup transfers roughly 19–20 GB. Allow about 40 GB of free disk space
for archives plus extracted images. Rerunning resumes partial downloads, skips
archives with completion markers, and regenerates manifests reproducibly.
Markers are not a full integrity check. If extracted files were removed or
modified, delete the corresponding `.done` marker under `.downloads/` and rerun.
ZIPs are deleted after successful extraction unless `--keep-archives` is set.
A corrupt ZIP remains available for inspection; remove it before downloading
again. Both caption JSONs are extracted even when selecting one image split;
detection, segmentation and keypoint annotations are not extracted.

The old `data/clip/` and `data/openclip/` CSV folders were duplicates and have been
consolidated into `data/coco/manifests/`. Migrating a CSV does not repair its old
absolute image paths. Run setup with the actual dataset root before training.

Downloads use the URLs on the [official COCO download page](https://cocodataset.org/#download).

## YFCC15M: original captions

The setup uses original captions and a pinned metadata snapshot from
[mehdidc/yfcc15m](https://huggingface.co/datasets/mehdidc/yfcc15m). Hugging Face's
own downloader handles metadata caching/resume. The metadata contains Flickr
URLs, so the images themselves are recovered from Flickr:

```bash
uv run python scripts/data/setup_yfcc15m.py
```

This processes the complete metadata CSV rather than sampling byte windows.
Metadata rows are streamed and image requests run in bounded batches. A set of
seen photo IDs is retained for deduplication, so memory still grows with unique
IDs. Images are cached under `data/yfcc15m/images/`; the result is
`data/yfcc15m/manifests/train.csv` plus a JSON report recording source, caption
selection, counts and skipped rows. Each valid original title/description is
cleaned and one is chosen deterministically using seed 42 and photo ID. This is
fixed caption selection, not epoch-wise resampling.

The metadata mirror and surviving Flickr downloads do not guarantee the full
14,829,396-image OpenAI subset. The report's actual counts define the recovered
training set. Missing/dead/corrupt images are skipped and counted. COCO exclusion
is optional via `--coco-archive`; there is no automatic content deduplication.
A full setup transfers substantial metadata and image data; no full download
was started while implementing these scripts.

```bash
# Prepare a small prefix of successful downloads for a pipeline check.
uv run python scripts/data/setup_yfcc15m.py --count 1000

# Preview destinations without downloads or writes.
uv run python scripts/data/setup_yfcc15m.py --dry-run

# Regenerate from cached metadata/images, with no network access.
uv run python scripts/data/setup_yfcc15m.py --skip-download

# Optional external root and COCO Flickr-ID exclusion.
uv run python scripts/data/setup_yfcc15m.py --data-dir /scratch/yfcc15m \
  --coco-archive /scratch/coco2017.tar
```

`--count` takes successful pairs in metadata order, not a random representative
sample. Omit it for all available pairs. A requested count that cannot be met
fails without replacing an earlier manifest. Reruns reuse valid local images
and retry missing ones. `--max-image-size 256` enables storage resizing; use a
new data root if changing resize settings. Absolute paths are the default.
`--relative-paths` supports portable archives, but OpenCLIP must then run with
the dataset root as its working directory. `--output` overrides the CSV path.

To append YFCC pairs to COCO training, put the mixed experiment's manifests in
their own output directory:

```bash
uv run python scripts/data/setup_coco.py --skip-download \
  --data-dir /scratch/coco --output data/coco-yfcc/manifests \
  --extra-train-csv /scratch/yfcc15m/manifests/train.csv
```

Existing cluster preparation uses `scripts/slurm/habrok_prepare_yfcc.sbatch`.
It now calls this setup command, explicitly writes its portable `manifest.csv`
and no longer uses approximate byte-window sampling. Existing archived samples
are retained by the launcher; newly generated prefix samples are a different
selection protocol from the previous sampler.

## ImageNet

`scripts/data/setup_imagenet.py` is a placeholder, as requested. It documents
that setup is deferred and exits unsuccessfully when run. It does not download,
extract, prepare or claim that ImageNet is ready.
