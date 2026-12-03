#!/bin/bash
#SBATCH --job-name=clip-yfcc500k-prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=8G
#SBATCH --time=05:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="/scratch/$USER/clip"
count=${1:-500000}
dataset=yfcc500k
options=()
if [[ "$count" == 1000000 ]]; then
    dataset=yfcc1m
    options=(--max-image-size 256)
elif [[ "$count" != 500000 ]]; then
    echo "Expected 500000 or 1000000 pairs" >&2
    exit 2
fi
work="${TMPDIR:?Slurm did not set TMPDIR}/clip-yfcc-$SLURM_JOB_ID"
archive="$root/$dataset.tar"
if [[ -s "$archive" ]]; then
    echo "Using existing $archive"
    exit 0
fi

.venv/bin/python -u scripts/data/setup_yfcc15m.py \
    --coco-archive "$root/coco2017.tar" --data-dir "$work" --output "$work/manifest.csv" --relative-paths \
    --count "$count" --workers 32 ${options[@]+"${options[@]}"}
temporary="$archive.$SLURM_JOB_ID.part"
trap 'rm -f -- "$temporary"' EXIT
tar -cf "$temporary" -C "$work" manifest.csv images
mv -- "$temporary" "$archive"
echo "Archived $count YFCC pairs to $archive"
