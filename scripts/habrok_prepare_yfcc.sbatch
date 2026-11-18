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
work="${TMPDIR:?Slurm did not set TMPDIR}/clip-yfcc-$SLURM_JOB_ID"
archive="$root/yfcc500k.tar"
if [[ -s "$archive" ]]; then
    echo "Using existing $archive"
    exit 0
fi

.venv/bin/python -u utilities/prepare_yfcc.py \
    --coco-archive "$root/coco2017.tar" --output "$work" \
    --count 500000 --metadata-ranges 40 --workers 32
temporary="$archive.$SLURM_JOB_ID.part"
trap 'rm -f -- "$temporary"' EXIT
tar -cf "$temporary" -C "$work" manifest.csv images
mv -- "$temporary" "$archive"
echo "Archived 500,000 YFCC pairs to $archive"
