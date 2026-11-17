#!/bin/bash
#SBATCH --job-name=clip-rn50
#SBATCH --gpus-per-node=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=04:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="/scratch/$USER/clip"
work="${TMPDIR:?Slurm did not set TMPDIR}/clip"
mkdir -p "$work/coco"
tar -xf "$root/coco2017.tar" -C "$work/coco"
.venv/bin/python utilities/prepare_data.py --data-dir "$work/coco" --output "$work/csv"

srun .venv/bin/python -u -m open_clip_train.main \
    --model RN50 --seed 42 --epochs 20 --batch-size 128 --workers 4 \
    --train-data "$work/csv/train.csv" --val-data "$work/csv/validation.csv" \
    --dataset-type csv --csv-separator , --csv-img-key filepath --csv-caption-key title \
    --device cuda --precision amp --lr 5e-4 --wd 0.2 --warmup 20 \
    --lr-scheduler cosine --grad-clip-norm 1.0 \
    --logs "$root/runs/openclip" --name rn50-seed42 --report-to tensorboard \
    --save-frequency 1 --save-most-recent --resume latest
