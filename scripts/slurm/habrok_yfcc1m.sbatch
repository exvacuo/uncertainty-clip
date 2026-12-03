#!/bin/bash
#SBATCH --job-name=clip-rn50-yfcc1m
#SBATCH --gpus-per-node=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="/scratch/$USER/clip"
work="${TMPDIR:?Slurm did not set TMPDIR}/clip-$SLURM_JOB_ID"
python="$SLURM_SUBMIT_DIR/.venv/bin/python"
mkdir -p "$work/coco" "$work/yfcc"
tar -xf "$root/coco2017.tar" -C "$work/coco"
tar -xf "$root/yfcc1m.tar" -C "$work/yfcc"
"$python" scripts/data/setup_coco.py --skip-download --data-dir "$work/coco" --output "$work/csv"
cd "$work/yfcc"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
srun --chdir="$work/yfcc" "$python" -u -m open_clip_train.main \
    --model RN50-quickgelu --seed 42 --epochs 32 \
    --train-data "$work/yfcc/manifest.csv" --val-data "$work/csv/validation.csv" \
    --dataset-type csv --csv-separator , --csv-img-key filepath --csv-caption-key title \
    --batch-size 128 --accum-freq 8 --workers 4 \
    --device cuda --precision amp --lr 5e-4 --wd 0.1 --warmup 2000 \
    --lr-scheduler cosine --grad-clip-norm 1.0 \
    --logs "$root/runs/openclip" --name rn50-quickgelu-yfcc1m-b1024-seed42 \
    --report-to tensorboard --save-frequency 0 --save-most-recent --resume latest
