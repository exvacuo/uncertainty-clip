#!/bin/bash
#SBATCH --job-name=clip-openclip
#SBATCH --gpus-per-node=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --time=04:00:00

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
root="/scratch/$USER/clip"
work="${TMPDIR:?Slurm did not set TMPDIR}/clip-$SLURM_JOB_ID"
data_args=(--data-dir "$work/coco" --output "$work/csv")
case "${1:?Choose rn50, vit-coco, or vit-yfcc}" in
    rn50)
        model=RN50
        name=rn50-seed42
        epochs=40
        test -r "$root/runs/openclip/$name/checkpoints/epoch_latest.pt"
        ;;
    vit-coco|vit-yfcc)
        model=ViT-S-32
        name=vit-s32-${1#vit-}-seed42
        epochs=20
        if [[ "$1" == vit-yfcc ]]; then
            epochs=14
            mkdir -p "$work/yfcc"
            tar -xf "$root/yfcc50k.tar" -C "$work/yfcc"
            data_args+=(--extra-train-csv "$work/yfcc/manifest.csv")
        fi
        ;;
    *) echo "Expected rn50, vit-coco, or vit-yfcc" >&2; exit 2 ;;
esac

mkdir -p "$work/coco"
tar -xf "$root/coco2017.tar" -C "$work/coco"
.venv/bin/python utilities/prepare_data.py "${data_args[@]}"

srun .venv/bin/python -u -m open_clip_train.main \
    --model "$model" --seed 42 --epochs "$epochs" --batch-size 128 --workers 4 \
    --train-data "$work/csv/train.csv" --val-data "$work/csv/validation.csv" \
    --dataset-type csv --csv-separator , --csv-img-key filepath --csv-caption-key title \
    --device cuda --precision amp --lr 5e-4 --wd 0.2 --warmup 20 \
    --lr-scheduler cosine --grad-clip-norm 1.0 \
    --logs "$root/runs/openclip" --name "$name" --report-to tensorboard \
    --save-frequency 1 --save-most-recent --resume latest
