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
python="$SLURM_SUBMIT_DIR/.venv/bin/python"
logs="$root/runs/openclip"
train_csv="$work/csv/train.csv"
val_csv="$work/csv/validation.csv"
data_args=(--data-dir "$work/coco" --output "$work/csv")

run_openclip() {
    srun "$python" -u -m open_clip_train.main \
        --seed 42 --batch-size 128 --workers 4 --val-data "$val_csv" \
        --dataset-type csv --csv-separator , --csv-img-key filepath --csv-caption-key title \
        --device cuda --precision amp --lr 5e-4 --wd 0.2 --warmup 20 \
        --lr-scheduler cosine --grad-clip-norm 1.0 \
        --logs "$logs" --report-to tensorboard \
        --save-frequency 1 --save-most-recent --resume latest "$@"
}

case "${1:?Choose an OpenCLIP experiment}" in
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
    rn50-openai|rn50-yfcc15m-reference|rn50-coco-control|rn50-yfcc50k|rn50-yfcc500k)
        model=RN50
        name="$1-seed42"
        epochs=15
        ;;
    *) echo "Unknown OpenCLIP experiment: $1" >&2; exit 2 ;;
esac

mkdir -p "$work/coco"
tar -xf "$root/coco2017.tar" -C "$work/coco"
"$python" scripts/data/setup_coco.py --skip-download "${data_args[@]}"

case "$1" in
    rn50-openai)
        run_openclip --model RN50 --name "$name" --pretrained openai
        ;;
    rn50-yfcc15m-reference)
        run_openclip --model RN50-quickgelu --name "$name" --pretrained yfcc15m
        ;;
    rn50-coco-control|rn50-yfcc50k|rn50-yfcc500k)
        pretrain="$name-pretrain"
        pretrain_csv="$train_csv"
        pretrain_epochs=25
        validation_frequency=1
        if [[ "$1" == rn50-yfcc* ]]; then
            dataset=${1#rn50-}
            mkdir -p "$work/$dataset"
            tar -xf "$root/$dataset.tar" -C "$work/$dataset"
            # OpenCLIP's CSV loader resolves relative image paths from its working directory.
            cd "$work/$dataset"
            pretrain_csv="$work/$dataset/manifest.csv"
            pretrain_epochs=6
            if [[ "$dataset" == yfcc50k ]]; then
                pretrain_epochs=60
                validation_frequency=10
            fi
        fi
        final="$logs/$pretrain/checkpoints/epoch_$pretrain_epochs.pt"
        if [[ ! -s "$final" ]]; then
            run_openclip --model RN50 --name "$pretrain" --train-data "$pretrain_csv" \
                --epochs "$pretrain_epochs" --val-frequency "$validation_frequency" --save-frequency 0
        fi
        cd "$SLURM_SUBMIT_DIR"
        run_openclip --model RN50 --name "$name" --train-data "$train_csv" \
            --epochs "$epochs" --pretrained "$final"
        ;;
    *)
        run_openclip --model "$model" --name "$name" --train-data "$train_csv" --epochs "$epochs"
        ;;
esac
