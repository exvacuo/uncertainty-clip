#!/bin/bash
#SBATCH --job-name=clip-imagenet
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
python="${CLIP_PYTHON:-$PWD/.venv/bin/python}"
checkpoint="${1:?Provide an immutable epoch_N.pt checkpoint}"
name="${2:-imagenet-${SLURM_JOB_ID}}"
validation="${CLIP_IMAGENET_VAL:-/scratch/$USER/clip/data/imagenet/val}"
[[ -x "$python" && -f "$checkpoint" && -d "$validation" ]] || {
    echo 'Missing Python environment, checkpoint or prepared ImageNet validation folder' >&2
    exit 2
}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
"$python" -m uncertainty_clip.imagenet \
    --model RN50-quickgelu --resume "$checkpoint" \
    --imagenet-val "$validation" --zeroshot-frequency 1 \
    --batch-size 128 --workers 4 --device cuda --precision fp32 \
    --seed 42 --report-to tensorboard \
    --logs "${CLIP_EVAL_LOGS:-/scratch/$USER/clip/evaluations}" --name "$name"
