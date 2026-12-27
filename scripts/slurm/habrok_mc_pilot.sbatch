#!/bin/bash
#SBATCH --job-name=rn50-mc-pilot
#SBATCH --partition=gpushort
#SBATCH --gpus-per-node=rtx_pro_6000:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
python="${CLIP_PYTHON:-$PWD/.venv/bin/python}"
data="${CLIP_DATA_ROOT:-/scratch/$USER/clip/data}"
logs="${CLIP_PILOT_LOGS:-/scratch/$USER/clip/pilots}"
"$python" -u scripts/run_mc_pilot.py --data-dir "$data/cc12m" \
    --initial-checkpoint "/scratch/$USER/clip/runs/cc12m-rn50-v2-s42/checkpoints/epoch_32.pt" \
    --imagenet-val "$data/imagenet/val" --logs "$logs" "$@"
