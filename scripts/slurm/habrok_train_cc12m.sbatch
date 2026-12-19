#!/bin/bash
#SBATCH --job-name=cc12m-rn50-v2
#SBATCH --partition=gpulong
#SBATCH --gpus-per-node=rtx_pro_6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=2-23:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
seed="${1:-42}"
case "$seed" in 42|43) ;; *) echo "Choose baseline seed 42 or 43" >&2; exit 2 ;; esac
export CLIP_PYTHON="${CLIP_PYTHON:-$PWD/.venv/bin/python}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -x "$CLIP_PYTHON" ]]; then
    echo "Prepare the environment with uv sync --locked before submitting" >&2
    exit 2
fi
data_root="${CLIP_DATA_ROOT:-/scratch/$USER/clip/data}"
validation="${CLIP_COCO_VAL:-$data_root/coco/manifests/karpathy-val.json}"
if [[ ! -f "$validation" ]]; then
    echo "Prepare the fixed COCO validation manifest first: $validation" >&2
    exit 2
fi
if [[ ! -f "$data_root/cc12m/manifests/split.json" ]]; then
    echo "Prepare the fixed CC12M holdout with scripts/data/split_cc12m.py first" >&2
    exit 2
fi
bash scripts/train_cc12m.sh \
    --data-dir "$data_root/cc12m" --coco-val "$validation" \
    --name "cc12m-rn50-v2-s$seed" --seed "$seed" \
    --logs "${CLIP_LOGS:-/scratch/$USER/clip/runs}" --resume latest
