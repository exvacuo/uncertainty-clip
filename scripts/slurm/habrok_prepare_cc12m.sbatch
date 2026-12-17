#!/bin/bash
#SBATCH --job-name=cc12m-download
#SBATCH --partition=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=12:00:00

set -euo pipefail
# Submit from the repository root; the downloader needs only Python 3.8+ and curl.
cd "${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
data_root="${CLIP_DATA_ROOT:-/scratch/$USER/clip/data}"
python="${CLIP_PYTHON:-python3}"
printf 'CC12M preparation on %s; job %s\n' "$(hostname)" "$SLURM_JOB_ID"
"$python" -u scripts/data/setup_cc12m.py \
    --data-dir "$data_root/cc12m" --workers 8 "$@"
