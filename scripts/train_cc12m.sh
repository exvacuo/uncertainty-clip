#!/bin/bash
# cc12m-rn50-baseline-v2 — fixed baseline recipe, intended for a 96 GB GPU.
# Historical OpenCLIP RN50 recipe adapted to CC12M; convergence remains unvalidated.
set -euo pipefail
usage() {
    cat <<'HELP'
Usage: scripts/train_cc12m.sh --data-dir DIR --coco-val KARPATHY.json --name RUN [options]
Fixed cc12m-rn50-baseline-v2: RN50-quickgelu, physical batch 1024, 32 epochs.
Intended hardware: one 96 GB CUDA GPU. This launcher trains an ordinary baseline.
Allowed options: --data-dir, --coco-val, --name, --seed (42 or 43), --logs, --resume.
Use --help for this message. CLIP_PYTHON may select an existing Python environment.
Relative paths resolve from the repository root. Resume is explicit.
HELP
}
fail() { printf '%s\n' "$1" >&2; exit 2; }
forward=()
has_data=0 has_coco=0 has_name=0
while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --data-dir|--coco-val|--name|--seed|--logs|--resume)
            option=$1
            (($# >= 2)) || fail "Missing value for $option"
            value=$2
            shift 2 ;;
        --data-dir=*|--coco-val=*|--name=*|--seed=*|--logs=*|--resume=*)
            option=${1%%=*}
            value=${1#*=}
            shift ;;
        *) fail "Unsupported option: $1. This fixed baseline accepts only data/run options; use --help." ;;
    esac
    [[ -n "$value" && "$value" != --* ]] || fail "Missing value for $option"
    case "$option" in
        --data-dir) has_data=1 ;;
        --coco-val) has_coco=1 ;;
        --name) has_name=1 ;;
        --seed) [[ "$value" == 42 || "$value" == 43 ]] || fail "Baseline seed must be 42 or 43" ;;
    esac
    forward+=("$option" "$value")
done
((has_data && has_coco && has_name)) || fail "Required: --data-dir DIR --coco-val KARPATHY.json --name RUN"
cd "$(dirname "$0")/.."
if [[ -n "${CLIP_PYTHON:-}" ]]; then
    runner=("$CLIP_PYTHON")
else
    runner=(uv run --locked python)
fi
exec "${runner[@]}" -m uncertainty_clip.train \
    --model RN50-quickgelu --dataset-type auto --diagnostics \
    --epochs 32 --batch-size 1024 --accum-freq 1 --workers 8 \
    --opt adamw --lr 0.0005 --wd 0.1 \
    --beta1 0.9 --beta2 0.999 --eps 1e-8 \
    --warmup 10000 --lr-scheduler cosine \
    --device cuda --precision amp --seed 42 \
    --save-frequency 1 --save-most-recent --val-frequency 1 \
    --report-to tensorboard "${forward[@]}"
