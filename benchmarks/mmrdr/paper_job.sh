#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
root=$1
mod=$2
task=$3
export CUDA_VISIBLE_DEVICES=$4
export UV_CACHE_DIR=/data/lr/cache/uv OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export MMRDR_DATA="$PWD/../multi-data/MMRDR/dataset"
key=${mod}_${task}
args=()
if [[ $task == lesion ]]; then args+=(--lesion); fi
exec > >(tee -a "$root/$key.console.log") 2>&1
trap 'rc=$?; echo "$rc" > "$root/$key.exit"; date -u' EXIT
date -u
echo "GPU $CUDA_VISIBLE_DEVICES $key"
uv run --offline --frozen --project benchmarks/mmrdr python -B benchmarks/mmrdr/run.py \
    "$mod" --full --run-dir "$root/$key" "${args[@]}"
