#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
base=outputs/mmrdr/baselines-v1/vlm
mkdir -p weights/mmrdr/vlm
if [[ ! -s "$base/data_lf/counts.json" ]]; then
    UV_CACHE_DIR=/data/lr/cache/uv uv run --offline --frozen --project benchmarks/mmrdr python -B benchmarks/mmrdr/prepare_vlm.py
fi
if ! tmux has-session -t '=mmrdr-vlm-download' 2>/dev/null; then
    tmux new-session -d -s mmrdr-vlm-download -c "$PWD" 'UV_CACHE_DIR=/data/lr/cache/uv uv run --project benchmarks/mmrdr --frozen --offline python -B benchmarks/mmrdr/vlm/download.py >>weights/mmrdr/vlm/download.log 2>&1'
fi
if ! tmux has-session -t '=mmrdr-vlm-queue' 2>/dev/null; then
    tmux new-session -d -s mmrdr-vlm-queue -c "$PWD" 'export UV_CACHE_DIR=/data/lr/cache/uv OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1; uv run --project benchmarks/mmrdr --frozen --offline python -B benchmarks/mmrdr/vlm/schedule_vlm.py >>outputs/mmrdr/baselines-v1/vlm/queue.log 2>&1'
fi
