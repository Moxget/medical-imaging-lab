#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
session=mmrdr-lp
if tmux has-session -t "=$session" 2>/dev/null; then exit 1; fi
for gpu in 1 7; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free > 22000 )) || exit 1
done
UV_CACHE_DIR=/data/lr/cache/uv uv run --offline --frozen --project benchmarks/mmrdr python -B benchmarks/mmrdr/prepare_suite.py
tmux new-session -d -s "$session" -n keepfit -c "$PWD" bash benchmarks/mmrdr/probe_queue.sh keepfit 1
tmux new-window -d -t "$session:" -n flair -c "$PWD" bash benchmarks/mmrdr/probe_queue.sh flair 7
tmux list-windows -t "$session"
