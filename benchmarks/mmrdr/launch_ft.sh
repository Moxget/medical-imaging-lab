#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
session=mmrdr-ft
jobs=(OCT_grade CFP_grade UWF_grade CFP_lesion UWF_lesion)
UV_CACHE_DIR=/data/lr/cache/uv uv run --offline --frozen --project benchmarks/mmrdr python -B benchmarks/mmrdr/prepare_suite.py
if tmux has-session -t "=$session" 2>/dev/null; then exit 1; fi
for gpu in 2 3 4 5 6; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    (( free > 22000 )) || exit 1
done
for i in "${!jobs[@]}"; do
    key=${jobs[i]}
    cmd=(bash benchmarks/mmrdr/ft_queue.sh "$key" "$((i+2))")
    if ((i == 0)); then
        tmux new-session -d -s "$session" -n "$key" -c "$PWD" "${cmd[@]}"
    else
        tmux new-window -d -t "$session:" -n "$key" -c "$PWD" "${cmd[@]}"
    fi
done
tmux list-windows -t "$session"
