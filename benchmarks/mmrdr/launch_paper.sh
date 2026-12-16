#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
session=${1:-mmrdr-v1}
[[ $session =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
root="$PWD/outputs/mmrdr/$session"
if tmux has-session -t "=$session" 2>/dev/null || [[ -e $root ]]; then
    echo "Existing session or output directory: $session" >&2
    exit 1
fi
(cd ../multi-data/MMRDR/dataset && sha256sum -c "$OLDPWD/benchmarks/mmrdr/v1.sha256")
jobs=(OCT_grade CFP_grade UWF_grade CFP_lesion UWF_lesion)
gpus=(2 3 4 5 6)
for gpu in "${gpus[@]}"; do
    free=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 22500 )); then echo "GPU $gpu busy" >&2; exit 1; fi
done
mkdir "$root"
git rev-parse HEAD > "$root/revision.txt"
for i in "${!jobs[@]}"; do
    key=${jobs[i]}
    cmd=(bash benchmarks/mmrdr/paper_job.sh "$root" "${key%_*}" "${key#*_}" "${gpus[i]}")
    if ((i == 0)); then
        tmux new-session -d -s "$session" -n "$key" -c "$PWD" "${cmd[@]}"
    else
        tmux new-window -d -t "$session:" -n "$key" -c "$PWD" "${cmd[@]}"
    fi
done
tmux new-window -d -t "$session:" -n report -c "$PWD" benchmarks/mmrdr/.venv/bin/python -B benchmarks/mmrdr/paper_report.py "$root" --watch
tmux list-windows -t "$session"
echo "$root"
