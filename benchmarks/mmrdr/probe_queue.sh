#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
model=$1
export CUDA_VISIBLE_DEVICES=$2 UV_CACHE_DIR=/data/lr/cache/uv
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
case "$model" in
    keepfit) weight="weights/mmrdr/KeepFIT (50%flair+MM).pth" ;;
    flair) weight=weights/mmrdr/flair_resnet.pth ;;
    *) exit 2 ;;
esac
base=outputs/mmrdr/baselines-v1
mkdir "$base/$model"
exec > "$base/$model.queue.log" 2>&1
trap 'echo "$?" > "$base/$model/exit.code"' EXIT
date -u
echo "Waiting for $weight"
for ((i=0;i<720;i++)); do
    if [[ -f $weight ]]; then break; fi
    sleep 30
done
uv run --offline --frozen --project benchmarks/mmrdr python -B benchmarks/mmrdr/check_probe.py "$weight"
failed=0
for mod in OCT CFP UWF; do
    date -u
    echo "Starting $model $mod"
    uv run --offline --frozen --project benchmarks/mmrdr/lp bash benchmarks/mmrdr/probe_job.sh "$model" "$mod" || failed=1
done
exit "$failed"
