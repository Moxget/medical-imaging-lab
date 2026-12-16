#!/usr/bin/env bash
# Run a single unmodified author script with its own working directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
lab=$PWD
model=$1
key=$2
export CUDA_VISIBLE_DEVICES=$3
export UV_CACHE_DIR=/data/lr/cache/uv OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCH_HOME="$lab/weights/mmrdr" HF_HOME="$lab/weights/mmrdr/hf" HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
base="$lab/outputs/mmrdr/baselines-v1"
export YOUR_PATH="$base/splits"
case "$key" in
    OCT_grade) stem=dme_oct ;;
    CFP_grade) stem=grade_fp ;;
    UWF_grade) stem=grade_uwf ;;
    CFP_lesion) stem=lesion_fp ;;
    UWF_lesion) stem=lesion_uwf ;;
    *) exit 2 ;;
esac
project="$lab/benchmarks/mmrdr"
case "$model" in
    resnet) weight="$TORCH_HOME/hub/checkpoints/resnet50-0676ba61.pth"
            sha=0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a ;;
    vit) project="$project/vit"
         weight="$HF_HOME/hub/models--timm--vit_large_patch16_224.augreg_in21k_ft_in1k/snapshots/0930ab3308b84cb2ae091a4a80703c459412a4c7/model.safetensors"
         sha=109390825a5bada2864f1b74445a63d29c51ef079c349644bc98996c452f6cf1 ;;
    *) exit 2 ;;
esac
scripts="$lab/MMRDR_Evaluation/RETFound/scripts"
matches=("$scripts/${stem}_${model}"*.sh)
[[ ${#matches[@]} -eq 1 && -f ${matches[0]} ]]
script=${matches[0]}
mkdir -p "$base/$model"
dir="$base/$model/$key"
mkdir "$dir"
cd "$dir"
trap 'echo "$?" > exit.code' EXIT
exec > run.log 2>&1
date -u
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "YOUR_PATH=$YOUR_PATH"
echo "Script $script"
git -C "$lab/MMRDR_Evaluation" rev-parse HEAD
sha256sum "$script" "$project/uv.lock"
echo "$sha  $weight" | sha256sum -c -
export MPLCONFIGDIR="$dir/mpl"
ln -s "$lab/MMRDR_Evaluation/RETFound/main.py" main.py
uv run --project "$project" --frozen --offline bash -ex "$script"
test "$(wc -l < output_dir/*/task/log.txt)" -eq 100
test -s output_dir/*/task/metrics_test.csv
date -u
