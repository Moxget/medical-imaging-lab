#!/usr/bin/env bash
# This script runs inside the locked Python 3.8 uv environment.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
lab=$PWD
model=$1
mod=$2
case "$mod" in
    OCT) prefix=oct ;;
    CFP) prefix=fp ;;
    UWF) prefix=uwf ;;
    *) exit 2 ;;
esac
case "$model" in
    keepfit) weights="KeepFIT (50%flair+MM).pth" ;;
    flair) weights=flair_resnet.pth ;;
    *) exit 2 ;;
esac
base="$lab/outputs/mmrdr/baselines-v1"
src="$lab/MMRDR_Evaluation/KeepFIT"
export YOUR_PATH="$base/splits"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
dir="$base/$model/$mod"
mkdir "$dir"
cd "$dir"
trap 'echo "$?" > exit.code' EXIT
exec >run.log 2>&1
export MPLCONFIGDIR="$dir/mpl" MPLBACKEND=Agg
script="$src/scripts/do_train_${prefix}_${model}.sh"
date -u
echo "GPU $CUDA_VISIBLE_DEVICES / $YOUR_PATH"
git -C "$src" rev-parse HEAD
sha256sum "$script" "$lab/benchmarks/mmrdr/lp/uv.lock" "$lab/weights/mmrdr/$weights"
mkdir -p emilyalsentzer local_data/dataframes/transferability
ln -s "$src/main_transferability.py" main_transferability.py
ln -s "$lab/weights/mmrdr/Bio_ClinicalBERT" emilyalsentzer/Bio_ClinicalBERT
ln -s "$lab/weights/mmrdr/$weights" "$weights"
ln -s "$YOUR_PATH/$mod" local_data/dataframes/transferability/classification
# Capture each successful invocation before the next lesion starts.
python3() {
    local label=grade prev="" arg
    for arg in "$@"; do
        if [[ "$prev" == --target_lesion ]]; then label=$arg; fi
        prev=$arg
    done
    [[ ! -e "$label.npy" ]]
    date -u
    printf 'python3 %q ' "$1"
    printf '%q ' "${@:2}"
    echo
    command python3 "$@"
    local predictions=(res_[0-9]*.npy)
    [[ ${#predictions[@]} == 1 && -s ${predictions[0]} ]]
    mv -- "${predictions[0]}" "$label.npy"
    echo "Completed $label"
}
source "$script"
test -s grade.npy
if [[ "$mod" != OCT ]]; then
    for label in MA HE IH VB-IRMA NVM VH RD; do test -s "$label.npy"; done
fi
date -u
