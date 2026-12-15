#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
key=$1
gpu=$2
exec >> "outputs/mmrdr/baselines-v1/$key.queue.log" 2>&1
for model in resnet vit; do
    if [[ $model == vit ]]; then
        echo "Waiting for verified timm weights"
        for ((i=0;i<720;i++)); do
            if [[ -f weights/mmrdr/hf/hub/models--timm--vit_large_patch16_224.augreg_in21k_ft_in1k/snapshots/0930ab3308b84cb2ae091a4a80703c459412a4c7/model.safetensors ]]; then break; fi
            sleep 30
        done
    fi
    date -u
    echo "Starting $model $key"
    bash benchmarks/mmrdr/finetune_job.sh "$model" "$key" "$gpu" || echo "$model $key exit $?"
done
