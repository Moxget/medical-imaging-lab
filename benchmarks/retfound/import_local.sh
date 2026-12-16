#!/usr/bin/env bash
# Import only complete model files and links to existing dataset splits.
set -euo pipefail
cd "$(dirname "$0")/../.."
src=${1:-/data/lr/inspiration/RETFound}
test -f RETFound/main_finetune.py && test -d "$src/weights" || exit 1
exclude=$(git -C RETFound rev-parse --path-format=absolute --git-path info/exclude)
for entry in /weights /Data_split; do
    grep -qxF "$entry" "$exclude" || printf '\n%s\n' "$entry" >> "$exclude"
done
mkdir -p weights/RETFound data/RETFound
link_once() {
    if [[ -L $2 && $(readlink "$2") == "$1" ]]; then return; fi
    ln -sT "$1" "$2"
}
link_once ../weights/RETFound RETFound/weights
link_once ../data/RETFound RETFound/Data_split
for directory in "$src"/Data_split/*; do
    [[ -d $directory ]] || continue
    link_once "$(realpath -e "$directory")" "data/RETFound/$(basename "$directory")"
done
# Preserve the original 40-image IDRiD smoke selection without copying images.
for image in "$src"/reproduction/smoke_data/*/*/*; do
    dest="data/RETFound/smoke_data/${image#"$src"/reproduction/smoke_data/}"
    mkdir -p "$(dirname "$dest")"
    link_once "$(realpath -e "$image")" "$dest"
done
for file in "$src"/weights/*/{*.pth,config.json,README.md}; do
    [[ -f $file ]] || continue
    dest="weights/RETFound/${file#"$src"/weights/}"
    mkdir -p "$(dirname "$dest")"
    cp --reflink=auto -n "$file" "$dest"
    cmp "$file" "$dest"
done
(cd weights/RETFound && sha256sum -c ../../benchmarks/retfound/SHA256SUMS)
