#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
source_dir="$PWD"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
out=$(mktemp -d "$source_dir/runs/replay.XXXXXXXX")
printf 'Output directory %s\n' "$out"
mkdir "$out/paper" "$out/results"
cp paper/analysis.tex paper/section.tex paper/methods.tex "$out/paper/"
for file in evidence snapshots prompts.json frozen.sha256 protocol.md; do
    ln -s "$source_dir/$file" "$out/$file"
done
cd "$out"
for step in analyze extras simultaneous tables plots check; do
    python "$source_dir/scripts/$step.py"
done
if command -v tectonic >/dev/null 2>&1; then
    (cd paper && tectonic analysis.tex)
fi
