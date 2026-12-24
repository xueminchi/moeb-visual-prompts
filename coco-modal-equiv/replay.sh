#!/bin/sh
set -eu
cd "$(dirname "$0")"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs
out=$(mktemp -d "$PWD/runs/replay.XXXXXXXX")
echo "Output directory $out"
python scripts/check.py
python scripts/analyze.py evidence "$out" >"$out/analysis.txt"
python scripts/check.py "$out"
python scripts/plot.py "$out"
python scripts/compact.py "$out"
