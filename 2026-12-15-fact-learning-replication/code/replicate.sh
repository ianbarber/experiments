#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Use a new directory on each invocation so existing measurements stay intact.
out="${OUT:-_output/$(date +%Y%m%d-%H%M%S)}"
if (( $# == 0 )); then set -- 11 22 33 44 55; fi
for seed in "$@"; do
  for schedule in uniform warmup; do
    python train.py --seed "$seed" --schedule "$schedule" --out "$out/runs"
  done
done
python export.py --runs "$out/runs" --out "$out/results"
python verify.py --runs "$out/runs" --out "$out/results/isolated.csv"
python report.py --results "$out/results" --out "$out"
echo "Open $out/results/replay.html"
