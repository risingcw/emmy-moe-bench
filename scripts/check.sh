#!/usr/bin/env bash
# Run the portable checks from any directory. All output goes into a new build folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
for tool in python3 make cmake ctest node; do
  command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 2; }
done
mkdir -p runs
work=$(mktemp -d runs/check.XXXXXX)
printf 'Build and report directory: %s\n' "$work"
make native
cmake -S . -B "$work/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build" --parallel 2
ctest --test-dir "$work/build" --output-on-failure
python3 -m unittest discover -s tests -v
node --test tests/report.test.js
python3 -m emmy_moe.native | diff evidence/native.json -
python3 -m emmy_moe.study | diff evidence/study.json -
python3 -m emmy_moe.experiment | diff evidence/plan.json -
python3 -m emmy_moe.report --out "$work/explorer.html" --db "$work/replay.sqlite" --csv "$work/replay.csv"
printf 'Open %s/explorer.html locally to inspect the results.\n' "$work"
