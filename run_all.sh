#!/usr/bin/env bash
# Runs the whole build. Put the English CSV at data/HCRSAMOpenData.csv first.
set -euo pipefail
cd "$(dirname "$0")"
DATA=data/HCRSAMOpenData.csv
OUT=results
python src/pipeline.py "$DATA" "$OUT"
python src/hybrid_v2.py "$DATA" "$OUT"
python src/score_manual.py "$OUT"
python src/aggregate.py "$DATA" "$OUT"
