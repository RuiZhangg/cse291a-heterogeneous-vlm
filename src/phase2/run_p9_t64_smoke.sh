#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$PROJECT_ROOT/cache"
export HF_HOME="$PROJECT_ROOT/cache/huggingface"
mkdir -p "$TMPDIR"
cd "$PROJECT_ROOT"
source envs/openvino/bin/activate
ulimit -c 0

MANIFEST="$PROJECT_ROOT/configs/phase2/p9_quality/coco_sample.tsv"
IMAGE_DIR="$PROJECT_ROOT/data/quality/coco/val2017_sample"
ROOT="${P9_T64_SMOKE_ROOT:-$TMPDIR/p9-t64-smoke-$(date +%Y%m%d-%H%M%S)}"
[[ "$ROOT" == /data/project-03/* ]] || { echo "P9-T64 smoke must stay under project root" >&2; exit 2; }
mkdir -p "$ROOT"
echo "$ROOT" > runs/phase2_p9_t64_smoke_latest.txt

for k in 0 2; do
    run="$ROOT/k$k"
    mkdir -p "$run"
    status=0
    if timeout 300s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$k" \
        --rate 1 --target-scv 0 --requests 6 --seed 2919001 \
        --warmups 2 --max-tokens 64 --frames-dir "$IMAGE_DIR" \
        --trace-out "$run/trace.csv" --trace-diagnostics-out "$run/trace_diagnostics.json" \
        --config-out "$run/config.json" --out "$run/results.csv" \
        --tiles-out "$run/tiles.csv" > "$run/output.log" 2>&1; then :; else status=$?; fi
    printf '%s\n' "$status" > "$run/exit_code.txt"
    (( status == 0 )) || { tail -n 100 "$run/output.log"; exit "$status"; }
done

env PYTHONPATH=src python -m phase2.p9_quality_closure validate-smoke \
    --root "$ROOT" --manifest "$MANIFEST" --out "$ROOT/validation.json" \
    --actions 0,2 --max-tokens 64
echo "P9-T64 smoke: $ROOT"
