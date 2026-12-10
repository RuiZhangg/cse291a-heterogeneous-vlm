#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export MPLCONFIGDIR="$TMPDIR/matplotlib"
export XDG_CACHE_HOME="$PROJECT_ROOT/cache"
export HF_HOME="$PROJECT_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"

cd "$PROJECT_ROOT"
source envs/openvino/bin/activate
ulimit -c 0

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Refusing P5 smoke from a dirty tracked worktree" >&2
    exit 2
fi

ROOT="$PROJECT_ROOT/cache/tmp/p5-short-output-smoke-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT"
SOURCE="$PROJECT_ROOT/configs/phase2/p1_traces/scv-1/seed-101/trace.csv"
TRACE="$ROOT/trace.csv"
env PYTHONPATH=src python -m phase2.p6_trace_set prefix \
    --trace "$SOURCE" --requests 12 --out "$TRACE"

P5_SMOKE_ACTIONS="${P5_SMOKE_ACTIONS:-0 1 2 3 4 5}"
if [[ "$P5_SMOKE_ACTIONS" != "0 1 2 3 4 5" && "$P5_SMOKE_ACTIONS" != "1 3" ]]; then
    echo "P5_SMOKE_ACTIONS must be '0 1 2 3 4 5' or '1 3'" >&2
    exit 2
fi
for k in $P5_SMOKE_ACTIONS; do
    RUN="$ROOT/k-$k"
    mkdir -p "$RUN"
    process_status=0
    if timeout 180s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$k" \
        --rate 1.0 --target-scv 1 --requests 12 --seed 101 \
        --warmups 2 --max-tokens 2 --frames-dir data/frames \
        --trace-in "$TRACE" --trace-out "$RUN/trace.csv" \
        --trace-diagnostics-out "$RUN/trace_diagnostics.json" \
        --config-out "$RUN/config.json" --out "$RUN/results.csv" \
        --tiles-out "$RUN/tiles.csv" > "$RUN/output.log" 2>&1; then
        :
    else
        process_status=$?
    fi
    printf '%s\n' "$process_status" > "$RUN/exit_code.txt"
    env PYTHONPATH=src python -m phase2.p5_short_output_matrix validate-smoke \
        --run-dir "$RUN" --trace "$TRACE" --npu-tiles "$k" \
        --out "$RUN/validation.json" > "$RUN/validation.log"
done

echo "$ROOT"
