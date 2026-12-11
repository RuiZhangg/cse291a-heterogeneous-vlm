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
    echo "Refusing P6 smoke from a dirty tracked worktree" >&2
    exit 2
fi

ROOT="$PROJECT_ROOT/cache/tmp/p6-smoke-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$ROOT"
for pattern in short_corr long_corr; do
    source_trace="$PROJECT_ROOT/configs/phase2/p6_traces/scv-1/seed-101/$pattern/trace.csv"
    trace="$ROOT/$pattern-trace.csv"
    run="$ROOT/$pattern"
    mkdir -p "$run"
    env PYTHONPATH=src python -m phase2.p6_trace_set prefix \
        --trace "$source_trace" --requests 8 --out "$trace"
    status=0
    if timeout 180s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles 4 \
        --rate 1.0 --target-scv 1 --requests 8 --seed 101 \
        --warmups 2 --max-tokens 2 --frames-dir data/frames \
        --trace-in "$trace" --trace-out "$run/trace.csv" \
        --trace-diagnostics-out "$run/trace_diagnostics.json" \
        --config-out "$run/config.json" --out "$run/results.csv" \
        --tiles-out "$run/tiles.csv" > "$run/output.log" 2>&1; then
        :
    else
        status=$?
    fi
    printf '%s\n' "$status" > "$run/exit_code.txt"
    env PYTHONPATH=src python -m phase2.p6_correlation_matrix validate-smoke \
        --run-dir "$run" --trace "$trace" --npu-tiles 4 \
        --out "$run/validation.json" > "$run/validation.log"
done
echo "$ROOT"
