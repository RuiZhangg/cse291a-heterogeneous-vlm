#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp" TMP="$PROJECT_ROOT/cache/tmp" TEMP="$PROJECT_ROOT/cache/tmp"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/tmp/matplotlib" XDG_CACHE_HOME="$PROJECT_ROOT/cache"
export HF_HOME="$PROJECT_ROOT/cache/huggingface" PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"; cd "$PROJECT_ROOT"; source envs/openvino/bin/activate; ulimit -c 0
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then echo "Refusing dirty P7 smoke" >&2; exit 2; fi
ROOT="$PROJECT_ROOT/cache/tmp/p7-smoke-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$ROOT"
SOURCE="configs/phase2/p7_stationary_traces/scv-4/seed-404/rho_085/trace.csv"
TRACE="$ROOT/trace.csv"
env PYTHONPATH=src python -m phase2.p6_trace_set prefix --trace "$SOURCE" --requests 8 --out "$TRACE"
for item in fixed-4:fixed:4 arrival:arrival:4 queue:queue:4; do
    IFS=: read -r method policy k <<< "$item"; run="$ROOT/$method"; mkdir -p "$run"
    status=0
    if timeout 240s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$k" --routing-policy "$policy" --policy-config configs/phase2/p7_policy.json \
        --rate 1 --target-scv 4 --requests 8 --seed 404 --warmups 2 --max-tokens 2 --frames-dir data/frames \
        --trace-in "$TRACE" --trace-out "$run/trace.csv" --trace-diagnostics-out "$run/trace_diagnostics.json" \
        --config-out "$run/config.json" --out "$run/results.csv" --tiles-out "$run/tiles.csv" > "$run/output.log" 2>&1; then :; else status=$?; fi
    printf '%s\n' "$status" > "$run/exit_code.txt"
    env PYTHONPATH=src python -m phase2.p7_stationary_matrix validate-smoke --run-dir "$run" --trace "$TRACE" \
        --method "$method" --policy configs/phase2/p7_policy.json --out "$run/validation.json" > "$run/validation.log"
done
echo "$ROOT"
