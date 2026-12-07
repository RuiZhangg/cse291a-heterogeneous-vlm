#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="/data/project-03"; export TMPDIR="$PROJECT_ROOT/cache/tmp" TMP="$PROJECT_ROOT/cache/tmp" TEMP="$PROJECT_ROOT/cache/tmp" MPLCONFIGDIR="$PROJECT_ROOT/cache/tmp/matplotlib" XDG_CACHE_HOME="$PROJECT_ROOT/cache" HF_HOME="$PROJECT_ROOT/cache/huggingface"; mkdir -p "$TMPDIR" "$MPLCONFIGDIR"; cd "$PROJECT_ROOT"; source envs/openvino/bin/activate; ulimit -c 0
[[ -z "$(git status --porcelain --untracked-files=no)" ]] || exit 2
ROOT="$PROJECT_ROOT/cache/tmp/p6b-m2-smoke-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$ROOT"
for target in medium long; do source_trace="$PROJECT_ROOT/configs/phase2/p6b_m2_traces/scv-1/seed-101/$target/trace.csv"; trace="$ROOT/$target-trace.csv"; run="$ROOT/$target"; mkdir -p "$run"; env PYTHONPATH=src python -m phase2.p6_trace_set prefix --trace "$source_trace" --requests 8 --out "$trace"; status=0
 if timeout 180s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum --spatial-tiles 4 --thumbnail --npu-tiles 4 --rate 1 --target-scv 1 --requests 8 --seed 101 --warmups 2 --max-tokens 2 --frames-dir data/frames --trace-in "$trace" --trace-out "$run/trace.csv" --trace-diagnostics-out "$run/trace_diagnostics.json" --config-out "$run/config.json" --out "$run/results.csv" --tiles-out "$run/tiles.csv" > "$run/output.log" 2>&1; then :; else status=$?; fi
 printf '%s\n' "$status" > "$run/exit_code.txt"; env PYTHONPATH=src python -m phase2.p6_correlation_matrix validate-smoke --run-dir "$run" --trace "$trace" --npu-tiles 4 --out "$run/validation.json" > "$run/validation.log"
done; echo "$ROOT"
