#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp" TMP="$PROJECT_ROOT/cache/tmp" TEMP="$PROJECT_ROOT/cache/tmp"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/tmp/matplotlib" XDG_CACHE_HOME="$PROJECT_ROOT/cache" HF_HOME="$PROJECT_ROOT/cache/huggingface" PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"; cd "$PROJECT_ROOT"; source envs/openvino/bin/activate; ulimit -c 0
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then echo "Refusing dirty P11 smoke" >&2; exit 2; fi
ROOT="$PROJECT_ROOT/cache/tmp/p11-policy-smoke-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$ROOT"
POLICY="configs/phase2/p11_policy.json"
for rate_slug in 0p7 1p3; do
    if [[ "$rate_slug" == 0p7 ]]; then rate=0.7; target=1; pattern=rho_020; else rate=1.3; target=4; pattern=rho_085; fi
    source_trace="configs/phase2/p11_heldout_traces/rate-$rate_slug/scv-$target/seed-1313/$pattern/trace.csv"
    trace="$ROOT/$rate_slug-trace.csv"
    env PYTHONPATH=src python -m phase2.p6_trace_set prefix --trace "$source_trace" --requests 8 --out "$trace"
    for method in rate guard; do
        run="$ROOT/$rate_slug-$method"; mkdir -p "$run"; status=0
        if timeout 240s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
            --spatial-tiles 4 --thumbnail --npu-tiles 4 --routing-policy "$method" --policy-config "$POLICY" \
            --rate "$rate" --target-scv "$target" --requests 8 --seed 1313 --warmups 2 --max-tokens 2 \
            --frames-dir data/frames --trace-in "$trace" --trace-out "$run/trace.csv" --trace-diagnostics-out "$run/trace_diagnostics.json" \
            --config-out "$run/config.json" --out "$run/results.csv" --tiles-out "$run/tiles.csv" > "$run/output.log" 2>&1; then :; else status=$?; fi
        printf '%s\n' "$status" > "$run/exit_code.txt"; [[ "$status" -eq 0 ]] || { tail -40 "$run/output.log"; exit "$status"; }
        env PYTHONPATH=src python -m phase2.p11_matrix validate-smoke --run-dir "$run" --trace "$trace" --method "$method" --rate "$rate" --policy "$POLICY" --out "$run/validation.json"
    done
done
echo "$ROOT"
