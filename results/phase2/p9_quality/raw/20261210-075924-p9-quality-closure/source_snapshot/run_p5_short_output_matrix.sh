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
    echo "Refusing P5 from a dirty tracked worktree" >&2
    git status --short >&2
    exit 2
fi

P5_ACTIONS="${P5_ACTIONS:-0,1,2,3,4,5}"
if [[ "$P5_ACTIONS" != "0,1,2,3,4,5" && "$P5_ACTIONS" != "0,2,4,5" && "$P5_ACTIONS" != "1,3" ]]; then
    echo "P5_ACTIONS must be 0,1,2,3,4,5, 0,2,4,5, or 1,3" >&2
    exit 2
fi
if [[ "$P5_ACTIONS" == "1,3" ]]; then
    DEFAULT_TAG="p5-short-output-completion"
    DEFAULT_LATEST="runs/phase2_p5_completion_latest.txt"
else
    DEFAULT_TAG="p5-short-output"
    DEFAULT_LATEST="runs/phase2_p5_latest.txt"
fi
P5_RUN_TAG="${P5_RUN_TAG:-$DEFAULT_TAG}"
P5_LATEST_FILE="${P5_LATEST_FILE:-$DEFAULT_LATEST}"

if [[ -n "${P5_RUN_ROOT:-}" ]]; then
    ROOT="$P5_RUN_ROOT"
    if [[ "$ROOT" != /data/project-03/runs/phase2/* ]]; then
        echo "P5_RUN_ROOT must be under /data/project-03/runs/phase2" >&2
        exit 2
    fi
else
    ROOT="$PROJECT_ROOT/runs/phase2/$(date +%Y%m%d-%H%M%S)-$P5_RUN_TAG"
fi
mkdir -p "$ROOT/source_snapshot" "$ROOT/configs" "$ROOT/resume_checks"
echo "$ROOT" > "$P5_LATEST_FILE"

PLAN="$ROOT/matrix_plan.tsv"
if [[ ! -f "$PLAN" ]]; then
    env PYTHONPATH=src python -m phase2.p5_short_output_matrix plan \
        --trace-root "$PROJECT_ROOT/configs/phase2/p1_traces" \
        --actions "$P5_ACTIONS" --out "$PLAN"
fi

if [[ ! -f "$ROOT/manifest.txt" ]]; then
    cp src/phase2/*.py "$ROOT/source_snapshot/"
    cp src/phase2/*.sh "$ROOT/source_snapshot/"
    cp tests/phase2/test_*.py "$ROOT/source_snapshot/"
    {
        date -Is
        hostname
        git rev-parse HEAD
        git status --short --untracked-files=no
        echo "P5_ACTIONS=$P5_ACTIONS"
        python --version
        python -c 'import openvino as ov, numpy as np; print(ov.__version__); print(np.__version__); print(ov.Core().available_devices)'
        sha256sum configs/phase2/p1_traces/manifest.json
        sha256sum src/phase2/*.py src/phase2/*.sh tests/phase2/test_*.py
    } > "$ROOT/manifest.txt"
fi

if [[ ! -f "$ROOT/status.tsv" ]]; then
    printf 'sequence\tconfig_id\tattempt\tprocess_exit\tvalidation_exit\tstatus\n' > "$ROOT/status.tsv"
fi

tail -n +2 "$PLAN" | while IFS=$'\t' read -r sequence block position config_id seed target_scv scv_slug npu_tiles offload_fraction trace_path trace_hash realized_scv; do
    config_root="$ROOT/configs/$config_id"
    mkdir -p "$config_root"
    successful=""
    for attempt in "$config_root"/attempt-*; do
        [[ -d "$attempt" ]] || continue
        check="$ROOT/resume_checks/${config_id}-$(basename "$attempt").json"
        if env PYTHONPATH=src python -m phase2.p5_short_output_matrix validate-single \
            --run-dir "$attempt" --plan "$PLAN" --config-id "$config_id" \
            --out "$check" > /dev/null 2>&1; then
            successful="$attempt"
            break
        fi
    done
    if [[ -n "$successful" ]]; then
        printf '%s\t%s\t%s\t0\t0\tskipped-valid\n' \
            "$sequence" "$config_id" "$(basename "$successful")" >> "$ROOT/status.tsv"
        continue
    fi

    attempt_number=$(find "$config_root" -maxdepth 1 -type d -name 'attempt-*' | wc -l)
    attempt_number=$((attempt_number + 1))
    attempt=$(printf '%s/attempt-%03d' "$config_root" "$attempt_number")
    mkdir -p "$attempt"
    process_status=0
    if timeout 360s /usr/bin/time -v -o "$attempt/resource.txt" \
        env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$npu_tiles" \
        --rate 1.0 --target-scv "$target_scv" --requests 120 --seed "$seed" \
        --warmups 2 --max-tokens 2 --frames-dir data/frames \
        --trace-in "$trace_path" --trace-out "$attempt/trace.csv" \
        --trace-diagnostics-out "$attempt/trace_diagnostics.json" \
        --config-out "$attempt/config.json" --out "$attempt/results.csv" \
        --tiles-out "$attempt/tiles.csv" > "$attempt/output.log" 2>&1; then
        :
    else
        process_status=$?
    fi
    printf '%s\n' "$process_status" > "$attempt/exit_code.txt"

    validation_status=0
    if env PYTHONPATH=src python -m phase2.p5_short_output_matrix validate-single \
        --run-dir "$attempt" --plan "$PLAN" --config-id "$config_id" \
        --out "$attempt/validation.json" > "$attempt/validation.log" 2>&1; then
        :
    else
        validation_status=$?
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$sequence" "$config_id" "$(basename "$attempt")" \
        "$process_status" "$validation_status" \
        "$([[ $process_status -eq 0 && $validation_status -eq 0 ]] && echo valid || echo failed)" \
        >> "$ROOT/status.tsv"
    if (( process_status != 0 || validation_status != 0 )); then
        cat "$attempt/validation.log" || true
        echo "Stopping after invalid attempt; resume with P5_RUN_ROOT=$ROOT" >&2
        exit 1
    fi
done

matrix_status=0
if env PYTHONPATH=src python -m phase2.p5_short_output_matrix validate-matrix \
    --root "$ROOT" --plan "$PLAN" \
    --validation-out "$ROOT/matrix_validation.json" \
    --summary-out "$ROOT/summary.csv" \
    --comparisons-out "$ROOT/comparisons.csv" \
    > "$ROOT/matrix_validation.log" 2>&1; then
    :
else
    matrix_status=$?
fi
cat "$ROOT/matrix_validation.log"
printf 'matrix_validation_exit\t%s\n' "$matrix_status" >> "$ROOT/status.tsv"
echo "Results: $ROOT"
exit "$matrix_status"
