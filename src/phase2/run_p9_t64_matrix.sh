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
    echo "Refusing P9-T64 from a dirty tracked worktree" >&2
    git status --short >&2
    exit 2
fi

MANIFEST="$PROJECT_ROOT/configs/phase2/p9_quality/coco_sample.tsv"
TRACE="$PROJECT_ROOT/configs/phase2/p9_quality/periodic_100.csv"
IMAGE_DIR="$PROJECT_ROOT/data/quality/coco/val2017_sample"
IMAGE_AUDIT="$PROJECT_ROOT/data/quality/coco/image_audit.json"
for required in "$MANIFEST" "$TRACE" "$IMAGE_AUDIT"; do
    [[ -f "$required" ]] || { echo "Missing P9-T64 prerequisite: $required" >&2; exit 2; }
done
python -c 'import json,sys; data=json.load(open(sys.argv[1])); assert data["valid"] and data["image_count"] == 100' "$IMAGE_AUDIT"

if [[ -n "${P9_T64_RUN_ROOT:-}" ]]; then
    ROOT="$P9_T64_RUN_ROOT"
    [[ "$ROOT" == /data/project-03/runs/phase2/* ]] || { echo "P9_T64_RUN_ROOT must stay under project runs" >&2; exit 2; }
else
    ROOT="$PROJECT_ROOT/runs/phase2/$(date +%Y%m%d-%H%M%S)-p9-t64-control"
fi
mkdir -p "$ROOT/source_snapshot" "$ROOT/configs" "$ROOT/resume_checks"
echo "$ROOT" > runs/phase2_p9_t64_latest.txt

PLAN="$ROOT/matrix_plan.tsv"
if [[ ! -f "$PLAN" ]]; then
    env PYTHONPATH=src python -m phase2.p9_quality_closure plan \
        --manifest "$MANIFEST" --trace "$TRACE" --out "$PLAN" \
        --actions 0,2,3,4 --config-prefix p9-t64-coco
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
        python --version
        python -c 'import openvino as ov, numpy as np; print(ov.__version__); print(np.__version__); print(ov.Core().available_devices)'
        sha256sum "$MANIFEST" "$TRACE" "$IMAGE_AUDIT"
        sha256sum src/phase2/*.py src/phase2/*.sh tests/phase2/test_*.py
    } > "$ROOT/manifest.txt"
fi
if [[ ! -f "$ROOT/status.tsv" ]]; then
    printf 'sequence\tconfig_id\tattempt\tprocess_exit\tvalidation_exit\tstatus\n' > "$ROOT/status.tsv"
fi

tail -n +2 "$PLAN" | while IFS=$'\t' read -r sequence config_id npu_tiles offload_fraction trace_path trace_hash sample_manifest sample_manifest_sha256; do
    config_root="$ROOT/configs/$config_id"
    mkdir -p "$config_root"
    successful=""
    for attempt in "$config_root"/attempt-*; do
        [[ -d "$attempt" ]] || continue
        check="$ROOT/resume_checks/${config_id}-$(basename "$attempt").json"
        if env PYTHONPATH=src python -m phase2.p9_quality_closure validate-single \
            --run-dir "$attempt" --plan "$PLAN" --config-id "$config_id" \
            --max-tokens 64 --out "$check" > /dev/null 2>&1; then
            successful="$attempt"
            break
        fi
    done
    if [[ -n "$successful" ]]; then
        printf '%s\t%s\t%s\t0\t0\tskipped-valid\n' "$sequence" "$config_id" "$(basename "$successful")" >> "$ROOT/status.tsv"
        continue
    fi
    attempt_number=$(find "$config_root" -maxdepth 1 -type d -name 'attempt-*' | wc -l)
    attempt_number=$((attempt_number + 1))
    attempt=$(printf '%s/attempt-%03d' "$config_root" "$attempt_number")
    mkdir -p "$attempt"
    process_status=0
    if timeout 480s /usr/bin/time -v -o "$attempt/resource.txt" \
        env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$npu_tiles" \
        --rate 1.0 --target-scv 0 --requests 100 --seed 2919001 \
        --warmups 2 --max-tokens 64 --frames-dir "$IMAGE_DIR" \
        --trace-in "$TRACE" --trace-out "$attempt/trace.csv" \
        --trace-diagnostics-out "$attempt/trace_diagnostics.json" \
        --config-out "$attempt/config.json" --out "$attempt/results.csv" \
        --tiles-out "$attempt/tiles.csv" > "$attempt/output.log" 2>&1; then :; else process_status=$?; fi
    printf '%s\n' "$process_status" > "$attempt/exit_code.txt"
    validation_status=0
    if env PYTHONPATH=src python -m phase2.p9_quality_closure validate-single \
        --run-dir "$attempt" --plan "$PLAN" --config-id "$config_id" \
        --max-tokens 64 --out "$attempt/validation.json" > "$attempt/validation.log" 2>&1; then :; else validation_status=$?; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$sequence" "$config_id" "$(basename "$attempt")" "$process_status" "$validation_status" \
        "$([[ $process_status -eq 0 && $validation_status -eq 0 ]] && echo valid || echo failed)" >> "$ROOT/status.tsv"
    if (( process_status != 0 || validation_status != 0 )); then
        cat "$attempt/validation.log" || true
        echo "Stopping after invalid P9-T64 attempt; resume with P9_T64_RUN_ROOT=$ROOT" >&2
        exit 1
    fi
done

matrix_status=0
if env PYTHONPATH=src python -m phase2.p9_quality_closure validate-matrix \
    --root "$ROOT" --plan "$PLAN" --max-tokens 64 --expected-actions 0,2,3,4 \
    --validation-out "$ROOT/matrix_validation.json" \
    --captions-out "$ROOT/coco_captions_64.csv" \
    > "$ROOT/matrix_validation.log" 2>&1; then :; else matrix_status=$?; fi
cat "$ROOT/matrix_validation.log"
printf 'matrix_validation_exit\t%s\n' "$matrix_status" >> "$ROOT/status.tsv"
echo "Results: $ROOT"
exit "$matrix_status"
