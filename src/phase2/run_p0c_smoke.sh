#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export XDG_CACHE_HOME="$PROJECT_ROOT/cache"
export HF_HOME="$PROJECT_ROOT/cache/huggingface"
export PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR"

cd "$PROJECT_ROOT"
source envs/openvino/bin/activate
ulimit -c 0

BASELINE="runs/phase2/20261203-173810-p0b-smoke"
ROOT="runs/phase2/$(date +%Y%m%d-%H%M%S)-p0c-mechanism"
mkdir -p "$ROOT/source_snapshot"
echo "$ROOT" > runs/phase2_p0c_latest.txt

cp src/phase2/*.py "$ROOT/source_snapshot/"
cp src/phase2/*.sh "$ROOT/source_snapshot/"
cp tests/phase2/test_*.py "$ROOT/source_snapshot/"

{
    date -Is
    hostname
    git rev-parse HEAD
    git status --short
    python --version
    python -c 'import openvino as ov; print(ov.__version__); print(ov.Core().available_devices)'
    sha256sum src/phase2/*.py src/phase2/*.sh tests/phase2/test_*.py
    sha256sum "$BASELINE/periodic-partial/trace.csv" "$BASELINE/bursty-partial/trace.csv"
} > "$ROOT/manifest.txt"

printf 'config\ttarget_scv\tnpu_tiles\texit_code\n' > "$ROOT/status.tsv"
config_failure=0

run_config() {
    local name="$1"
    local scv="$2"
    local dir="$ROOT/$name"
    mkdir -p "$dir"
    local status=0
    if timeout 240s /usr/bin/time -v -o "$dir/resource.txt" \
        env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 \
        --thumbnail \
        --npu-tiles 2 \
        --rate 1.0 \
        --target-scv "$scv" \
        --requests 6 \
        --seed 101 \
        --warmups 1 \
        --max-tokens 2 \
        --frames-dir data/frames \
        --trace-in "$BASELINE/$name/trace.csv" \
        --trace-out "$dir/trace.csv" \
        --trace-diagnostics-out "$dir/trace_diagnostics.json" \
        --config-out "$dir/config.json" \
        --out "$dir/results.csv" \
        --tiles-out "$dir/tiles.csv" \
        > "$dir/output.log" 2>&1; then
        :
    else
        status=$?
    fi
    printf '%s\t%s\t2\t%s\n' "$name" "$scv" "$status" >> "$ROOT/status.tsv"
    printf '%s\n' "$status" > "$dir/exit_code.txt"
    if (( status != 0 )); then
        config_failure=1
    fi
    echo "$name exit=$status"
    tail -12 "$dir/output.log" || true
}

run_config periodic-partial 0
run_config bursty-partial 4

validation_status=0
if env PYTHONPATH=src python -m phase2.validate_mechanism_smoke --root "$ROOT" \
    > "$ROOT/validation.txt" 2>&1; then
    :
else
    validation_status=$?
fi
cat "$ROOT/validation.txt"
echo "validation_exit=$validation_status" >> "$ROOT/status.tsv"
echo "Results: $ROOT"
if (( config_failure != 0 || validation_status != 0 )); then
    exit 1
fi
