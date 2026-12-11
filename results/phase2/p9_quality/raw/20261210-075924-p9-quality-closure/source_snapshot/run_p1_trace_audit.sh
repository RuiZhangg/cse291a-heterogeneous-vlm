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

if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Refusing trace audit from a dirty tracked worktree" >&2
    git status --short >&2
    exit 2
fi

FROZEN="configs/phase2/p1_traces"
ROOT="runs/phase2/$(date +%Y%m%d-%H%M%S)-p1-trace-audit"
REPRODUCTION="$ROOT/reproduction"
mkdir -p "$ROOT/source_snapshot"
echo "$ROOT" > runs/phase2_p1_trace_audit_latest.txt

cp src/phase2/*.py "$ROOT/source_snapshot/"
cp src/phase2/*.sh "$ROOT/source_snapshot/"
cp tests/phase2/test_*.py "$ROOT/source_snapshot/"

{
    date -Is
    hostname
    git rev-parse HEAD
    git status --short --untracked-files=no
    python --version
    python -c 'import numpy as np; print(np.__version__)'
    sha256sum src/phase2/*.py src/phase2/*.sh tests/phase2/test_*.py
} > "$ROOT/manifest.txt"

status=0
if env PYTHONPATH=src python -u -m phase2.p1_trace_set \
    --output-root "$FROZEN" \
    --reproduction-root "$REPRODUCTION" \
    --audit-out "$ROOT/audit.json" \
    > "$ROOT/output.log" 2>&1; then
    :
else
    status=$?
fi
printf '%s\n' "$status" > "$ROOT/exit_code.txt"
cat "$ROOT/output.log"
echo "Results: $ROOT"
echo "Frozen traces: $FROZEN"
exit "$status"
