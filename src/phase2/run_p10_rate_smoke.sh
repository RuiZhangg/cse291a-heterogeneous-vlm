#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp" TMP="$PROJECT_ROOT/cache/tmp" TEMP="$PROJECT_ROOT/cache/tmp"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/tmp/matplotlib" XDG_CACHE_HOME="$PROJECT_ROOT/cache"
export HF_HOME="$PROJECT_ROOT/cache/huggingface" PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"; cd "$PROJECT_ROOT"; source envs/openvino/bin/activate; ulimit -c 0
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then echo "Refusing dirty P10 smoke" >&2; exit 2; fi
ROOT="$PROJECT_ROOT/cache/tmp/p10-rate-smoke-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$ROOT"
for rate_slug in 0p7 1p3; do
    if [[ "$rate_slug" == 0p7 ]]; then rate=0.7; target=1; pattern=rho_020; k=2; else rate=1.3; target=4; pattern=rho_085; k=5; fi
    source_trace="$PROJECT_ROOT/configs/phase2/p10_rate_traces/rate-$rate_slug/scv-$target/seed-101/$pattern/trace.csv"
    trace="$ROOT/$rate_slug-trace.csv"; run="$ROOT/$rate_slug"; mkdir -p "$run"
    env PYTHONPATH=src python -m phase2.p6_trace_set prefix --trace "$source_trace" --requests 8 --out "$trace"
    status=0
    if timeout 240s env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$k" --rate "$rate" --target-scv "$target" --requests 8 --seed 101 \
        --warmups 2 --max-tokens 2 --frames-dir data/frames --trace-in "$trace" --trace-out "$run/trace.csv" \
        --trace-diagnostics-out "$run/trace_diagnostics.json" --config-out "$run/config.json" --out "$run/results.csv" \
        --tiles-out "$run/tiles.csv" > "$run/output.log" 2>&1; then :; else status=$?; fi
    printf '%s\n' "$status" > "$run/exit_code.txt"
    [[ "$status" -eq 0 ]] || { tail -40 "$run/output.log"; exit "$status"; }
    env PYTHONPATH=src python - "$run" "$rate" "$k" <<'PY'
import csv, json, sys
from pathlib import Path
root, rate, k = Path(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
rows = list(csv.DictReader((root / "results.csv").open()))
tiles = list(csv.DictReader((root / "tiles.csv").open()))
errors = []
if len(rows) != 8 or len(tiles) != 40: errors.append("row count")
if any(abs(float(row["target_rate"]) - rate) > 1e-9 for row in rows): errors.append("rate")
if any(int(row["tiles_npu"]) != k or row["error"] or row["fallback_reason"] for row in rows): errors.append("request")
if any(row["planned_device"] != row["actual_device"] for row in tiles): errors.append("device")
value = {"valid": not errors, "errors": errors, "requests": len(rows), "tiles": len(tiles), "rate": rate, "npu_tiles": k}
(root / "validation.json").write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
print(json.dumps(value, indent=2, sort_keys=True))
if errors: raise SystemExit(1)
PY
done
echo "$ROOT"
