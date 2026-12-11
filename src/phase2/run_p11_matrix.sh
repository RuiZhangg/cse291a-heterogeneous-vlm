#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_ROOT="/data/project-03"
export TMPDIR="$PROJECT_ROOT/cache/tmp" TMP="$PROJECT_ROOT/cache/tmp" TEMP="$PROJECT_ROOT/cache/tmp"
export MPLCONFIGDIR="$PROJECT_ROOT/cache/tmp/matplotlib" XDG_CACHE_HOME="$PROJECT_ROOT/cache" HF_HOME="$PROJECT_ROOT/cache/huggingface" PIP_CACHE_DIR="$PROJECT_ROOT/cache/pip"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR"; cd "$PROJECT_ROOT"; source envs/openvino/bin/activate; ulimit -c 0
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then echo "Refusing P11 from dirty tracked tree" >&2; exit 2; fi
if [[ -n "${P11_RUN_ROOT:-}" ]]; then ROOT="$P11_RUN_ROOT"; [[ "$ROOT" == /data/project-03/runs/phase2/* ]] || { echo "invalid run root" >&2; exit 2; }
else ROOT="$PROJECT_ROOT/runs/phase2/$(date +%Y%m%d-%H%M%S)-p11-rate-policy"; fi
mkdir -p "$ROOT/source_snapshot" "$ROOT/configs" "$ROOT/resume_checks"; echo "$ROOT" > runs/phase2_p11_latest.txt
PLAN="$ROOT/matrix_plan.tsv"; POLICY="configs/phase2/p11_policy.json"
[[ -f "$PLAN" ]] || env PYTHONPATH=src python -m phase2.p11_matrix plan --trace-root configs/phase2/p11_heldout_traces --out "$PLAN"
if [[ ! -f "$ROOT/manifest.txt" ]]; then
    cp src/phase2/*.py src/phase2/*.sh tests/phase2/test_*.py "$ROOT/source_snapshot/"
    { date -Is; hostname; git rev-parse HEAD; git status --short --untracked-files=no; python --version;
      python -c 'import openvino as ov,numpy as np;print(ov.__version__);print(np.__version__);print(ov.Core().available_devices)';
      sha256sum "$POLICY" configs/phase2/p11_heldout_traces/manifest.json src/phase2/*.py src/phase2/*.sh tests/phase2/test_*.py; } > "$ROOT/manifest.txt"
fi
[[ -f "$ROOT/status.tsv" ]] || printf 'sequence\tconfig_id\tattempt\tprocess_exit\tvalidation_exit\tstatus\tstart_epoch\tend_epoch\n' > "$ROOT/status.tsv"
tail -n +2 "$PLAN" | while IFS=$'\t' read -r sequence block position config_id rate seed target_scv pattern rho method routing_policy fixed_k trace_path trace_hash realized_scv idc_2s idc_10s planned_duration_s; do
    config_root="$ROOT/configs/$config_id"; mkdir -p "$config_root"; successful=""
    for attempt in "$config_root"/attempt-*; do [[ -d "$attempt" ]] || continue; check="$ROOT/resume_checks/${config_id}-$(basename "$attempt").json"
        if env PYTHONPATH=src python -m phase2.p11_matrix validate-single --run-dir "$attempt" --plan "$PLAN" --config-id "$config_id" --policy "$POLICY" --out "$check" >/dev/null 2>&1; then successful="$attempt"; break; fi
    done
    if [[ -n "$successful" ]]; then printf '%s\t%s\t%s\t0\t0\tskipped-valid\t%s\t%s\n' "$sequence" "$config_id" "$(basename "$successful")" "$(date +%s)" "$(date +%s)" >> "$ROOT/status.tsv"; continue; fi
    attempt_number=$(find "$config_root" -maxdepth 1 -type d -name 'attempt-*' | wc -l); attempt_number=$((attempt_number+1)); attempt=$(printf '%s/attempt-%03d' "$config_root" "$attempt_number"); mkdir -p "$attempt"
    start_epoch=$(date +%s); process_status=0
    if timeout 600s /usr/bin/time -v -o "$attempt/resource.txt" env PYTHONPATH=src python -u -m phase2.pipeline_spectrum \
        --spatial-tiles 4 --thumbnail --npu-tiles "$fixed_k" --routing-policy "$routing_policy" --policy-config "$POLICY" \
        --rate "$rate" --target-scv "$target_scv" --requests 120 --seed "$seed" --warmups 2 --max-tokens 32 --frames-dir data/frames \
        --trace-in "$trace_path" --trace-out "$attempt/trace.csv" --trace-diagnostics-out "$attempt/trace_diagnostics.json" \
        --config-out "$attempt/config.json" --out "$attempt/results.csv" --tiles-out "$attempt/tiles.csv" > "$attempt/output.log" 2>&1; then :; else process_status=$?; fi
    printf '%s\n' "$process_status" > "$attempt/exit_code.txt"; validation_status=0
    if env PYTHONPATH=src python -m phase2.p11_matrix validate-single --run-dir "$attempt" --plan "$PLAN" --config-id "$config_id" --policy "$POLICY" --out "$attempt/validation.json" > "$attempt/validation.log" 2>&1; then :; else validation_status=$?; fi
    end_epoch=$(date +%s); printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$sequence" "$config_id" "$(basename "$attempt")" "$process_status" "$validation_status" "$([[ $process_status -eq 0 && $validation_status -eq 0 ]] && echo valid || echo failed)" "$start_epoch" "$end_epoch" >> "$ROOT/status.tsv"
    echo "$config_id process=$process_status validation=$validation_status elapsed=$((end_epoch-start_epoch))s"; tail -6 "$attempt/output.log" || true
    if ((process_status!=0||validation_status!=0)); then tail -40 "$attempt/validation.log" || true; echo "Stopping invalid P11 attempt" >&2; exit 1; fi
done
matrix_status=0
if env PYTHONPATH=src python -m phase2.p11_matrix validate-matrix --root "$ROOT" --plan "$PLAN" --policy "$POLICY" --validation-out "$ROOT/matrix_validation.json" --summary-out "$ROOT/summary.csv" > "$ROOT/matrix_validation.log" 2>&1; then :; else matrix_status=$?; fi
cat "$ROOT/matrix_validation.log"; printf 'matrix_validation_exit\t%s\n' "$matrix_status" >> "$ROOT/status.tsv"; echo "Results: $ROOT"; exit "$matrix_status"
