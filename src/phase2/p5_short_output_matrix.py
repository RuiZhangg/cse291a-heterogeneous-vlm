"""Plan and validate the 54-run P5 two-token offload matrix."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from phase2.arrival_traces import read_trace_csv, trace_diagnostics
from phase2.p1_endpoint_matrix import TRACE_ORDERS
from phase2.p2_offload_matrix import (
    OffloadSpec,
    _write_json,
    _write_rows,
    offload_order,
    read_plan,
    scv_slug,
    validate_single as validate_p2_single,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p1_traces"
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "target_scv",
    "scv_slug", "npu_tiles", "offload_fraction", "trace_path", "trace_hash",
    "realized_scv",
)
TARGET_SCVS = (0.0, 1.0, 4.0)
FULL_ACTIONS = (0, 1, 2, 3, 4, 5)
REDUCED_ACTIONS = (0, 2, 4, 5)
COMPLETION_ACTIONS = (1, 3)


def matrix_specs(
    trace_root: str | Path = TRACE_ROOT,
    actions: tuple[int, ...] = FULL_ACTIONS,
) -> list[OffloadSpec]:
    if actions not in (FULL_ACTIONS, REDUCED_ACTIONS, COMPLETION_ACTIONS):
        raise ValueError(
            f"actions must be {FULL_ACTIONS}, {REDUCED_ACTIONS}, or {COMPLETION_ACTIONS}"
        )
    root = Path(trace_root)
    manifest = json.loads((root / "manifest.json").read_text())
    records = {
        (int(record["seed"]), float(record["target_scv"])): record
        for record in manifest["records"]
    }
    specs: list[OffloadSpec] = []
    sequence = 1
    block = 0
    for seed, declared_order in TRACE_ORDERS.items():
        for target_scv in (value for value in declared_order if value in TARGET_SCVS):
            record = records[(seed, target_scv)]
            if actions == FULL_ACTIONS:
                action_order = list(offload_order(block))
            else:
                shift = block % len(actions)
                action_order = list(actions[shift:] + actions[:shift])
            for position, npu_tiles in enumerate(action_order):
                slug = scv_slug(target_scv)
                specs.append(
                    OffloadSpec(
                        sequence=sequence,
                        block=block,
                        position=position,
                        config_id=f"{sequence:03d}-p5-seed-{seed}-scv-{slug}-knpu-{npu_tiles}",
                        seed=seed,
                        target_scv=target_scv,
                        scv_slug=slug,
                        npu_tiles=npu_tiles,
                        offload_fraction=npu_tiles / 5.0,
                        trace_path=str(root / record["trace_path"]),
                        trace_hash=str(record["trace_hash"]),
                        realized_scv=float(record["realized_scv"]),
                    )
                )
                sequence += 1
            block += 1
    return specs


def write_plan(path: str | Path, specs: list[OffloadSpec]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(spec) for spec in specs)


def validate_single(run_dir: str | Path, spec: OffloadSpec) -> dict[str, Any]:
    return validate_p2_single(run_dir, spec, requests_expected=120, max_tokens=2)


def validate_smoke(run_dir: str | Path, trace_path: str | Path, npu_tiles: int) -> dict[str, Any]:
    if npu_tiles not in range(6):
        raise ValueError("npu_tiles must be in [0,5]")
    trace = read_trace_csv(trace_path)
    diagnostics = trace_diagnostics(trace)
    spec = OffloadSpec(
        sequence=1,
        block=0,
        position=0,
        config_id="smoke",
        seed=trace.seed,
        target_scv=trace.target_scv,
        scv_slug=scv_slug(trace.target_scv),
        npu_tiles=npu_tiles,
        offload_fraction=npu_tiles / 5.0,
        trace_path=str(trace_path),
        trace_hash=trace.trace_hash,
        realized_scv=float(diagnostics["realized_scv"]),
    )
    return validate_p2_single(
        run_dir,
        spec,
        requests_expected=trace.requests,
        max_tokens=2,
    )


def validate_matrix(root: str | Path, plan_path: str | Path) -> dict[str, Any]:
    specs = read_plan(plan_path)
    errors: list[str] = []
    actions = tuple(sorted({spec.npu_tiles for spec in specs}))
    if actions not in (FULL_ACTIONS, REDUCED_ACTIONS, COMPLETION_ACTIONS):
        errors.append(f"unsupported action set: {actions}")
    expected = 9 * len(actions)
    if len(specs) != expected or len({spec.config_id for spec in specs}) != expected:
        errors.append(f"plan is not {expected} unique configurations")
    if {spec.target_scv for spec in specs} != set(TARGET_SCVS):
        errors.append("target SCV coverage mismatch")
    positions = Counter((spec.npu_tiles, spec.position) for spec in specs)
    for npu_tiles in actions:
        values = [positions[(npu_tiles, position)] for position in range(len(actions))]
        if max(values) - min(values) > 1:
            errors.append(f"position imbalance for k={npu_tiles}")
    run_root = Path(root)
    summaries: list[dict[str, Any]] = []
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    for spec in specs:
        valid_attempts: list[tuple[Path, dict[str, Any]]] = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec)
            if result["valid"]:
                valid_attempts.append((attempt, result))
        if not valid_attempts:
            errors.append(f"{spec.config_id}: no valid attempt")
            continue
        attempt, result = valid_attempts[-1]
        selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"])
        summary["attempt_path"] = str(attempt.relative_to(run_root))
        summaries.append(summary)

    comparisons: list[dict[str, Any]] = []
    complete_blocks = 0
    for block in range(9):
        block_specs = [spec for spec in specs if spec.block == block]
        if len(block_specs) != len(actions) or {spec.npu_tiles for spec in block_specs} != set(actions):
            errors.append(f"block {block}: invalid action membership")
            continue
        if any(spec.config_id not in selected for spec in block_specs):
            continue
        rows_by_k: dict[int, list[dict[str, str]]] = {}
        summary_by_k: dict[int, dict[str, Any]] = {}
        for spec in block_specs:
            attempt, result = selected[spec.config_id]
            with (attempt / "results.csv").open(newline="") as handle:
                rows_by_k[spec.npu_tiles] = list(csv.DictReader(handle))
            summary_by_k[spec.npu_tiles] = result["summary"]
        reference_k = actions[0]
        reference_frames = [row["frame_id"] for row in rows_by_k[reference_k]]
        reference_arrivals = [row["planned_arrival_s"] for row in rows_by_k[reference_k]]
        for k in actions:
            if [row["frame_id"] for row in rows_by_k[k]] != reference_frames:
                errors.append(f"block {block}: frame order differs at k={k}")
            if [row["planned_arrival_s"] for row in rows_by_k[k]] != reference_arrivals:
                errors.append(f"block {block}: planned arrivals differ at k={k}")
        complete_blocks += 1
        for k in actions:
            spec = next(item for item in block_specs if item.npu_tiles == k)
            row: dict[str, Any] = {
                "block": block, "seed": spec.seed, "target_scv": spec.target_scv,
                "realized_scv": spec.realized_scv, "trace_hash": spec.trace_hash,
                "npu_tiles": k, "config_id": spec.config_id,
            }
            for metric in (
                "e2e_ms_p50", "e2e_ms_p95",
                "external_ttft_ms_p50", "external_ttft_ms_p95",
            ):
                value = summary_by_k[k][metric]
                row[metric] = value
                if 0 in summary_by_k:
                    row[f"minus_k0_{metric}"] = value - summary_by_k[0][metric]
                if 5 in summary_by_k:
                    row[f"minus_k5_{metric}"] = value - summary_by_k[5][metric]
            comparisons.append(row)
    return {
        "valid": not errors and len(summaries) == expected and complete_blocks == 9,
        "errors": errors, "valid_configurations": len(summaries),
        "valid_blocks": complete_blocks, "actions": list(actions),
        "summaries": summaries, "comparisons": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--trace-root", default=str(TRACE_ROOT))
    plan.add_argument("--actions", default=",".join(map(str, FULL_ACTIONS)))
    plan.add_argument("--out", required=True)
    single = sub.add_parser("validate-single")
    single.add_argument("--run-dir", required=True)
    single.add_argument("--plan", required=True)
    single.add_argument("--config-id", required=True)
    single.add_argument("--out", required=True)
    smoke = sub.add_parser("validate-smoke")
    smoke.add_argument("--run-dir", required=True)
    smoke.add_argument("--trace", required=True)
    smoke.add_argument("--npu-tiles", type=int, required=True)
    smoke.add_argument("--out", required=True)
    matrix = sub.add_parser("validate-matrix")
    matrix.add_argument("--root", required=True)
    matrix.add_argument("--plan", required=True)
    matrix.add_argument("--validation-out", required=True)
    matrix.add_argument("--summary-out", required=True)
    matrix.add_argument("--comparisons-out", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        actions = tuple(int(value) for value in args.actions.split(","))
        specs = matrix_specs(args.trace_root, actions)
        write_plan(args.out, specs)
        print(f"wrote {len(specs)} configurations")
        return
    if args.command == "validate-single":
        matches = [spec for spec in read_plan(args.plan) if spec.config_id == args.config_id]
        if len(matches) != 1:
            raise SystemExit(f"expected one spec, found {len(matches)}")
        result = validate_single(args.run_dir, matches[0])
        _write_json(Path(args.out), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(1)
        return
    if args.command == "validate-smoke":
        result = validate_smoke(args.run_dir, args.trace, args.npu_tiles)
        _write_json(Path(args.out), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan)
    public = {key: value for key, value in result.items() if key not in ("summaries", "comparisons")}
    _write_json(Path(args.validation_out), public)
    _write_rows(Path(args.summary_out), result["summaries"])
    _write_rows(Path(args.comparisons_out), result["comparisons"])
    print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
