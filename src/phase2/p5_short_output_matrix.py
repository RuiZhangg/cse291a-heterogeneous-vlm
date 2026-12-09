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
    K_BASE_ORDER,
    OffloadSpec,
    _write_json,
    _write_rows,
    offload_order,
    read_plan,
    scv_slug,
    validate_matrix as validate_p2_matrix,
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


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[OffloadSpec]:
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
            for position, npu_tiles in enumerate(offload_order(block)):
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
    if len(specs) != 54 or len({spec.config_id for spec in specs}) != 54:
        errors.append("plan is not 54 unique configurations")
    if {spec.target_scv for spec in specs} != set(TARGET_SCVS):
        errors.append("target SCV coverage mismatch")
    positions = Counter((spec.npu_tiles, spec.position) for spec in specs)
    for npu_tiles in K_BASE_ORDER:
        values = [positions[(npu_tiles, position)] for position in range(6)]
        if max(values) - min(values) > 1:
            errors.append(f"position imbalance for k={npu_tiles}")
    result = validate_p2_matrix(
        root,
        plan_path,
        requests_expected=120,
        max_tokens=2,
        configurations_expected=54,
        blocks_expected=9,
    )
    result["errors"] = errors + result["errors"]
    result["valid"] = result["valid"] and not errors
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--trace-root", default=str(TRACE_ROOT))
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
        specs = matrix_specs(args.trace_root)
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
