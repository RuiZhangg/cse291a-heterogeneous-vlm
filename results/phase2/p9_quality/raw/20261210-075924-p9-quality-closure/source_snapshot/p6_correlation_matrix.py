"""Plan and validate the 48 new P6 correlated-arrival configurations."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.arrival_traces import read_trace_csv, trace_diagnostics
from phase2.p2_offload_matrix import validate_single as validate_p2_single


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p6_traces"
K_VALUES = (0, 2, 4, 5)
PATTERNS = ("SHORT_CORR", "LONG_CORR")
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "target_scv",
    "scv_slug", "pattern", "rho", "npu_tiles", "offload_fraction",
    "trace_path", "trace_hash", "realized_scv",
)


@dataclass(frozen=True)
class CorrelationSpec:
    sequence: int
    block: int
    position: int
    config_id: str
    seed: int
    target_scv: float
    scv_slug: str
    pattern: str
    rho: float
    npu_tiles: int
    offload_fraction: float
    trace_path: str
    trace_hash: str
    realized_scv: float


def _slug(value: float) -> str:
    return format(value, "g").replace(".", "p")


def _k_order(block: int) -> tuple[int, ...]:
    shift = block % len(K_VALUES)
    return K_VALUES[shift:] + K_VALUES[:shift]


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[CorrelationSpec]:
    root = Path(trace_root)
    manifest = json.loads((root / "manifest.json").read_text())
    records = {
        (float(row["target_scv"]), int(row["seed"]), row["pattern"]): row
        for row in manifest["records"]
    }
    specs: list[CorrelationSpec] = []
    sequence = 1
    block = 0
    for target_scv in (1.0, 4.0):
        for seed_index, seed in enumerate((101, 202, 303)):
            pattern_order = PATTERNS if (seed_index + int(target_scv)) % 2 else tuple(reversed(PATTERNS))
            for pattern in pattern_order:
                record = records[(target_scv, seed, pattern)]
                for position, k in enumerate(_k_order(block)):
                    specs.append(CorrelationSpec(
                        sequence=sequence,
                        block=block,
                        position=position,
                        config_id=(
                            f"{sequence:03d}-scv-{_slug(target_scv)}-seed-{seed}-"
                            f"{pattern.lower().replace('_', '-')}-knpu-{k}"
                        ),
                        seed=seed,
                        target_scv=target_scv,
                        scv_slug=_slug(target_scv),
                        pattern=pattern,
                        rho=float(record["rho"]),
                        npu_tiles=k,
                        offload_fraction=k / 5.0,
                        trace_path=str(root / record["trace_path"]),
                        trace_hash=record["trace_hash"],
                        realized_scv=float(record["realized_scv"]),
                    ))
                    sequence += 1
                block += 1
    return specs


def write_plan(path: str | Path, specs: list[CorrelationSpec]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[CorrelationSpec]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [CorrelationSpec(
        sequence=int(row["sequence"]), block=int(row["block"]),
        position=int(row["position"]), config_id=row["config_id"],
        seed=int(row["seed"]), target_scv=float(row["target_scv"]),
        scv_slug=row["scv_slug"], pattern=row["pattern"], rho=float(row["rho"]),
        npu_tiles=int(row["npu_tiles"]), offload_fraction=float(row["offload_fraction"]),
        trace_path=row["trace_path"], trace_hash=row["trace_hash"],
        realized_scv=float(row["realized_scv"]),
    ) for row in rows]


def validate_single(run_dir: str | Path, spec: CorrelationSpec) -> dict[str, Any]:
    result = validate_p2_single(run_dir, spec)
    result["summary"]["pattern"] = spec.pattern
    result["summary"]["rho"] = spec.rho
    return result


def validate_smoke(run_dir: str | Path, trace_path: str | Path, npu_tiles: int) -> dict[str, Any]:
    trace = read_trace_csv(trace_path)
    diagnostics = trace_diagnostics(trace)
    spec = CorrelationSpec(
        sequence=1, block=0, position=0, config_id="p6-smoke",
        seed=trace.seed, target_scv=trace.target_scv,
        scv_slug=_slug(trace.target_scv), pattern="SMOKE", rho=0.0,
        npu_tiles=npu_tiles, offload_fraction=npu_tiles / 5,
        trace_path=str(trace_path), trace_hash=trace.trace_hash,
        realized_scv=float(diagnostics["realized_scv"]),
    )
    return validate_p2_single(
        run_dir, spec, requests_expected=trace.requests, max_tokens=2
    )


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate_matrix(root: str | Path, plan_path: str | Path) -> dict[str, Any]:
    run_root = Path(root)
    specs = read_plan(plan_path)
    errors: list[str] = []
    summaries: list[dict[str, Any]] = []
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    if len(specs) != 48 or len({spec.config_id for spec in specs}) != 48:
        errors.append("plan is not the expected 48 unique configurations")
    for spec in specs:
        valid: list[tuple[Path, dict[str, Any]]] = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec)
            if result["valid"]:
                valid.append((attempt, result))
        if not valid:
            errors.append(f"{spec.config_id}: no valid attempt")
            continue
        attempt, result = valid[-1]
        selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"])
        summary["attempt_path"] = str(attempt.relative_to(run_root))
        summaries.append(summary)

    comparisons: list[dict[str, Any]] = []
    complete_blocks = 0
    for block in range(12):
        group = [spec for spec in specs if spec.block == block]
        if len(group) != 4 or {spec.npu_tiles for spec in group} != set(K_VALUES):
            errors.append(f"block {block}: invalid four-level plan")
            continue
        if any(spec.config_id not in selected for spec in group):
            continue
        rows = {spec.npu_tiles: _read_csv(selected[spec.config_id][0] / "results.csv") for spec in group}
        reference_frames = [row["frame_id"] for row in rows[0]]
        reference_arrivals = [row["planned_arrival_s"] for row in rows[0]]
        for k in K_VALUES[1:]:
            if [row["frame_id"] for row in rows[k]] != reference_frames:
                errors.append(f"block {block}: frame order differs at k={k}")
            if [row["planned_arrival_s"] for row in rows[k]] != reference_arrivals:
                errors.append(f"block {block}: arrivals differ at k={k}")
        complete_blocks += 1
        for spec in group:
            summary = selected[spec.config_id][1]["summary"]
            comparisons.append({
                "block": block, "seed": spec.seed, "target_scv": spec.target_scv,
                "pattern": spec.pattern, "rho": spec.rho, "npu_tiles": spec.npu_tiles,
                "trace_hash": spec.trace_hash, "config_id": spec.config_id,
                **{metric: summary[metric] for metric in (
                    "e2e_ms_p50", "e2e_ms_p95",
                    "external_ttft_ms_p50", "external_ttft_ms_p95",
                    "decoder_wait_ms_p50", "decoder_wait_ms_p95",
                    "vision_total_ms_p50", "vision_total_ms_p95",
                )},
            })
    return {
        "valid": not errors and len(summaries) == 48 and complete_blocks == 12,
        "errors": errors,
        "valid_configurations": len(summaries),
        "valid_blocks": complete_blocks,
        "summaries": summaries,
        "comparisons": comparisons,
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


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
    matrix = sub.add_parser("validate-matrix")
    matrix.add_argument("--root", required=True)
    matrix.add_argument("--plan", required=True)
    matrix.add_argument("--validation-out", required=True)
    matrix.add_argument("--summary-out", required=True)
    matrix.add_argument("--comparisons-out", required=True)
    smoke = sub.add_parser("validate-smoke")
    smoke.add_argument("--run-dir", required=True)
    smoke.add_argument("--trace", required=True)
    smoke.add_argument("--npu-tiles", type=int, required=True)
    smoke.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        specs = matrix_specs(args.trace_root)
        write_plan(args.out, specs)
        print(f"wrote {len(specs)} configurations to {args.out}")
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
    _write_json(Path(args.validation_out), {key: value for key, value in result.items() if key not in ("summaries", "comparisons")})
    _write_rows(Path(args.summary_out), result["summaries"])
    _write_rows(Path(args.comparisons_out), result["comparisons"])
    print(json.dumps({key: value for key, value in result.items() if key not in ("summaries", "comparisons")}, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
