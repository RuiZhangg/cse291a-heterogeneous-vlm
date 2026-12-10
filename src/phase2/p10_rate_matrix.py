"""Plan and validate the 64-configuration P10 rate-generalization matrix."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.p2_offload_matrix import validate_single as validate_p2_single


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p10_rate_traces"
K_VALUES = (0, 2, 4, 5)
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "rate", "rate_slug",
    "seed", "target_scv", "scv_slug", "pattern", "rho", "npu_tiles",
    "offload_fraction", "trace_path", "trace_hash", "realized_scv",
    "idc_2s", "idc_10s", "planned_duration_s",
)


@dataclass(frozen=True)
class RateSpec:
    sequence: int; block: int; position: int; config_id: str
    rate: float; rate_slug: str; seed: int; target_scv: float; scv_slug: str
    pattern: str; rho: float; npu_tiles: int; offload_fraction: float
    trace_path: str; trace_hash: str; realized_scv: float
    idc_2s: float; idc_10s: float; planned_duration_s: float


def _slug(value: float) -> str:
    return format(value, "g").replace(".", "p")


def _k_order(block: int) -> tuple[int, ...]:
    shift = block % len(K_VALUES)
    return K_VALUES[shift:] + K_VALUES[:shift]


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[RateSpec]:
    root = Path(trace_root)
    manifest = json.loads((root / "manifest.json").read_text())
    records = {
        (float(row["rate"]), float(row["target_scv"]), int(row["seed"]), row["pattern"]): row
        for row in manifest["records"]
    }
    # The first two blocks are the low-pressure and high-pressure gate cells.
    blocks = [
        (0.7, 1.0, 101, "RHO_020"), (1.3, 4.0, 101, "RHO_085"),
    ]
    blocks.extend(
        (rate, target, seed, pattern)
        for seed in (101, 202) for target in (1.0, 4.0)
        for pattern in ("RHO_020", "RHO_085") for rate in (0.7, 1.3)
        if (rate, target, seed, pattern) not in set(blocks)
    )
    specs: list[RateSpec] = []
    sequence = 1
    for block, (rate, target, seed, pattern) in enumerate(blocks):
        row = records[(rate, target, seed, pattern)]
        for position, k in enumerate(_k_order(block)):
            specs.append(RateSpec(
                sequence=sequence, block=block, position=position,
                config_id=(f"{sequence:03d}-rate-{_slug(rate)}-scv-{_slug(target)}-"
                           f"seed-{seed}-{pattern.lower().replace('_', '-')}-knpu-{k}"),
                rate=rate, rate_slug=_slug(rate), seed=seed, target_scv=target,
                scv_slug=_slug(target), pattern=pattern, rho=float(row["rho"]),
                npu_tiles=k, offload_fraction=k / 5, trace_path=str(root / row["trace_path"]),
                trace_hash=row["trace_hash"], realized_scv=float(row["realized_scv"]),
                idc_2s=float(row["idc_2s"]), idc_10s=float(row["idc_10s"]),
                planned_duration_s=float(row["planned_duration_s"]),
            ))
            sequence += 1
    return specs


def write_plan(path: str | Path, specs: list[RateSpec]) -> None:
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[RateSpec]:
    with Path(path).open(newline="") as handle: rows = list(csv.DictReader(handle, delimiter="\t"))
    return [RateSpec(
        sequence=int(row["sequence"]), block=int(row["block"]), position=int(row["position"]), config_id=row["config_id"],
        rate=float(row["rate"]), rate_slug=row["rate_slug"], seed=int(row["seed"]), target_scv=float(row["target_scv"]),
        scv_slug=row["scv_slug"], pattern=row["pattern"], rho=float(row["rho"]), npu_tiles=int(row["npu_tiles"]),
        offload_fraction=float(row["offload_fraction"]), trace_path=row["trace_path"], trace_hash=row["trace_hash"],
        realized_scv=float(row["realized_scv"]), idc_2s=float(row["idc_2s"]), idc_10s=float(row["idc_10s"]),
        planned_duration_s=float(row["planned_duration_s"]),
    ) for row in rows]


def validate_single(run_dir: str | Path, spec: RateSpec) -> dict[str, Any]:
    result = validate_p2_single(run_dir, spec, target_rate=spec.rate)
    result["summary"].update({
        "rate": spec.rate, "pattern": spec.pattern, "rho": spec.rho,
        "idc_2s": spec.idc_2s, "idc_10s": spec.idc_10s,
        "planned_duration_s": spec.planned_duration_s,
    })
    return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def validate_matrix(root: str | Path, plan_path: str | Path) -> dict[str, Any]:
    run_root = Path(root); specs = read_plan(plan_path)
    errors: list[str] = []; summaries: list[dict[str, Any]] = []; selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    if len(specs) != 64 or len({spec.config_id for spec in specs}) != 64:
        errors.append("plan is not 64 unique configurations")
    for spec in specs:
        valid = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec)
            if result["valid"]: valid.append((attempt, result))
        if not valid:
            errors.append(f"{spec.config_id}: no valid attempt"); continue
        attempt, result = valid[-1]; selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"]); summary["attempt_path"] = str(attempt.relative_to(run_root)); summaries.append(summary)
    complete_blocks = 0
    for block in range(16):
        group = [spec for spec in specs if spec.block == block]
        if len(group) != 4 or {spec.npu_tiles for spec in group} != set(K_VALUES):
            errors.append(f"block {block}: invalid action membership"); continue
        if any(spec.config_id not in selected for spec in group): continue
        rows = {spec.npu_tiles: _read_csv(selected[spec.config_id][0] / "results.csv") for spec in group}
        frames = [row["frame_id"] for row in rows[0]]; arrivals = [row["planned_arrival_s"] for row in rows[0]]
        for k in K_VALUES[1:]:
            if [row["frame_id"] for row in rows[k]] != frames: errors.append(f"block {block}: frames differ at k={k}")
            if [row["planned_arrival_s"] for row in rows[k]] != arrivals: errors.append(f"block {block}: arrivals differ at k={k}")
        complete_blocks += 1
    return {"valid": not errors and len(summaries) == 64 and complete_blocks == 16,
            "errors": errors, "valid_configurations": len(summaries), "valid_blocks": complete_blocks, "summaries": summaries}


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan"); plan.add_argument("--trace-root", default=str(TRACE_ROOT)); plan.add_argument("--out", required=True)
    single = sub.add_parser("validate-single"); single.add_argument("--run-dir", required=True); single.add_argument("--plan", required=True); single.add_argument("--config-id", required=True); single.add_argument("--out", required=True)
    matrix = sub.add_parser("validate-matrix"); matrix.add_argument("--root", required=True); matrix.add_argument("--plan", required=True); matrix.add_argument("--validation-out", required=True); matrix.add_argument("--summary-out", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        specs = matrix_specs(args.trace_root); write_plan(args.out, specs); print(f"wrote {len(specs)} configurations"); return
    if args.command == "validate-single":
        matches = [spec for spec in read_plan(args.plan) if spec.config_id == args.config_id]
        if len(matches) != 1: raise SystemExit(f"expected one spec, found {len(matches)}")
        result = validate_single(args.run_dir, matches[0]); _write_json(Path(args.out), result); print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]: raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan); public = {key: value for key, value in result.items() if key != "summaries"}
    _write_json(Path(args.validation_out), public); _write_rows(Path(args.summary_out), result["summaries"]); print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__": main()
