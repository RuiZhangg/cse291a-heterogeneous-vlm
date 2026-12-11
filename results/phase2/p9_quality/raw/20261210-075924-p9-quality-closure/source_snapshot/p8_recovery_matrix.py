"""Plan and validate the 36-run P8 recovery-gap matrix."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.p7_stationary_matrix import POLICY_PATH, P7Spec, validate_single as validate_p7_single
from phase2.p8_recovery_trace_set import RECOVERY_GAPS_S, SEEDS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p8_recovery_traces"
METHODS = ("fixed-4", "fixed-5", "arrival")
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "recovery_gap_s",
    "method", "routing_policy", "fixed_k", "trace_path", "trace_hash",
    "realized_scv", "idc_2s", "idc_10s",
)


@dataclass(frozen=True)
class RecoverySpec:
    sequence: int
    block: int
    position: int
    config_id: str
    seed: int
    recovery_gap_s: float
    method: str
    routing_policy: str
    fixed_k: int
    trace_path: str
    trace_hash: str
    realized_scv: float
    idc_2s: float
    idc_10s: float


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[RecoverySpec]:
    root = Path(trace_root)
    manifest = json.loads((root / "manifest.json").read_text())
    records = {
        (int(row["seed"]), float(row["recovery_gap_s"])): row
        for row in manifest["records"]
    }
    specs: list[RecoverySpec] = []
    sequence = 1
    block = 0
    for seed_index, seed in enumerate(SEEDS):
        gap_order = RECOVERY_GAPS_S[seed_index:] + RECOVERY_GAPS_S[:seed_index]
        for recovery_gap_s in gap_order:
            row = records[(seed, recovery_gap_s)]
            method_order = METHODS[block % len(METHODS):] + METHODS[:block % len(METHODS)]
            for position, method in enumerate(method_order):
                routing_policy = "fixed" if method.startswith("fixed-") else method
                fixed_k = int(method.split("-")[1]) if method.startswith("fixed-") else 4
                specs.append(
                    RecoverySpec(
                        sequence=sequence,
                        block=block,
                        position=position,
                        config_id=(
                            f"{sequence:03d}-seed-{seed}-gap-{int(recovery_gap_s):02d}s-{method}"
                        ),
                        seed=seed,
                        recovery_gap_s=recovery_gap_s,
                        method=method,
                        routing_policy=routing_policy,
                        fixed_k=fixed_k,
                        trace_path=str(root / row["trace_path"]),
                        trace_hash=row["trace_hash"],
                        realized_scv=float(row["realized_scv"]),
                        idc_2s=float(row["idc_2s"]),
                        idc_10s=float(row["idc_10s"]),
                    )
                )
                sequence += 1
            block += 1
    return specs


def write_plan(path: str | Path, specs: list[RecoverySpec]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[RecoverySpec]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [
        RecoverySpec(
            sequence=int(row["sequence"]),
            block=int(row["block"]),
            position=int(row["position"]),
            config_id=row["config_id"],
            seed=int(row["seed"]),
            recovery_gap_s=float(row["recovery_gap_s"]),
            method=row["method"],
            routing_policy=row["routing_policy"],
            fixed_k=int(row["fixed_k"]),
            trace_path=row["trace_path"],
            trace_hash=row["trace_hash"],
            realized_scv=float(row["realized_scv"]),
            idc_2s=float(row["idc_2s"]),
            idc_10s=float(row["idc_10s"]),
        )
        for row in rows
    ]


def p7_spec(spec: RecoverySpec) -> P7Spec:
    return P7Spec(
        spec.sequence,
        spec.block,
        spec.position,
        spec.config_id,
        spec.seed,
        2.0,
        "P8_RECOVERY",
        0.0,
        spec.method,
        spec.routing_policy,
        spec.fixed_k,
        spec.trace_path,
        spec.trace_hash,
        spec.realized_scv,
        spec.idc_2s,
        spec.idc_10s,
    )


def validate_single(
    run_dir: str | Path,
    spec: RecoverySpec,
    policy_path: str | Path = POLICY_PATH,
) -> dict[str, Any]:
    result = validate_p7_single(run_dir, p7_spec(spec), policy_path, requests_expected=180, max_tokens=32)
    result["summary"].update(
        {
            "recovery_gap_s": spec.recovery_gap_s,
            "family": "JOINT_PRESSURE",
            "phase_requests": 60,
        }
    )
    return result


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate_matrix(
    root: str | Path,
    plan_path: str | Path,
    policy_path: str | Path = POLICY_PATH,
) -> dict[str, Any]:
    run_root = Path(root)
    specs = read_plan(plan_path)
    errors: list[str] = []
    summaries: list[dict[str, Any]] = []
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    if len(specs) != 36 or len({spec.config_id for spec in specs}) != 36:
        errors.append("plan is not 36 unique configurations")
    positions = {method: [spec.position for spec in specs if spec.method == method] for method in METHODS}
    for method, values in positions.items():
        counts = Counter(values)
        if set(counts) != set(range(3)) or max(counts.values()) - min(counts.values()) > 0:
            errors.append(f"method positions are unbalanced for {method}")
    for spec in specs:
        valid: list[tuple[Path, dict[str, Any]]] = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec, policy_path)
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
    complete_blocks = 0
    for block in range(12):
        group = [spec for spec in specs if spec.block == block]
        if len(group) != 3 or {spec.method for spec in group} != set(METHODS):
            errors.append(f"block {block}: invalid membership")
            continue
        if any(spec.config_id not in selected for spec in group):
            continue
        reference = None
        for spec in group:
            rows = _read(selected[spec.config_id][0] / "results.csv")
            paired = ([row["frame_id"] for row in rows], [row["planned_arrival_s"] for row in rows])
            if reference is None:
                reference = paired
            elif paired != reference:
                errors.append(f"block {block}: frames/arrivals differ")
        complete_blocks += 1
    return {
        "valid": not errors and len(summaries) == 36 and complete_blocks == 12,
        "errors": errors,
        "valid_configurations": len(summaries),
        "valid_blocks": complete_blocks,
        "summaries": summaries,
    }


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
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
    single.add_argument("--policy", default=str(POLICY_PATH))
    single.add_argument("--out", required=True)
    matrix = sub.add_parser("validate-matrix")
    matrix.add_argument("--root", required=True)
    matrix.add_argument("--plan", required=True)
    matrix.add_argument("--policy", default=str(POLICY_PATH))
    matrix.add_argument("--validation-out", required=True)
    matrix.add_argument("--summary-out", required=True)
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
        result = validate_single(args.run_dir, matches[0], args.policy)
        _json(Path(args.out), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan, args.policy)
    public = {key: value for key, value in result.items() if key != "summaries"}
    _json(Path(args.validation_out), public)
    _rows(Path(args.summary_out), result["summaries"])
    print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
