"""Plan and validate the 96-run held-out P11 policy matrix."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.p7_stationary_matrix import P7Spec, validate_single as validate_p7_single
from phase2.arrival_traces import read_trace_csv, trace_diagnostics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p11_heldout_traces"
POLICY_PATH = PROJECT_ROOT / "configs/phase2/p11_policy.json"
METHODS = ("fixed-2", "fixed-4", "fixed-5", "arrival", "rate", "guard")
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "rate", "seed",
    "target_scv", "pattern", "rho", "method", "routing_policy", "fixed_k",
    "trace_path", "trace_hash", "realized_scv", "idc_2s", "idc_10s",
    "planned_duration_s",
)


@dataclass(frozen=True)
class P11Spec:
    sequence: int; block: int; position: int; config_id: str
    rate: float; seed: int; target_scv: float; pattern: str; rho: float
    method: str; routing_policy: str; fixed_k: int
    trace_path: str; trace_hash: str; realized_scv: float
    idc_2s: float; idc_10s: float; planned_duration_s: float


def slug(value: float) -> str:
    return format(value, "g").replace(".", "p")


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[P11Spec]:
    root = Path(trace_root); manifest = json.loads((root / "manifest.json").read_text())
    records = {(float(r["rate"]), float(r["target_scv"]), int(r["seed"]), r["pattern"]): r for r in manifest["records"]}
    first = [(0.7, 1.0, 1313, "RHO_020"), (1.3, 4.0, 1313, "RHO_085")]
    blocks = first + [
        (rate, target, seed, pattern)
        for seed in (1313, 1414) for target in (1.0, 4.0)
        for pattern in ("RHO_020", "RHO_085") for rate in (0.7, 1.3)
        if (rate, target, seed, pattern) not in set(first)
    ]
    specs = []; sequence = 1
    for block, (rate, target, seed, pattern) in enumerate(blocks):
        row = records[(rate, target, seed, pattern)]
        order = METHODS[block % len(METHODS):] + METHODS[:block % len(METHODS)]
        for position, method in enumerate(order):
            if method.startswith("fixed-"):
                routing_policy, fixed_k = "fixed", int(method.split("-")[1])
            else:
                routing_policy, fixed_k = method, 4
            specs.append(P11Spec(
                sequence, block, position,
                f"{sequence:03d}-rate-{slug(rate)}-scv-{slug(target)}-seed-{seed}-{pattern.lower().replace('_', '-')}-{method}",
                rate, seed, target, pattern, float(row["rho"]), method,
                routing_policy, fixed_k, str(root / row["trace_path"]),
                row["trace_hash"], float(row["realized_scv"]),
                float(row["idc_2s"]), float(row["idc_10s"]),
                float(row["planned_duration_s"]),
            )); sequence += 1
    return specs


def write_plan(path: str | Path, specs: list[P11Spec]) -> None:
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[P11Spec]:
    with Path(path).open(newline="") as handle: rows = list(csv.DictReader(handle, delimiter="\t"))
    return [P11Spec(
        int(r["sequence"]), int(r["block"]), int(r["position"]), r["config_id"],
        float(r["rate"]), int(r["seed"]), float(r["target_scv"]), r["pattern"],
        float(r["rho"]), r["method"], r["routing_policy"], int(r["fixed_k"]),
        r["trace_path"], r["trace_hash"], float(r["realized_scv"]),
        float(r["idc_2s"]), float(r["idc_10s"]), float(r["planned_duration_s"]),
    ) for r in rows]


def as_p7(spec: P11Spec) -> P7Spec:
    return P7Spec(
        spec.sequence, spec.block, spec.position, spec.config_id, spec.seed,
        spec.target_scv, spec.pattern, spec.rho, spec.method,
        spec.routing_policy, spec.fixed_k, spec.trace_path, spec.trace_hash,
        spec.realized_scv, spec.idc_2s, spec.idc_10s,
    )


def validate_single(run_dir: str | Path, spec: P11Spec, policy_path: str | Path = POLICY_PATH, *, requests_expected: int = 120, max_tokens: int = 32) -> dict[str, Any]:
    result = validate_p7_single(run_dir, as_p7(spec), policy_path, requests_expected=requests_expected, max_tokens=max_tokens)
    try:
        config = json.loads((Path(run_dir) / "config.json").read_text())
        if abs(float(config.get("rate")) - spec.rate) > 1e-12:
            result["errors"].append(f"config rate {config.get('rate')} expected {spec.rate}")
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        result["errors"].append(f"rate validation failure: {error}")
    result["summary"].update({
        "rate": spec.rate, "pattern": spec.pattern, "rho": spec.rho,
        "planned_duration_s": spec.planned_duration_s,
    })
    result["valid"] = not result["errors"]
    return result


def validate_smoke(run_dir: str | Path, trace_path: str | Path, method: str, rate: float, policy_path: str | Path = POLICY_PATH) -> dict[str, Any]:
    if method not in ("rate", "guard"): raise ValueError("smoke method must be rate or guard")
    trace = read_trace_csv(trace_path); diagnostics = trace_diagnostics(trace)
    spec = P11Spec(
        1, 0, 0, "smoke", rate, trace.seed, trace.target_scv, "SMOKE", 0.0,
        method, method, 4, str(trace_path), trace.trace_hash,
        float(diagnostics["realized_scv"]), 0.0, 0.0, trace.planned_duration_s,
    )
    return validate_single(run_dir, spec, policy_path, requests_expected=trace.requests, max_tokens=2)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def validate_matrix(root: str | Path, plan_path: str | Path, policy_path: str | Path = POLICY_PATH) -> dict[str, Any]:
    run_root = Path(root); specs = read_plan(plan_path); errors = []; summaries = []; selected = {}
    if len(specs) != 96 or len({s.config_id for s in specs}) != 96: errors.append("plan is not 96 unique configurations")
    position_counts = {(m, p): sum(s.method == m and s.position == p for s in specs) for m in METHODS for p in range(6)}
    if any(max(position_counts[(m, p)] for p in range(6)) - min(position_counts[(m, p)] for p in range(6)) > 1 for m in METHODS):
        errors.append("method position imbalance exceeds one")
    for spec in specs:
        valid = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec, policy_path)
            if result["valid"]: valid.append((attempt, result))
        if not valid: errors.append(f"{spec.config_id}: no valid attempt"); continue
        attempt, result = valid[-1]; selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"]); summary["attempt_path"] = str(attempt.relative_to(run_root)); summaries.append(summary)
    complete_blocks = 0
    for block in range(16):
        group = [s for s in specs if s.block == block]
        if len(group) != 6 or {s.method for s in group} != set(METHODS): errors.append(f"block {block}: invalid methods"); continue
        if any(s.config_id not in selected for s in group): continue
        reference = None
        for spec in group:
            rows = read_csv(selected[spec.config_id][0] / "results.csv")
            paired = ([r["frame_id"] for r in rows], [r["planned_arrival_s"] for r in rows])
            if reference is None: reference = paired
            elif paired != reference: errors.append(f"block {block}: frames/arrivals differ")
        complete_blocks += 1
    return {"valid": not errors and len(summaries) == 96 and complete_blocks == 16,
            "errors": errors, "valid_configurations": len(summaries), "valid_blocks": complete_blocks, "summaries": summaries}


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan"); plan.add_argument("--trace-root", default=str(TRACE_ROOT)); plan.add_argument("--out", required=True)
    single = sub.add_parser("validate-single"); single.add_argument("--run-dir", required=True); single.add_argument("--plan", required=True); single.add_argument("--config-id", required=True); single.add_argument("--policy", default=str(POLICY_PATH)); single.add_argument("--out", required=True)
    smoke = sub.add_parser("validate-smoke"); smoke.add_argument("--run-dir", required=True); smoke.add_argument("--trace", required=True); smoke.add_argument("--method", choices=("rate", "guard"), required=True); smoke.add_argument("--rate", type=float, required=True); smoke.add_argument("--policy", default=str(POLICY_PATH)); smoke.add_argument("--out", required=True)
    matrix = sub.add_parser("validate-matrix"); matrix.add_argument("--root", required=True); matrix.add_argument("--plan", required=True); matrix.add_argument("--policy", default=str(POLICY_PATH)); matrix.add_argument("--validation-out", required=True); matrix.add_argument("--summary-out", required=True)
    args = parser.parse_args()
    if args.command == "plan":
        specs = matrix_specs(args.trace_root); write_plan(args.out, specs); print(f"wrote {len(specs)} configurations"); return
    if args.command == "validate-single":
        matches = [s for s in read_plan(args.plan) if s.config_id == args.config_id]
        if len(matches) != 1: raise SystemExit(f"expected one spec, found {len(matches)}")
        result = validate_single(args.run_dir, matches[0], args.policy); write_json(Path(args.out), result); print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]: raise SystemExit(1)
        return
    if args.command == "validate-smoke":
        result = validate_smoke(args.run_dir, args.trace, args.method, args.rate, args.policy); write_json(Path(args.out), result); print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]: raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan, args.policy); public = {k: v for k, v in result.items() if k != "summaries"}
    write_json(Path(args.validation_out), public); write_rows(Path(args.summary_out), result["summaries"]); print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
