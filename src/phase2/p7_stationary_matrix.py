"""Plan and validate the 108-run held-out stationary P7 policy matrix."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import read_trace_csv, trace_diagnostics
from phase2.offload_plan import make_tile_plan, plan_signature
from phase2.p1_endpoint_matrix import PRIMARY_METRICS
from phase2.p7_policy import ACTIONS, RoutingObservation, choose_routing, config_hash, load_policy_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p7_stationary_traces"
POLICY_PATH = PROJECT_ROOT / "configs/phase2/p7_policy.json"
METHODS = ("fixed-0", "fixed-2", "fixed-4", "fixed-5", "arrival", "queue")
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "target_scv",
    "pattern", "rho", "method", "routing_policy", "fixed_k", "trace_path",
    "trace_hash", "realized_scv", "idc_2s", "idc_10s",
)


@dataclass(frozen=True)
class P7Spec:
    sequence: int; block: int; position: int; config_id: str
    seed: int; target_scv: float; pattern: str; rho: float
    method: str; routing_policy: str; fixed_k: int
    trace_path: str; trace_hash: str; realized_scv: float
    idc_2s: float; idc_10s: float


def _slug(value: float) -> str: return format(value, "g").replace(".", "p")


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[P7Spec]:
    root = Path(trace_root); manifest = json.loads((root / "manifest.json").read_text())
    records = {(float(r["target_scv"]), int(r["seed"]), r["pattern"]): r for r in manifest["records"]}
    specs: list[P7Spec] = []; sequence = 1; block = 0
    patterns = ("RHO_020", "RHO_078", "RHO_085")
    for target in (1.0, 4.0):
        for seed_index, seed in enumerate((404, 505, 606)):
            shift = (seed_index + int(target)) % len(patterns)
            for pattern in patterns[shift:] + patterns[:shift]:
                row = records[(target, seed, pattern)]
                method_order = METHODS[block % len(METHODS):] + METHODS[:block % len(METHODS)]
                for position, method in enumerate(method_order):
                    if method.startswith("fixed-"):
                        routing_policy, fixed_k = "fixed", int(method.split("-")[1])
                    else:
                        routing_policy, fixed_k = method, 4
                    specs.append(P7Spec(
                        sequence, block, position,
                        f"{sequence:03d}-scv-{_slug(target)}-seed-{seed}-{pattern.lower().replace('_', '-')}-{method}",
                        seed, target, pattern, float(row["rho"]), method,
                        routing_policy, fixed_k, str(root / row["trace_path"]),
                        row["trace_hash"], float(row["realized_scv"]),
                        float(row["idc_2s"]), float(row["idc_10s"]),
                    )); sequence += 1
                block += 1
    return specs


def write_plan(path: str | Path, specs: list[P7Spec]) -> None:
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n")
        writer.writeheader(); writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[P7Spec]:
    with Path(path).open(newline="") as handle: rows = list(csv.DictReader(handle, delimiter="\t"))
    return [P7Spec(
        int(r["sequence"]), int(r["block"]), int(r["position"]), r["config_id"],
        int(r["seed"]), float(r["target_scv"]), r["pattern"], float(r["rho"]),
        r["method"], r["routing_policy"], int(r["fixed_k"]), r["trace_path"],
        r["trace_hash"], float(r["realized_scv"]), float(r["idc_2s"]), float(r["idc_10s"]),
    ) for r in rows]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def _stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {"mean": float(array.mean()), "p50": float(np.percentile(array, 50)),
            "p95": float(np.percentile(array, 95)), "max": float(array.max())}


def validate_single(run_dir: str | Path, spec: P7Spec, policy_path: str | Path = POLICY_PATH, *, requests_expected: int = 120, max_tokens: int = 32) -> dict[str, Any]:
    path = Path(run_dir); errors: list[str] = []
    try:
        if (path / "exit_code.txt").read_text().strip() != "0": errors.append("process exit code is not zero")
        run_config = json.loads((path / "config.json").read_text())
        requests = _read_csv(path / "results.csv"); tiles = _read_csv(path / "tiles.csv")
        trace = read_trace_csv(path / "trace.csv"); frozen = read_trace_csv(spec.trace_path)
        policy = load_policy_config(policy_path); digest = config_hash(policy)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {"valid": False, "errors": [f"artifact read failure: {error}"], "summary": {}}
    if len(requests) != requests_expected: errors.append(f"expected {requests_expected} requests, found {len(requests)}")
    if len(tiles) != requests_expected * 5: errors.append(f"expected {requests_expected * 5} tiles, found {len(tiles)}")
    expected_config = {"completed_requests": requests_expected, "tile_records": requests_expected * 5,
        "routing_policy": spec.routing_policy, "npu_tiles": spec.fixed_k, "policy_config_hash": digest,
        "trace_hash": spec.trace_hash, "requests": requests_expected, "max_tokens": max_tokens,
        "seed": spec.seed, "target_scv": spec.target_scv, "tiles_total": 5}
    for key, value in expected_config.items():
        if run_config.get(key) != value: errors.append(f"config {key}={run_config.get(key)!r}, expected {value!r}")
    if run_config.get("errors"): errors.append(f"harness errors: {run_config['errors']}")
    if trace.trace_hash != spec.trace_hash or frozen.trace_hash != spec.trace_hash or trace.gaps_s.tobytes() != frozen.gaps_s.tobytes():
        errors.append("saved/frozen trace mismatch")
    rows_by_id = {int(row["request_id"]): row for row in requests}
    if sorted(rows_by_id) != list(range(requests_expected)): errors.append("request IDs incomplete or duplicated")
    tile_map = {(int(row["request_id"]), int(row["tile_index"])): row for row in tiles}
    if len(tile_map) != requests_expected * 5: errors.append("tile identities incomplete or duplicated")
    arrivals = tuple(float(value) for value in frozen.arrivals_s)
    for request_id in sorted(rows_by_id):
        row = rows_by_id[request_id]
        try:
            observation = RoutingObservation(
                request_id=request_id, planned_arrival_s=arrivals[request_id],
                previous_arrivals_s=arrivals[:request_id],
                gpu_tiles_outstanding=int(row["policy_gpu_tiles_outstanding"]),
                npu_tiles_outstanding=int(row["policy_npu_tiles_outstanding"]),
                decoder_requests_outstanding=int(row["policy_decoder_requests_outstanding"]),
                previous_k=int(row["previous_npu_tiles"]),
            )
            decision = choose_routing(spec.routing_policy, policy, observation, fixed_k=spec.fixed_k)
            selected = int(row["selected_npu_tiles"])
            if selected != decision.selected_k: errors.append(f"request {request_id} policy decision mismatch")
            if row["routing_policy"] != spec.routing_policy or row["policy_config_hash"] != digest:
                errors.append(f"request {request_id} policy metadata mismatch")
            if row["arrival_bin_2s"] != decision.arrival_bin_2s or row["arrival_bin_10s"] != decision.arrival_bin_10s:
                errors.append(f"request {request_id} arrival-bin mismatch")
            if int(row["arrival_lookup_k"]) != decision.arrival_lookup_k:
                errors.append(f"request {request_id} lookup mismatch")
            if row["policy_candidate_scores_s"] != decision.score_signature:
                errors.append(f"request {request_id} score signature mismatch")
            if spec.routing_policy in ("rate", "guard") and row.get("policy_guard_reason", "") != decision.guard_reason:
                errors.append(f"request {request_id} guard reason mismatch")
            if float(row["policy_overhead_ms"]) < 0: errors.append(f"request {request_id} negative policy overhead")
            expected_plan = make_tile_plan(total_tiles=5, npu_tiles=selected, request_id=request_id)
            if row["tile_assignment"] != plan_signature(expected_plan) or int(row["tiles_npu"]) != selected:
                errors.append(f"request {request_id} request plan mismatch")
            for tile_index, device in enumerate(expected_plan):
                tile = tile_map[(request_id, tile_index)]
                if tile["planned_device"] != device or tile["actual_device"] != device:
                    errors.append(f"tile {request_id}/{tile_index} device mismatch")
            if abs(float(row["planned_arrival_s"]) - arrivals[request_id]) > 1e-12:
                errors.append(f"request {request_id} arrival mismatch")
            if not 0 <= int(row["output_tokens"]) <= max_tokens: errors.append(f"request {request_id} token count invalid")
            if row["error"] or row["fallback_reason"]: errors.append(f"request {request_id} error/fallback")
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"request {request_id} validation failure: {error}")
    summary: dict[str, Any] = {"config_id": spec.config_id, "sequence": spec.sequence,
        "block": spec.block, "position": spec.position, "seed": spec.seed,
        "target_scv": spec.target_scv, "realized_scv": spec.realized_scv,
        "pattern": spec.pattern, "rho": spec.rho, "idc_2s": spec.idc_2s,
        "idc_10s": spec.idc_10s, "method": spec.method,
        "routing_policy": spec.routing_policy, "fixed_k": spec.fixed_k,
        "trace_hash": spec.trace_hash, "request_count": len(requests), "tile_count": len(tiles)}
    if requests:
        for metric in PRIMARY_METRICS:
            for statistic, value in _stats([float(row[metric]) for row in requests]).items(): summary[f"{metric}_{statistic}"] = value
        for metric in ("policy_overhead_ms", "selected_npu_tiles", "gpu_tiles_outstanding_at_arrival", "npu_tiles_outstanding_at_arrival", "decoder_requests_outstanding_at_arrival"):
            for statistic, value in _stats([float(row[metric]) for row in requests]).items(): summary[f"{metric}_{statistic}"] = value
    return {"valid": not errors, "errors": errors, "summary": summary}


def validate_matrix(root: str | Path, plan_path: str | Path, policy_path: str | Path = POLICY_PATH) -> dict[str, Any]:
    run_root = Path(root); specs = read_plan(plan_path); errors: list[str] = []; summaries = []; selected = {}
    if len(specs) != 108 or len({spec.config_id for spec in specs}) != 108: errors.append("plan is not 108 unique configurations")
    for spec in specs:
        valid = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec, policy_path)
            if result["valid"]: valid.append((attempt, result))
        if not valid: errors.append(f"{spec.config_id}: no valid attempt"); continue
        attempt, result = valid[-1]; selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"]); summary["attempt_path"] = str(attempt.relative_to(run_root)); summaries.append(summary)
    complete_blocks = 0
    for block in range(18):
        group = [spec for spec in specs if spec.block == block]
        if len(group) != 6 or {spec.method for spec in group} != set(METHODS): errors.append(f"block {block}: invalid method membership"); continue
        if any(spec.config_id not in selected for spec in group): continue
        reference = None
        for spec in group:
            rows = _read_csv(selected[spec.config_id][0] / "results.csv")
            paired = ([row["frame_id"] for row in rows], [row["planned_arrival_s"] for row in rows])
            if reference is None: reference = paired
            elif paired != reference: errors.append(f"block {block}: frames/arrivals differ")
        complete_blocks += 1
    return {"valid": not errors and len(summaries) == 108 and complete_blocks == 18,
        "errors": errors, "valid_configurations": len(summaries), "valid_blocks": complete_blocks, "summaries": summaries}


def validate_smoke(run_dir: str | Path, trace_path: str | Path, method: str, policy_path: str | Path = POLICY_PATH) -> dict[str, Any]:
    if method not in METHODS: raise ValueError(f"unknown method {method}")
    trace = read_trace_csv(trace_path); diagnostics = trace_diagnostics(trace)
    routing_policy = "fixed" if method.startswith("fixed-") else method
    fixed_k = int(method.split("-")[1]) if method.startswith("fixed-") else 4
    spec = P7Spec(1, 0, 0, "smoke", trace.seed, trace.target_scv, "SMOKE", 0.0,
        method, routing_policy, fixed_k, str(trace_path), trace.trace_hash,
        float(diagnostics["realized_scv"]), 0.0, 0.0)
    return validate_single(run_dir, spec, policy_path, requests_expected=trace.requests, max_tokens=2)


def _json(path: Path, value: Any) -> None: path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
def _rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row}); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle: writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan"); plan.add_argument("--trace-root", default=str(TRACE_ROOT)); plan.add_argument("--out", required=True)
    single = sub.add_parser("validate-single"); single.add_argument("--run-dir", required=True); single.add_argument("--plan", required=True); single.add_argument("--config-id", required=True); single.add_argument("--policy", default=str(POLICY_PATH)); single.add_argument("--requests", type=int, default=120); single.add_argument("--max-tokens", type=int, default=32); single.add_argument("--out", required=True)
    smoke = sub.add_parser("validate-smoke"); smoke.add_argument("--run-dir", required=True); smoke.add_argument("--trace", required=True); smoke.add_argument("--method", required=True); smoke.add_argument("--policy", default=str(POLICY_PATH)); smoke.add_argument("--out", required=True)
    matrix = sub.add_parser("validate-matrix"); matrix.add_argument("--root", required=True); matrix.add_argument("--plan", required=True); matrix.add_argument("--policy", default=str(POLICY_PATH)); matrix.add_argument("--validation-out", required=True); matrix.add_argument("--summary-out", required=True)
    args = parser.parse_args()
    if args.command == "plan": specs = matrix_specs(args.trace_root); write_plan(args.out, specs); print(f"wrote {len(specs)} configurations"); return
    if args.command == "validate-single":
        matches = [s for s in read_plan(args.plan) if s.config_id == args.config_id]
        if len(matches) != 1: raise SystemExit(f"expected one spec, found {len(matches)}")
        result = validate_single(args.run_dir, matches[0], args.policy, requests_expected=args.requests, max_tokens=args.max_tokens); _json(Path(args.out), result); print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]: raise SystemExit(1)
        return
    if args.command == "validate-smoke":
        result = validate_smoke(args.run_dir, args.trace, args.method, args.policy); _json(Path(args.out), result); print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]: raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan, args.policy); public = {k: v for k, v in result.items() if k != "summaries"}
    _json(Path(args.validation_out), public); _rows(Path(args.summary_out), result["summaries"]); print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__": main()
