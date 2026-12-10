"""Plan, validate, and summarize the P2 within-request offload matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import read_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature
from phase2.p1_endpoint_matrix import PRIMARY_METRICS, TRACE_ORDERS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p1_traces"
K_BASE_ORDER = (0, 2, 4, 5, 3, 1)
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "target_scv",
    "scv_slug", "npu_tiles", "offload_fraction", "trace_path", "trace_hash",
    "realized_scv",
)


@dataclass(frozen=True)
class OffloadSpec:
    sequence: int
    block: int
    position: int
    config_id: str
    seed: int
    target_scv: float
    scv_slug: str
    npu_tiles: int
    offload_fraction: float
    trace_path: str
    trace_hash: str
    realized_scv: float


def scv_slug(value: float) -> str:
    return format(float(value), "g").replace(".", "p")


def offload_order(block: int) -> tuple[int, ...]:
    shift = block % len(K_BASE_ORDER)
    return K_BASE_ORDER[shift:] + K_BASE_ORDER[:shift]


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[OffloadSpec]:
    root = Path(trace_root)
    manifest = json.loads((root / "manifest.json").read_text())
    by_pair = {
        (int(record["seed"]), float(record["target_scv"])): record
        for record in manifest["records"]
    }
    specs: list[OffloadSpec] = []
    sequence = 1
    block = 0
    for seed, target_order in TRACE_ORDERS.items():
        for target_scv in target_order:
            record = by_pair[(seed, target_scv)]
            for position, npu_tiles in enumerate(offload_order(block)):
                slug = scv_slug(target_scv)
                specs.append(OffloadSpec(
                    sequence=sequence,
                    block=block,
                    position=position,
                    config_id=f"{sequence:03d}-seed-{seed}-scv-{slug}-knpu-{npu_tiles}",
                    seed=seed,
                    target_scv=target_scv,
                    scv_slug=slug,
                    npu_tiles=npu_tiles,
                    offload_fraction=npu_tiles / 5.0,
                    trace_path=str(root / record["trace_path"]),
                    trace_hash=str(record["trace_hash"]),
                    realized_scv=float(record["realized_scv"]),
                ))
                sequence += 1
            block += 1
    return specs


def write_plan(path: str | Path, specs: list[OffloadSpec]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[OffloadSpec]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [OffloadSpec(
        sequence=int(row["sequence"]), block=int(row["block"]),
        position=int(row["position"]), config_id=row["config_id"],
        seed=int(row["seed"]), target_scv=float(row["target_scv"]),
        scv_slug=row["scv_slug"], npu_tiles=int(row["npu_tiles"]),
        offload_fraction=float(row["offload_fraction"]),
        trace_path=row["trace_path"], trace_hash=row["trace_hash"],
        realized_scv=float(row["realized_scv"]),
    ) for row in rows]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _close(actual: float, expected: float, tolerance: float = 1e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=tolerance)


def _stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
    }


def validate_single(
    run_dir: str | Path,
    spec: OffloadSpec,
    *,
    requests_expected: int = 120,
    max_tokens: int = 32,
    target_rate: float = 1.0,
) -> dict[str, Any]:
    path = Path(run_dir)
    errors: list[str] = []
    try:
        if (path / "exit_code.txt").read_text().strip() != "0":
            errors.append("process exit code is not zero")
        config = json.loads((path / "config.json").read_text())
        requests = _read_csv(path / "results.csv")
        tiles = _read_csv(path / "tiles.csv")
        trace = read_trace_csv(path / "trace.csv")
        frozen_trace = read_trace_csv(spec.trace_path)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
        return {"valid": False, "errors": [f"artifact read failure: {error}"], "summary": {}}

    if len(requests) != requests_expected:
        errors.append(f"expected {requests_expected} request rows, found {len(requests)}")
    if len(tiles) != requests_expected * 5:
        errors.append(f"expected {requests_expected * 5} tile rows, found {len(tiles)}")
    expected_config = {
        "completed_requests": requests_expected,
        "tile_records": requests_expected * 5,
        "npu_tiles": spec.npu_tiles,
        "target_scv": spec.target_scv,
        "realized_scv": spec.realized_scv,
        "seed": spec.seed,
        "requests": requests_expected,
        "max_tokens": max_tokens,
        "tiles_total": 5,
        "spatial_tiles": 4,
        "thumbnail": True,
        "frame_count": 40,
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            errors.append(f"config {key}={config.get(key)!r}, expected {expected!r}")
    if config.get("errors"):
        errors.append(f"harness errors: {config['errors']}")
    if config.get("trace_hash") != spec.trace_hash:
        errors.append("config trace hash mismatch")
    if trace.trace_hash != spec.trace_hash or frozen_trace.trace_hash != spec.trace_hash:
        errors.append("saved/frozen trace hash mismatch")
    if trace.gaps_s.tobytes() != frozen_trace.gaps_s.tobytes():
        errors.append("saved trace gaps differ from frozen trace")

    if sorted(int(row["request_id"]) for row in requests) != list(range(requests_expected)):
        errors.append("request IDs are not exactly the expected range")
    expected_tiles = {
        (request_id, tile_index)
        for request_id in range(requests_expected)
        for tile_index in range(5)
    }
    seen_tiles = {(int(row["request_id"]), int(row["tile_index"])) for row in tiles}
    if seen_tiles != expected_tiles or len(tiles) != len(seen_tiles):
        errors.append("tile identities are missing, duplicated, or out of range")

    expected_by_request = {
        request_id: make_tile_plan(
            total_tiles=5, npu_tiles=spec.npu_tiles, request_id=request_id
        )
        for request_id in range(requests_expected)
    }
    for row in tiles:
        request_id = int(row["request_id"])
        tile_index = int(row["tile_index"])
        expected_device = expected_by_request[request_id][tile_index]
        if row["planned_device"] != expected_device or row["actual_device"] != expected_device:
            errors.append(f"tile {request_id}/{tile_index} device assignment mismatch")
            break
        if row["feature_shape"] != "1x256x896":
            errors.append("unexpected tile feature shape")
            break
        enqueue, start, end = map(
            float, (row["enqueue_s"], row["start_s"], row["end_s"])
        )
        if not enqueue <= start <= end:
            errors.append("invalid tile timestamp order")
            break
        if any(float(row[field]) < 0 for field in (
            "queue_wait_ms", "service_ms", "device_idle_before_ms",
            "language_overlap_ms",
        )):
            errors.append("negative tile duration")
            break
        if not 0 <= float(row["language_overlap_fraction"]) <= 1:
            errors.append("invalid tile language-overlap fraction")
            break

    duration_fields = (
        "routing_overhead_ms", "vision_wait_ms", "vision_total_ms",
        "vision_makespan_ms", "join_wait_ms", "decoder_wait_ms", "prep_ms",
        "ttft_internal_ms", "external_ttft_ms", "decode_ms", "e2e_ms",
        "gpu_npu_overlap_ms", "language_gpu_vision_overlap_ms",
    )
    count_fields = (
        "gpu_tiles_outstanding_at_arrival", "npu_tiles_outstanding_at_arrival",
        "decoder_requests_outstanding_at_arrival",
    )
    for row in requests:
        request_id = int(row["request_id"])
        expected_plan = expected_by_request[request_id]
        if row["trace_hash"] != spec.trace_hash:
            errors.append(f"request {request_id} trace hash mismatch")
        if not _close(float(row["target_rate"]), target_rate):
            errors.append(f"request {request_id} target-rate mismatch")
        if not _close(float(row["realized_rate"]), frozen_trace.realized_rate):
            errors.append(f"request {request_id} realized-rate mismatch")
        if not _close(float(row["target_scv"]), spec.target_scv):
            errors.append(f"request {request_id} target-SCV mismatch")
        if not _close(float(row["realized_scv"]), spec.realized_scv):
            errors.append(f"request {request_id} realized-SCV mismatch")
        if int(row["tiles_total"]) != 5:
            errors.append(f"request {request_id} total-tile mismatch")
        if row["tile_assignment"] != plan_signature(expected_plan):
            errors.append(f"request {request_id} assignment mismatch")
        if (
            int(row["tiles_npu"]) != spec.npu_tiles
            or int(row["tiles_gpu"]) != 5 - spec.npu_tiles
        ):
            errors.append(f"request {request_id} tile-count mismatch")
        if not _close(float(row["offload_fraction"]), spec.offload_fraction):
            errors.append(f"request {request_id} offload-fraction mismatch")
        if not _close(
            float(row["planned_arrival_s"]),
            float(frozen_trace.arrivals_s[request_id]),
            1e-12,
        ):
            errors.append(f"request {request_id} planned-arrival mismatch")
        arrival = float(row["actual_arrival_s"])
        vision_start = float(row["vision_start_s"])
        vision_end = float(row["vision_end_s"])
        join_ready = float(row["join_ready_s"])
        decode_start = float(row["decode_start_s"])
        complete = float(row["complete_s"])
        if not arrival <= vision_start <= vision_end <= join_ready <= decode_start <= complete:
            errors.append(f"request {request_id} invalid stage order")
        if not _close(float(row["e2e_ms"]), (complete - arrival) * 1000):
            errors.append(f"request {request_id} E2E arithmetic mismatch")
        if any(float(row[field]) < 0 for field in duration_fields):
            errors.append(f"request {request_id} negative duration")
        if any(int(row[field]) < 0 for field in count_fields):
            errors.append(f"request {request_id} negative outstanding count")
        for field in (
            "gpu_npu_overlap_fraction", "language_gpu_vision_overlap_fraction"
        ):
            if not 0 <= float(row[field]) <= 1:
                errors.append(f"request {request_id} invalid {field}")
        if not 0 <= int(row["output_tokens"]) <= max_tokens:
            errors.append(f"request {request_id} invalid output-token count")
        if row["error"] or row["fallback_reason"]:
            errors.append(f"request {request_id} recorded error/fallback")

    summary: dict[str, Any] = {
        "config_id": spec.config_id,
        "sequence": spec.sequence,
        "block": spec.block,
        "position": spec.position,
        "seed": spec.seed,
        "target_scv": spec.target_scv,
        "realized_scv": spec.realized_scv,
        "npu_tiles": spec.npu_tiles,
        "offload_fraction": spec.offload_fraction,
        "trace_hash": spec.trace_hash,
        "request_count": len(requests),
        "tile_count": len(tiles),
    }
    if requests:
        for metric in PRIMARY_METRICS:
            for statistic, value in _stats(
                [float(row[metric]) for row in requests]
            ).items():
                summary[f"{metric}_{statistic}"] = value
        for metric in ("gpu_npu_overlap_ms", "join_wait_ms"):
            for statistic, value in _stats(
                [float(row[metric]) for row in requests]
            ).items():
                summary[f"{metric}_{statistic}"] = value
        summary["output_tokens_mean"] = float(np.mean([
            int(row["output_tokens"]) for row in requests
        ]))
        summary["arrival_lag_ms_max"] = max(
            float(row["arrival_lag_ms"]) for row in requests
        )
        summary["completion_s_max"] = max(
            float(row["complete_s"]) for row in requests
        )
    for device in ("GPU", "NPU"):
        device_tiles = [row for row in tiles if row["actual_device"] == device]
        if not device_tiles:
            continue
        for metric in (
            "service_ms", "queue_wait_ms", "device_idle_before_ms",
            "language_overlap_ms",
        ):
            for statistic, value in _stats(
                [float(row[metric]) for row in device_tiles]
            ).items():
                summary[f"{device.lower()}_tile_{metric}_{statistic}"] = value
    return {"valid": not errors, "errors": errors, "summary": summary}


def validate_matrix(
    root: str | Path,
    plan_path: str | Path,
    *,
    requests_expected: int = 120,
    max_tokens: int = 32,
    configurations_expected: int = 108,
    blocks_expected: int = 18,
) -> dict[str, Any]:
    run_root = Path(root)
    specs = read_plan(plan_path)
    errors: list[str] = []
    summaries: list[dict[str, Any]] = []
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    for spec in specs:
        valid_attempts: list[tuple[Path, dict[str, Any]]] = []
        for attempt in sorted(
            (run_root / "configs" / spec.config_id).glob("attempt-*")
        ):
            result = validate_single(
                attempt, spec,
                requests_expected=requests_expected,
                max_tokens=max_tokens,
            )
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
    for block in sorted({spec.block for spec in specs}):
        block_specs = [spec for spec in specs if spec.block == block]
        if len(block_specs) != 6 or {spec.npu_tiles for spec in block_specs} != set(range(6)):
            errors.append(f"block {block}: invalid six-level plan")
            continue
        if any(spec.config_id not in selected for spec in block_specs):
            continue
        rows_by_k: dict[int, list[dict[str, str]]] = {}
        summary_by_k: dict[int, dict[str, Any]] = {}
        for spec in block_specs:
            attempt, result = selected[spec.config_id]
            rows_by_k[spec.npu_tiles] = _read_csv(attempt / "results.csv")
            summary_by_k[spec.npu_tiles] = result["summary"]
        reference_frames = [row["frame_id"] for row in rows_by_k[0]]
        reference_arrivals = [row["planned_arrival_s"] for row in rows_by_k[0]]
        for k in range(1, 6):
            if [row["frame_id"] for row in rows_by_k[k]] != reference_frames:
                errors.append(f"block {block}: frame order differs at k={k}")
            if [row["planned_arrival_s"] for row in rows_by_k[k]] != reference_arrivals:
                errors.append(f"block {block}: planned arrivals differ at k={k}")
        complete_blocks += 1
        for k in range(6):
            spec = next(item for item in block_specs if item.npu_tiles == k)
            row: dict[str, Any] = {
                "block": block,
                "seed": spec.seed,
                "target_scv": spec.target_scv,
                "realized_scv": spec.realized_scv,
                "trace_hash": spec.trace_hash,
                "npu_tiles": k,
                "config_id": spec.config_id,
            }
            for metric in (
                "e2e_ms_p50", "e2e_ms_p95",
                "external_ttft_ms_p50", "external_ttft_ms_p95",
            ):
                value = summary_by_k[k][metric]
                row[metric] = value
                row[f"minus_k0_{metric}"] = value - summary_by_k[0][metric]
                row[f"minus_k5_{metric}"] = value - summary_by_k[5][metric]
            comparisons.append(row)

    return {
        "valid": (
            not errors
            and len(summaries) == configurations_expected
            and complete_blocks == blocks_expected
        ),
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
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--trace-root", default=str(TRACE_ROOT))
    plan_parser.add_argument("--out", required=True)
    single = subparsers.add_parser("validate-single")
    single.add_argument("--run-dir", required=True)
    single.add_argument("--plan", required=True)
    single.add_argument("--config-id", required=True)
    single.add_argument("--out", required=True)
    matrix = subparsers.add_parser("validate-matrix")
    matrix.add_argument("--root", required=True)
    matrix.add_argument("--plan", required=True)
    matrix.add_argument("--validation-out", required=True)
    matrix.add_argument("--summary-out", required=True)
    matrix.add_argument("--comparisons-out", required=True)
    args = parser.parse_args()

    if args.command == "plan":
        specs = matrix_specs(args.trace_root)
        write_plan(args.out, specs)
        print(f"wrote {len(specs)} configurations to {args.out}")
        return
    if args.command == "validate-single":
        matches = [
            spec for spec in read_plan(args.plan)
            if spec.config_id == args.config_id
        ]
        if len(matches) != 1:
            raise SystemExit(
                f"expected one plan row for {args.config_id}, found {len(matches)}"
            )
        result = validate_single(args.run_dir, matches[0])
        _write_json(Path(args.out), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan)
    public = {
        key: value for key, value in result.items()
        if key not in ("summaries", "comparisons")
    }
    _write_json(Path(args.validation_out), public)
    _write_rows(Path(args.summary_out), result["summaries"])
    _write_rows(Path(args.comparisons_out), result["comparisons"])
    print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
