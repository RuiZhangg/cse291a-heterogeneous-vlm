"""Integrity validator for the pre-registered P0-B smoke matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from phase2.arrival_traces import read_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature


EXPECTED = {
    "periodic-gpu": (0.0, 0),
    "periodic-partial": (0.0, 2),
    "periodic-npu": (0.0, 5),
    "bursty-partial": (4.0, 2),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate_config(path: Path, *, target_scv: float, npu_tiles: int) -> tuple[list[str], str]:
    errors: list[str] = []
    config = json.loads((path / "config.json").read_text())
    requests = read_csv(path / "results.csv")
    tiles = read_csv(path / "tiles.csv")
    trace = read_trace_csv(path / "trace.csv")
    exit_code = (path / "exit_code.txt").read_text().strip()
    if exit_code != "0":
        errors.append(f"{path.name}: process exit code is {exit_code!r}, not zero")
    if config["target_scv"] != target_scv or config["npu_tiles"] != npu_tiles:
        errors.append(f"{path.name}: config metadata does not match pre-registration")
    if len(requests) != 6:
        errors.append(f"{path.name}: expected 6 requests, found {len(requests)}")
    if len(tiles) != 30:
        errors.append(f"{path.name}: expected 30 tile rows, found {len(tiles)}")
    if config.get("errors"):
        errors.append(f"{path.name}: harness recorded errors {config['errors']}")
    if config.get("completed_requests") != 6 or config.get("tile_records") != 30:
        errors.append(f"{path.name}: config completion counts are invalid")
    if config.get("trace_hash") != trace.trace_hash:
        errors.append(f"{path.name}: config/trace hash mismatch")

    seen = Counter((row["request_id"], row["tile_index"]) for row in tiles)
    expected_tile_ids = {(str(request_id), str(tile_index)) for request_id in range(6) for tile_index in range(5)}
    if set(seen) != expected_tile_ids:
        errors.append(f"{path.name}: tile identity set is incomplete or out of range")
    duplicates = [key for key, count in seen.items() if count != 1]
    if duplicates:
        errors.append(f"{path.name}: duplicate tile identities {duplicates}")
    by_request: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in tiles:
        by_request[int(row["request_id"])].append(row)
        if row["planned_device"] != row["actual_device"]:
            errors.append(
                f"{path.name}: device mismatch request {row['request_id']} "
                f"tile {row['tile_index']}"
            )
        if row["feature_shape"] != "1x256x896":
            errors.append(f"{path.name}: unexpected feature shape {row['feature_shape']}")
        enqueue, start, end = map(float, (row["enqueue_s"], row["start_s"], row["end_s"]))
        if not enqueue <= start <= end:
            errors.append(f"{path.name}: invalid tile timestamp order")
        for field in ("device_idle_before_ms", "language_overlap_ms"):
            if float(row[field]) < 0:
                errors.append(f"{path.name}: tile has negative {field}")
        if not 0 <= float(row["language_overlap_fraction"]) <= 1:
            errors.append(f"{path.name}: invalid tile language-overlap fraction")
        if int(row["language_busy_at_start"]) not in (0, 1):
            errors.append(f"{path.name}: invalid language-busy indicator")

    request_ids = [int(row["request_id"]) for row in requests]
    if sorted(request_ids) != list(range(6)):
        errors.append(f"{path.name}: request IDs are not exactly 0..5")
    for row in requests:
        request_id = int(row["request_id"])
        request_tiles = by_request.get(request_id, [])
        if len(request_tiles) != 5:
            errors.append(
                f"{path.name}: request {request_id} has {len(request_tiles)} tile rows"
            )
        actual_npu = sum(tile["actual_device"] == "NPU" for tile in request_tiles)
        if actual_npu != npu_tiles or int(row["tiles_npu"]) != npu_tiles:
            errors.append(
                f"{path.name}: request {request_id} NPU count {actual_npu}"
            )
        if row["trace_hash"] != trace.trace_hash:
            errors.append(f"{path.name}: request trace hash mismatch")
        expected_plan = make_tile_plan(
            total_tiles=5, npu_tiles=npu_tiles, request_id=request_id
        )
        planned_by_index = tuple(
            tile["planned_device"]
            for tile in sorted(request_tiles, key=lambda tile: int(tile["tile_index"]))
        )
        if planned_by_index != expected_plan or row["tile_assignment"] != plan_signature(expected_plan):
            errors.append(f"{path.name}: request {request_id} tile plan mismatch")
        planned_arrival = float(row["planned_arrival_s"])
        expected_arrival = float(trace.arrivals_s[request_id])
        if not math.isclose(planned_arrival, expected_arrival, rel_tol=0.0, abs_tol=1e-12):
            errors.append(f"{path.name}: request {request_id} planned arrival mismatch")
        arrival = float(row["actual_arrival_s"])
        recorded_lag = float(row["arrival_lag_ms"])
        expected_lag = (arrival - planned_arrival) * 1000
        if not math.isclose(recorded_lag, expected_lag, rel_tol=1e-9, abs_tol=1e-6):
            errors.append(f"{path.name}: request {request_id} arrival lag mismatch")
        vision_start = float(row["vision_start_s"])
        vision_end = float(row["vision_end_s"])
        decode_start = float(row["decode_start_s"])
        complete = float(row["complete_s"])
        if not arrival <= vision_start <= vision_end <= decode_start <= complete:
            errors.append(
                f"{path.name}: request {request_id} invalid stage timestamp order"
            )
        if float(row["external_ttft_ms"]) > float(row["e2e_ms"]):
            errors.append(f"{path.name}: request {request_id} TTFT exceeds E2E")
        if not 0 <= int(row["output_tokens"]) <= 2:
            errors.append(f"{path.name}: request {request_id} token count out of range")
        duration_fields = (
            "routing_overhead_ms", "vision_wait_ms", "vision_total_ms",
            "vision_makespan_ms", "join_wait_ms", "decoder_wait_ms", "prep_ms",
            "ttft_internal_ms", "external_ttft_ms", "decode_ms", "e2e_ms",
            "gpu_npu_overlap_ms", "language_gpu_vision_overlap_ms",
        )
        if any(float(row[field]) < 0 for field in duration_fields):
            errors.append(f"{path.name}: request {request_id} has negative duration")
        for field in (
            "gpu_npu_overlap_fraction",
            "language_gpu_vision_overlap_fraction",
        ):
            if not 0 <= float(row[field]) <= 1:
                errors.append(f"{path.name}: request {request_id} invalid {field}")
        for field in (
            "gpu_tiles_outstanding_at_arrival",
            "npu_tiles_outstanding_at_arrival",
            "decoder_requests_outstanding_at_arrival",
        ):
            if int(row[field]) < 0:
                errors.append(f"{path.name}: request {request_id} negative {field}")

    if path.name == "periodic-partial":
        counts = Counter()
        for request_id in range(5):
            for row in by_request[request_id]:
                if row["actual_device"] == "NPU":
                    counts[int(row["tile_index"])] += 1
        if counts != Counter({index: 2 for index in range(5)}):
            errors.append(f"{path.name}: first rotation is unbalanced: {counts}")
    return errors, trace.trace_hash


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    all_errors: list[str] = []
    hashes: dict[str, str] = {}
    for name, (scv, npu_tiles) in EXPECTED.items():
        errors, trace_hash = validate_config(
            root / name, target_scv=scv, npu_tiles=npu_tiles
        )
        all_errors.extend(errors)
        hashes[name] = trace_hash
    periodic_hashes = {hashes[name] for name in EXPECTED if name.startswith("periodic-")}
    if len(periodic_hashes) != 1:
        all_errors.append(f"periodic trace hashes differ: {periodic_hashes}")
    if hashes["bursty-partial"] in periodic_hashes:
        all_errors.append("bursty trace hash matches periodic trace")
    if all_errors:
        print("P0-B VALIDATION FAILED")
        for error in all_errors:
            print("ERROR", error)
        raise SystemExit(1)
    print("P0-B VALIDATION PASSED")
    for name in EXPECTED:
        print(name, hashes[name])


if __name__ == "__main__":
    main()

