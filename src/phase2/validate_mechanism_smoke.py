"""Independent reconstruction checks for P0-C mechanism fields."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

from phase2.interval_metrics import intersection_duration, point_in_intervals
from phase2.validate_smoke import validate_config


EXPECTED = {
    "periodic-partial": (
        0.0,
        "1b79fe801ff27d98a8c53ad57f75d8fbc8ae2b872a759a1dd3feded5d8e1721a",
    ),
    "bursty-partial": (
        4.0,
        "3f8f6a6142616b85ef908418a12f1a9e34eef837a93573d04260313eaea095e0",
    ),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-6)


def validate_mechanism_config(
    path: Path, *, target_scv: float, expected_hash: str
) -> list[str]:
    errors, trace_hash = validate_config(path, target_scv=target_scv, npu_tiles=2)
    if trace_hash != expected_hash:
        errors.append(f"{path.name}: did not reuse the pre-registered P0-B trace")
    requests = read_csv(path / "results.csv")
    tiles = read_csv(path / "tiles.csv")
    language_intervals = [
        (float(row["decode_start_s"]), float(row["complete_s"]))
        for row in requests
    ]
    gpu_intervals = [
        (float(row["start_s"]), float(row["end_s"]))
        for row in tiles
        if row["actual_device"] == "GPU"
    ]

    for tile in tiles:
        start = float(tile["start_s"])
        end = float(tile["end_s"])
        previous = float(tile["previous_device_end_s"])
        overlap_ms = 1000 * intersection_duration([(start, end)], language_intervals)
        duration = end - start
        expected_fraction = overlap_ms / (1000 * duration)
        if not close(float(tile["device_idle_before_ms"]), 1000 * (start - previous)):
            errors.append(f"{path.name}: tile idle reconstruction mismatch")
        if not close(float(tile["language_overlap_ms"]), overlap_ms):
            errors.append(f"{path.name}: tile language-overlap mismatch")
        if not close(float(tile["language_overlap_fraction"]), expected_fraction):
            errors.append(f"{path.name}: tile overlap-fraction mismatch")
        if int(tile["language_busy_at_start"]) != int(
            point_in_intervals(start, language_intervals)
        ):
            errors.append(f"{path.name}: tile language-busy mismatch")

    for request in requests:
        request_id = int(request["request_id"])
        request_tiles = [row for row in tiles if int(row["request_id"]) == request_id]
        by_device = {
            device: [
                (float(row["start_s"]), float(row["end_s"]))
                for row in request_tiles
                if row["actual_device"] == device
            ]
            for device in ("GPU", "NPU")
        }
        device_overlap_ms = 1000 * intersection_duration(
            by_device["GPU"], by_device["NPU"]
        )
        language_interval = [
            (float(request["decode_start_s"]), float(request["complete_s"]))
        ]
        language_gpu_ms = 1000 * intersection_duration(
            language_interval, gpu_intervals
        )
        language_duration_ms = (
            float(request["complete_s"]) - float(request["decode_start_s"])
        ) * 1000
        if not close(float(request["gpu_npu_overlap_ms"]), device_overlap_ms):
            errors.append(f"{path.name}: request {request_id} device-overlap mismatch")
        if not close(
            float(request["gpu_npu_overlap_fraction"]),
            device_overlap_ms / float(request["vision_makespan_ms"]),
        ):
            errors.append(f"{path.name}: request {request_id} device-overlap fraction mismatch")
        if not close(
            float(request["language_gpu_vision_overlap_ms"]), language_gpu_ms
        ):
            errors.append(f"{path.name}: request {request_id} language/GPU mismatch")
        if not close(
            float(request["language_gpu_vision_overlap_fraction"]),
            language_gpu_ms / language_duration_ms,
        ):
            errors.append(f"{path.name}: request {request_id} language/GPU fraction mismatch")

        arrival = float(request["actual_arrival_s"])
        expected_gpu = sum(
            tile["actual_device"] == "GPU"
            and float(tile["enqueue_s"]) < arrival < float(tile["end_s"])
            for tile in tiles
        )
        expected_npu = sum(
            tile["actual_device"] == "NPU"
            and float(tile["enqueue_s"]) < arrival < float(tile["end_s"])
            for tile in tiles
        )
        expected_decoder = sum(
            float(other["join_ready_s"]) < arrival < float(other["complete_s"])
            for other in requests
        )
        observed = (
            int(request["gpu_tiles_outstanding_at_arrival"]),
            int(request["npu_tiles_outstanding_at_arrival"]),
            int(request["decoder_requests_outstanding_at_arrival"]),
        )
        if observed != (expected_gpu, expected_npu, expected_decoder):
            errors.append(f"{path.name}: request {request_id} outstanding-work mismatch")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    errors: list[str] = []
    for name, (target_scv, trace_hash) in EXPECTED.items():
        errors.extend(
            validate_mechanism_config(
                root / name, target_scv=target_scv, expected_hash=trace_hash
            )
        )
    if errors:
        print("P0-C VALIDATION FAILED")
        for error in errors:
            print("ERROR", error)
        raise SystemExit(1)
    print("P0-C VALIDATION PASSED")
    for name, (_, trace_hash) in EXPECTED.items():
        print(name, trace_hash)


if __name__ == "__main__":
    main()
