import csv
import json
import tempfile
import unittest
from pathlib import Path

from phase2.arrival_traces import generate_arrival_trace, write_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature
from phase2.validate_smoke import validate_config
from phase2.validate_mechanism_smoke import validate_mechanism_config


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class SmokeValidationTests(unittest.TestCase):
    def make_fixture(self, root: Path, *, target_scv: float = 0.0, npu_tiles: int = 2) -> Path:
        path = root / "periodic-partial"
        path.mkdir()
        trace = generate_arrival_trace(
            requests=6, rate=1.0, target_scv=target_scv, seed=101
        )
        write_trace_csv(trace, path / "trace.csv")
        (path / "exit_code.txt").write_text("0\n")
        (path / "config.json").write_text(
            json.dumps(
                {
                    "target_scv": target_scv,
                    "npu_tiles": npu_tiles,
                    "trace_hash": trace.trace_hash,
                    "completed_requests": 6,
                    "tile_records": 30,
                    "errors": [],
                }
            )
        )

        requests = []
        tiles = []
        for request_id, planned_arrival in enumerate(trace.arrivals_s):
            plan = make_tile_plan(
                total_tiles=5, npu_tiles=npu_tiles, request_id=request_id
            )
            actual_arrival = float(planned_arrival) + 0.001
            requests.append(
                {
                    "request_id": request_id,
                    "trace_hash": trace.trace_hash,
                    "tiles_npu": npu_tiles,
                    "tile_assignment": plan_signature(plan),
                    "planned_arrival_s": planned_arrival,
                    "actual_arrival_s": actual_arrival,
                    "arrival_lag_ms": 1.0,
                    "vision_start_s": actual_arrival + 0.001,
                    "vision_end_s": actual_arrival + 0.020,
                    "join_ready_s": actual_arrival + 0.0205,
                    "decode_start_s": actual_arrival + 0.021,
                    "complete_s": actual_arrival + 0.030,
                    "external_ttft_ms": 25.0,
                    "e2e_ms": 29.0,
                    "output_tokens": 2,
                    "routing_overhead_ms": 0.1,
                    "vision_wait_ms": 1.0,
                    "vision_total_ms": 20.0,
                    "vision_makespan_ms": 19.0,
                    "join_wait_ms": 0.5,
                    "decoder_wait_ms": 1.0,
                    "prep_ms": 1.0,
                    "ttft_internal_ms": 4.0,
                    "decode_ms": 8.0,
                    "gpu_npu_overlap_ms": 9.0 if 0 < npu_tiles < 5 else 0.0,
                    "gpu_npu_overlap_fraction": 9.0 / 19.0 if 0 < npu_tiles < 5 else 0.0,
                    "language_gpu_vision_overlap_ms": 0.0,
                    "language_gpu_vision_overlap_fraction": 0.0,
                    "gpu_tiles_outstanding_at_arrival": 0,
                    "npu_tiles_outstanding_at_arrival": 0,
                    "decoder_requests_outstanding_at_arrival": 0,
                }
            )
            for tile_index, device in enumerate(plan):
                tiles.append(
                    {
                        "request_id": request_id,
                        "tile_index": tile_index,
                        "planned_device": device,
                        "actual_device": device,
                        "enqueue_s": actual_arrival,
                        "start_s": actual_arrival + 0.001,
                        "end_s": actual_arrival + 0.010,
                        "previous_device_end_s": actual_arrival,
                        "device_idle_before_ms": 1.0,
                        "language_overlap_ms": 0.0,
                        "language_overlap_fraction": 0.0,
                        "language_busy_at_start": 0,
                        "feature_shape": "1x256x896",
                    }
                )
        write_csv(path / "results.csv", requests)
        write_csv(path / "tiles.csv", tiles)
        return path

    def test_valid_fixture_passes(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.make_fixture(Path(temp))
            errors, _ = validate_config(path, target_scv=0.0, npu_tiles=2)
            self.assertEqual(errors, [])

    def test_nonzero_exit_and_trace_drift_fail(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.make_fixture(Path(temp))
            (path / "exit_code.txt").write_text("124\n")
            with (path / "results.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[3]["planned_arrival_s"] = "9.0"
            write_csv(path / "results.csv", rows)
            errors, _ = validate_config(path, target_scv=0.0, npu_tiles=2)
            self.assertTrue(any("exit code" in error for error in errors))
            self.assertTrue(any("planned arrival mismatch" in error for error in errors))

    def test_mechanism_reconstruction_detects_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = self.make_fixture(Path(temp))
            trace_hash = json.loads((path / "config.json").read_text())["trace_hash"]
            errors = validate_mechanism_config(
                path, target_scv=0.0, expected_hash=trace_hash
            )
            self.assertEqual(errors, [])
            with (path / "tiles.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["device_idle_before_ms"] = "99"
            write_csv(path / "tiles.csv", rows)
            errors = validate_mechanism_config(
                path, target_scv=0.0, expected_hash=trace_hash
            )
            self.assertTrue(any("idle reconstruction mismatch" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
