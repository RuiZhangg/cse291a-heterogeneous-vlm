import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from phase2.arrival_traces import generate_arrival_trace, trace_diagnostics, write_trace_csv
from phase2.p1_endpoint_matrix import (
    MatrixSpec,
    matrix_specs,
    validate_matrix,
    validate_single,
    write_plan,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class P1EndpointMatrixTests(unittest.TestCase):
    def test_plan_has_adjacent_balanced_pairs(self) -> None:
        specs = matrix_specs()
        self.assertEqual(len(specs), 36)
        self.assertEqual([spec.sequence for spec in specs], list(range(1, 37)))
        first_devices = []
        for block in range(18):
            pair = [spec for spec in specs if spec.block == block]
            self.assertEqual(len(pair), 2)
            self.assertEqual({spec.device for spec in pair}, {"GPU", "NPU"})
            self.assertEqual(pair[0].seed, pair[1].seed)
            self.assertEqual(pair[0].target_scv, pair[1].target_scv)
            self.assertEqual(pair[0].trace_hash, pair[1].trace_hash)
            first_devices.append(pair[0].device)
        self.assertEqual(Counter(first_devices), Counter({"GPU": 9, "NPU": 9}))

    def make_fixture(
        self,
        root: Path,
        *,
        device: str = "GPU",
        config_id: str = "test-gpu",
        sequence: int = 1,
    ) -> tuple[Path, MatrixSpec]:
        run = root / "configs" / config_id / "attempt-001"
        run.mkdir(parents=True)
        frozen = root / f"frozen-{device.lower()}.csv"
        trace = generate_arrival_trace(requests=3, rate=1.0, target_scv=0.0, seed=101)
        write_trace_csv(trace, frozen)
        write_trace_csv(trace, run / "trace.csv")
        npu_tiles = 0 if device == "GPU" else 5
        spec = MatrixSpec(
            sequence, 0, config_id, 101, 0.0, "0", device, npu_tiles,
            str(frozen), trace.trace_hash, 0.0,
        )
        (run / "exit_code.txt").write_text("0\n")
        (run / "config.json").write_text(json.dumps({
            "completed_requests": 3, "tile_records": 15, "errors": [],
            "npu_tiles": npu_tiles, "target_scv": 0.0, "seed": 101, "requests": 3,
            "max_tokens": 2, "tiles_total": 5, "spatial_tiles": 4,
            "thumbnail": True, "frame_count": 40, "trace_hash": trace.trace_hash,
        }))
        requests = []
        tiles = []
        diagnostics = trace_diagnostics(trace)
        for request_id, planned in enumerate(trace.arrivals_s):
            arrival = float(planned) + 0.001
            requests.append({
                "request_id": request_id, "frame_id": f"frame-{request_id}.jpg",
                "trace_hash": trace.trace_hash, "planned_arrival_s": planned,
                "actual_arrival_s": arrival, "arrival_lag_ms": 1.0,
                "tile_assignment": ",".join([device] * 5), "tiles_npu": npu_tiles,
                "vision_start_s": arrival + 0.001, "vision_end_s": arrival + 0.020,
                "join_ready_s": arrival + 0.0205, "decode_start_s": arrival + 0.021,
                "complete_s": arrival + 0.030, "e2e_ms": 30.0,
                "routing_overhead_ms": 0.1, "vision_wait_ms": 1.0,
                "vision_total_ms": 20.0, "vision_makespan_ms": 19.0,
                "join_wait_ms": 0.5, "decoder_wait_ms": 1.0, "prep_ms": 1.0,
                "ttft_internal_ms": 4.0, "external_ttft_ms": 25.0,
                "decode_ms": 8.0, "gpu_npu_overlap_ms": 0.0,
                "language_gpu_vision_overlap_ms": 0.0,
                "gpu_npu_overlap_fraction": 0.0,
                "language_gpu_vision_overlap_fraction": 0.0,
                "gpu_tiles_outstanding_at_arrival": 0,
                "npu_tiles_outstanding_at_arrival": 0,
                "decoder_requests_outstanding_at_arrival": 0,
                "output_tokens": 2, "error": "", "fallback_reason": "",
                "target_scv": 0.0, "realized_scv": diagnostics["realized_scv"],
            })
            for tile_index in range(5):
                tiles.append({
                    "request_id": request_id, "tile_index": tile_index,
                    "planned_device": device, "actual_device": device,
                    "enqueue_s": arrival, "start_s": arrival + 0.001,
                    "end_s": arrival + 0.010, "queue_wait_ms": 1.0,
                    "service_ms": 9.0, "device_idle_before_ms": 1.0,
                    "language_overlap_ms": 0.0, "language_overlap_fraction": 0.0,
                    "feature_shape": "1x256x896",
                })
        write_csv(run / "results.csv", requests)
        write_csv(run / "tiles.csv", tiles)
        return run, spec

    def test_single_validator_accepts_valid_endpoint_and_rejects_device_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run, spec = self.make_fixture(Path(temporary))
            result = validate_single(run, spec, requests_expected=3, max_tokens=2)
            self.assertTrue(result["valid"], result["errors"])
            with (run / "tiles.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["actual_device"] = "NPU"
            write_csv(run / "tiles.csv", rows)
            result = validate_single(run, spec, requests_expected=3, max_tokens=2)
            self.assertFalse(result["valid"])
            self.assertTrue(any("device assignment" in error for error in result["errors"]))

    def test_matrix_validator_builds_paired_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, gpu = self.make_fixture(
                root, device="GPU", config_id="test-gpu", sequence=1
            )
            _, npu = self.make_fixture(
                root, device="NPU", config_id="test-npu", sequence=2
            )
            plan = root / "plan.tsv"
            write_plan(plan, [gpu, npu])
            result = validate_matrix(
                root,
                plan,
                requests_expected=3,
                max_tokens=2,
                configurations_expected=2,
                pairs_expected=1,
            )
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(result["valid_configurations"], 2)
            self.assertEqual(result["valid_pairs"], 1)
            self.assertEqual(result["pairs"][0]["npu_minus_gpu_e2e_ms_p50"], 0.0)


if __name__ == "__main__":
    unittest.main()
