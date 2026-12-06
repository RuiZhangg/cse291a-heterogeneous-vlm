import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from phase2.arrival_traces import generate_arrival_trace, trace_diagnostics, write_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature
from phase2.p4_serial_matrix import (
    ORDERS,
    SerialSpec,
    matrix_specs,
    validate_matrix,
    validate_smoke_pair,
    validate_single,
    write_plan,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class P4SerialMatrixTests(unittest.TestCase):
    def test_plan_has_exact_preregistered_membership(self) -> None:
        specs = matrix_specs()
        self.assertEqual(len(specs), 42)
        self.assertEqual([spec.sequence for spec in specs], list(range(1, 43)))
        self.assertEqual({spec.block for spec in specs}, set(range(9)))
        pair_counts = Counter()
        for block in range(9):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
            target = group[0].target_scv
            expected_k = {2, 3, 4} if target == 1.0 else {2, 4}
            self.assertEqual(
                {(spec.npu_tiles, spec.serial_order) for spec in group},
                {(k, order) for k in expected_k for order in ORDERS},
            )
            self.assertEqual({spec.position for spec in group}, set(range(len(group))))
            for spec in group:
                pair_counts[(spec.target_scv, spec.npu_tiles, spec.serial_order)] += 1
        self.assertEqual(set(pair_counts.values()), {3})
        self.assertEqual(matrix_specs(), specs)

    def make_fixture(
        self,
        root: Path,
        *,
        npu_tiles: int,
        serial_order: str,
        config_id: str,
        sequence: int,
        frozen: Path,
    ) -> tuple[Path, SerialSpec]:
        run = root / "configs" / config_id / "attempt-001"
        run.mkdir(parents=True)
        trace = generate_arrival_trace(
            requests=3, rate=1.0, target_scv=0.0, seed=101
        )
        if not frozen.exists():
            write_trace_csv(trace, frozen)
        write_trace_csv(trace, run / "trace.csv")
        spec = SerialSpec(
            sequence=sequence, block=0, position=sequence - 1,
            config_id=config_id, seed=101, target_scv=0.0, scv_slug="0",
            npu_tiles=npu_tiles, offload_fraction=npu_tiles / 5,
            execution_mode="serial", serial_order=serial_order,
            trace_path=str(frozen), trace_hash=trace.trace_hash, realized_scv=0.0,
        )
        (run / "exit_code.txt").write_text("0\n")
        (run / "config.json").write_text(json.dumps({
            "completed_requests": 3, "tile_records": 15, "errors": [],
            "npu_tiles": npu_tiles, "target_scv": 0.0, "realized_scv": 0.0,
            "seed": 101, "requests": 3, "max_tokens": 2,
            "tiles_total": 5, "spatial_tiles": 4, "thumbnail": True,
            "frame_count": 40, "trace_hash": trace.trace_hash,
            "execution_mode": "serial", "serial_order": serial_order,
        }))
        diagnostics = trace_diagnostics(trace)
        requests = []
        tiles = []
        first_device = serial_order.split("_", 1)[0]
        second_device = "NPU" if first_device == "GPU" else "GPU"
        for request_id, planned in enumerate(trace.arrivals_s):
            arrival = float(planned) + 0.001
            plan = make_tile_plan(
                total_tiles=5, npu_tiles=npu_tiles, request_id=request_id
            )
            requests.append({
                "request_id": request_id, "frame_id": f"frame-{request_id}.jpg",
                "trace_hash": trace.trace_hash, "target_rate": 1.0,
                "realized_rate": trace.realized_rate, "tiles_total": 5,
                "planned_arrival_s": planned, "actual_arrival_s": arrival,
                "arrival_lag_ms": 1.0, "tile_assignment": plan_signature(plan),
                "tiles_npu": npu_tiles, "tiles_gpu": 5 - npu_tiles,
                "offload_fraction": npu_tiles / 5, "execution_mode": "serial",
                "serial_order": serial_order, "vision_start_s": arrival + 0.001,
                "vision_end_s": arrival + 0.020, "join_ready_s": arrival + 0.0205,
                "decode_start_s": arrival + 0.021, "complete_s": arrival + 0.030,
                "e2e_ms": 30.0, "routing_overhead_ms": 0.1,
                "vision_wait_ms": 1.0, "vision_total_ms": 20.0,
                "vision_makespan_ms": 19.0, "join_wait_ms": 0.5,
                "decoder_wait_ms": 1.0, "prep_ms": 1.0,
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
            for tile_index, device in enumerate(plan):
                if device == first_device:
                    enqueue, start, end = arrival, arrival + 0.001, arrival + 0.009
                elif device == second_device:
                    enqueue, start, end = arrival + 0.009, arrival + 0.010, arrival + 0.020
                else:
                    raise AssertionError(device)
                tiles.append({
                    "request_id": request_id, "tile_index": tile_index,
                    "planned_device": device, "actual_device": device,
                    "enqueue_s": enqueue, "start_s": start, "end_s": end,
                    "queue_wait_ms": (start - enqueue) * 1000,
                    "service_ms": (end - start) * 1000,
                    "device_idle_before_ms": 1.0, "language_overlap_ms": 0.0,
                    "language_overlap_fraction": 0.0, "feature_shape": "1x256x896",
                })
        write_csv(run / "results.csv", requests)
        write_csv(run / "tiles.csv", tiles)
        return run, spec

    def test_validator_accepts_serial_and_rejects_overlap_and_early_enqueue(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, spec = self.make_fixture(
                root, npu_tiles=2, serial_order="GPU_FIRST",
                config_id="serial", sequence=1, frozen=root / "frozen.csv",
            )
            result = validate_single(run, spec, requests_expected=3, max_tokens=2)
            self.assertTrue(result["valid"], result["errors"])

            with (run / "results.csv").open(newline="") as handle:
                request_rows = list(csv.DictReader(handle))
            request_rows[0]["gpu_npu_overlap_ms"] = "1.0"
            write_csv(run / "results.csv", request_rows)
            result = validate_single(run, spec, requests_expected=3, max_tokens=2)
            self.assertFalse(result["valid"])
            self.assertTrue(any("device overlap" in error for error in result["errors"]))

            request_rows[0]["gpu_npu_overlap_ms"] = "0.0"
            write_csv(run / "results.csv", request_rows)
            with (run / "tiles.csv").open(newline="") as handle:
                tile_rows = list(csv.DictReader(handle))
            npu_row = next(row for row in tile_rows if row["request_id"] == "0" and row["actual_device"] == "NPU")
            npu_row["enqueue_s"] = "0.0"
            write_csv(run / "tiles.csv", tile_rows)
            result = validate_single(run, spec, requests_expected=3, max_tokens=2)
            self.assertFalse(result["valid"])
            self.assertTrue(any("enqueued too early" in error for error in result["errors"]))

    def test_order_pair_matrix_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / "frozen.csv"
            specs = []
            sequence = 1
            for npu_tiles in (2, 4):
                for serial_order in ORDERS:
                    _, spec = self.make_fixture(
                        root, npu_tiles=npu_tiles, serial_order=serial_order,
                        config_id=f"k-{npu_tiles}-{serial_order}",
                        sequence=sequence, frozen=frozen,
                    )
                    specs.append(spec)
                    sequence += 1
            plan = root / "plan.tsv"
            write_plan(plan, specs)
            result = validate_matrix(
                root, plan, requests_expected=3, max_tokens=2,
                configurations_expected=4, blocks_expected=1,
            )
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(len(result["comparisons"]), 2)

    def test_smoke_pair_requires_exact_paired_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / "frozen.csv"
            gpu_run, _ = self.make_fixture(
                root, npu_tiles=2, serial_order="GPU_FIRST",
                config_id="gpu-first", sequence=1, frozen=frozen,
            )
            npu_run, _ = self.make_fixture(
                root, npu_tiles=2, serial_order="NPU_FIRST",
                config_id="npu-first", sequence=2, frozen=frozen,
            )
            result = validate_smoke_pair(
                gpu_run, npu_run, requests_expected=3, max_tokens=2
            )
            self.assertTrue(result["valid"], result["errors"])
            with (npu_run / "results.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["frame_id"] = "different.jpg"
            write_csv(npu_run / "results.csv", rows)
            result = validate_smoke_pair(
                gpu_run, npu_run, requests_expected=3, max_tokens=2
            )
            self.assertFalse(result["valid"])
            self.assertTrue(any("frame_id" in error for error in result["errors"]))


if __name__ == "__main__":
    unittest.main()
