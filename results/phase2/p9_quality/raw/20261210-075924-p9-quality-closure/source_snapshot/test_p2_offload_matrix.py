import csv
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from phase2.arrival_traces import generate_arrival_trace, trace_diagnostics, write_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature
from phase2.p2_offload_matrix import (
    OffloadSpec,
    matrix_specs,
    validate_matrix,
    validate_single,
    write_plan,
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=tuple(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


class P2OffloadMatrixTests(unittest.TestCase):
    def test_plan_is_complete_and_position_balanced(self) -> None:
        specs = matrix_specs()
        self.assertEqual(len(specs), 108)
        self.assertEqual([spec.sequence for spec in specs], list(range(1, 109)))
        positions = Counter()
        for block in range(18):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual(len(group), 6)
            self.assertEqual({spec.npu_tiles for spec in group}, set(range(6)))
            self.assertEqual({spec.position for spec in group}, set(range(6)))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
            for spec in group:
                positions[(spec.npu_tiles, spec.position)] += 1
        self.assertEqual(set(positions.values()), {3})

    def make_fixture(
        self,
        root: Path,
        *,
        npu_tiles: int,
        config_id: str,
        sequence: int,
        frozen: Path,
    ) -> tuple[Path, OffloadSpec]:
        run = root / "configs" / config_id / "attempt-001"
        run.mkdir(parents=True)
        trace = generate_arrival_trace(
            requests=3, rate=1.0, target_scv=0.0, seed=101
        )
        if not frozen.exists():
            write_trace_csv(trace, frozen)
        write_trace_csv(trace, run / "trace.csv")
        spec = OffloadSpec(
            sequence=sequence,
            block=0,
            position=sequence - 1,
            config_id=config_id,
            seed=101,
            target_scv=0.0,
            scv_slug="0",
            npu_tiles=npu_tiles,
            offload_fraction=npu_tiles / 5,
            trace_path=str(frozen),
            trace_hash=trace.trace_hash,
            realized_scv=0.0,
        )
        (run / "exit_code.txt").write_text("0\n")
        (run / "config.json").write_text(json.dumps({
            "completed_requests": 3,
            "tile_records": 15,
            "errors": [],
            "npu_tiles": npu_tiles,
            "target_scv": 0.0,
            "realized_scv": 0.0,
            "seed": 101,
            "requests": 3,
            "max_tokens": 2,
            "tiles_total": 5,
            "spatial_tiles": 4,
            "thumbnail": True,
            "frame_count": 40,
            "trace_hash": trace.trace_hash,
        }))
        diagnostics = trace_diagnostics(trace)
        requests = []
        tiles = []
        for request_id, planned in enumerate(trace.arrivals_s):
            arrival = float(planned) + 0.001
            plan = make_tile_plan(
                total_tiles=5, npu_tiles=npu_tiles, request_id=request_id
            )
            requests.append({
                "request_id": request_id,
                "frame_id": f"frame-{request_id}.jpg",
                "trace_hash": trace.trace_hash,
                "target_rate": 1.0,
                "realized_rate": trace.realized_rate,
                "tiles_total": 5,
                "planned_arrival_s": planned,
                "actual_arrival_s": arrival,
                "arrival_lag_ms": 1.0,
                "tile_assignment": plan_signature(plan),
                "tiles_npu": npu_tiles,
                "tiles_gpu": 5 - npu_tiles,
                "offload_fraction": npu_tiles / 5,
                "vision_start_s": arrival + 0.001,
                "vision_end_s": arrival + 0.020,
                "join_ready_s": arrival + 0.0205,
                "decode_start_s": arrival + 0.021,
                "complete_s": arrival + 0.030,
                "e2e_ms": 30.0,
                "routing_overhead_ms": 0.1,
                "vision_wait_ms": 1.0,
                "vision_total_ms": 20.0,
                "vision_makespan_ms": 19.0,
                "join_wait_ms": 0.5,
                "decoder_wait_ms": 1.0,
                "prep_ms": 1.0,
                "ttft_internal_ms": 4.0,
                "external_ttft_ms": 25.0,
                "decode_ms": 8.0,
                "gpu_npu_overlap_ms": 5.0 if 0 < npu_tiles < 5 else 0.0,
                "language_gpu_vision_overlap_ms": 0.0,
                "gpu_npu_overlap_fraction": 0.25 if 0 < npu_tiles < 5 else 0.0,
                "language_gpu_vision_overlap_fraction": 0.0,
                "gpu_tiles_outstanding_at_arrival": 0,
                "npu_tiles_outstanding_at_arrival": 0,
                "decoder_requests_outstanding_at_arrival": 0,
                "output_tokens": 2,
                "error": "",
                "fallback_reason": "",
                "target_scv": 0.0,
                "realized_scv": diagnostics["realized_scv"],
            })
            for tile_index, device in enumerate(plan):
                tiles.append({
                    "request_id": request_id,
                    "tile_index": tile_index,
                    "planned_device": device,
                    "actual_device": device,
                    "enqueue_s": arrival,
                    "start_s": arrival + 0.001,
                    "end_s": arrival + 0.010,
                    "queue_wait_ms": 1.0,
                    "service_ms": 9.0,
                    "device_idle_before_ms": 1.0,
                    "language_overlap_ms": 0.0,
                    "language_overlap_fraction": 0.0,
                    "feature_shape": "1x256x896",
                })
        write_csv(run / "results.csv", requests)
        write_csv(run / "tiles.csv", tiles)
        return run, spec

    def test_single_validator_accepts_partial_and_rejects_assignment_drift(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, spec = self.make_fixture(
                root,
                npu_tiles=2,
                config_id="partial",
                sequence=1,
                frozen=root / "frozen.csv",
            )
            result = validate_single(
                run, spec, requests_expected=3, max_tokens=2
            )
            self.assertTrue(result["valid"], result["errors"])
            with (run / "tiles.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[0]["actual_device"] = (
                "NPU" if rows[0]["actual_device"] == "GPU" else "GPU"
            )
            write_csv(run / "tiles.csv", rows)
            result = validate_single(
                run, spec, requests_expected=3, max_tokens=2
            )
            self.assertFalse(result["valid"])
            self.assertTrue(any(
                "device assignment" in error for error in result["errors"]
            ))

    def test_six_level_matrix_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frozen = root / "frozen.csv"
            specs = []
            for sequence, npu_tiles in enumerate(range(6), start=1):
                _, spec = self.make_fixture(
                    root,
                    npu_tiles=npu_tiles,
                    config_id=f"k-{npu_tiles}",
                    sequence=sequence,
                    frozen=frozen,
                )
                specs.append(spec)
            plan = root / "plan.tsv"
            write_plan(plan, specs)
            result = validate_matrix(
                root,
                plan,
                requests_expected=3,
                max_tokens=2,
                configurations_expected=6,
                blocks_expected=1,
            )
            self.assertTrue(result["valid"], result["errors"])
            self.assertEqual(result["valid_configurations"], 6)
            self.assertEqual(result["valid_blocks"], 1)
            self.assertEqual(len(result["comparisons"]), 6)
            self.assertTrue(all(
                row["minus_k0_e2e_ms_p50"] == 0.0
                for row in result["comparisons"]
            ))


if __name__ == "__main__":
    unittest.main()
