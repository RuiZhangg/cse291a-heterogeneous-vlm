from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phase2.offload_plan import (  # noqa: E402
    make_tile_plan,
    partition_tile_plan,
    reassemble_tile_features,
    validate_tile_plan,
)


class OffloadPlanTests(unittest.TestCase):
    def test_endpoint_plans(self) -> None:
        self.assertEqual(
            make_tile_plan(total_tiles=5, npu_tiles=0, request_id=7),
            ("GPU",) * 5,
        )
        self.assertEqual(
            make_tile_plan(total_tiles=5, npu_tiles=5, request_id=7),
            ("NPU",) * 5,
        )

    def test_every_plan_has_exact_npu_count(self) -> None:
        for total_tiles in (3, 5):
            for npu_tiles in range(total_tiles + 1):
                for request_id in range(2 * total_tiles):
                    plan = make_tile_plan(
                        total_tiles=total_tiles,
                        npu_tiles=npu_tiles,
                        request_id=request_id,
                    )
                    validate_tile_plan(
                        plan, total_tiles=total_tiles, npu_tiles=npu_tiles
                    )

    def test_rotation_balances_each_tile(self) -> None:
        for total_tiles in (3, 5):
            for npu_tiles in range(total_tiles + 1):
                counts = np.zeros(total_tiles, dtype=int)
                for request_id in range(total_tiles):
                    plan = make_tile_plan(
                        total_tiles=total_tiles,
                        npu_tiles=npu_tiles,
                        request_id=request_id,
                    )
                    counts += np.array([device == "NPU" for device in plan])
                np.testing.assert_array_equal(counts, np.full(total_tiles, npu_tiles))

    def test_partition_indices_match_plan(self) -> None:
        plan = make_tile_plan(total_tiles=5, npu_tiles=2, request_id=4)
        parts = partition_tile_plan(plan)
        self.assertEqual(parts["NPU"], (0, 4))
        self.assertEqual(parts["GPU"], (1, 2, 3))

    def test_reassembly_restores_original_order(self) -> None:
        records = [
            (3, np.full((1, 2), 3)),
            (1, np.full((1, 2), 1)),
            (4, np.full((1, 2), 4)),
            (0, np.full((1, 2), 0)),
            (2, np.full((1, 2), 2)),
        ]
        combined = reassemble_tile_features(records, total_tiles=5)
        np.testing.assert_array_equal(combined[:, 0], np.arange(5))
        self.assertEqual(combined.shape, (5, 2))

    def test_missing_duplicate_and_shape_errors_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing"):
            reassemble_tile_features(
                [(0, np.zeros((1, 2)))], total_tiles=2
            )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reassemble_tile_features(
                [(0, np.zeros((1, 2))), (0, np.zeros((1, 2)))],
                total_tiles=2,
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            reassemble_tile_features(
                [(0, np.zeros((1, 2))), (1, np.zeros((1, 3)))],
                total_tiles=2,
            )

    def test_invalid_plan_arguments_fail(self) -> None:
        with self.assertRaises(ValueError):
            make_tile_plan(total_tiles=0, npu_tiles=0, request_id=0)
        with self.assertRaises(ValueError):
            make_tile_plan(total_tiles=3, npu_tiles=4, request_id=0)
        with self.assertRaises(ValueError):
            make_tile_plan(total_tiles=3, npu_tiles=1, request_id=-1)


if __name__ == "__main__":
    unittest.main()
