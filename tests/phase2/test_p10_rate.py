import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from phase2.arrival_traces import generate_arrival_trace
from phase2.p10_rate_matrix import K_VALUES, matrix_specs, read_plan, write_plan
from phase2.p10_rate_trace_set import scale_trace


class P10RateTests(unittest.TestCase):
    def test_scaling_preserves_shape_and_changes_duration(self) -> None:
        source = generate_arrival_trace(requests=120, rate=1.0, target_scv=4.0, seed=101)
        low = scale_trace(source, 0.7); high = scale_trace(source, 1.3)
        self.assertAlmostEqual(low.realized_rate, 0.7)
        self.assertAlmostEqual(high.realized_rate, 1.3)
        self.assertTrue(np.allclose(low.gaps_s * 0.7, source.gaps_s, rtol=0, atol=1e-12))
        self.assertTrue(np.allclose(high.gaps_s * 1.3, source.gaps_s, rtol=0, atol=1e-12))
        self.assertGreater(low.planned_duration_s, source.planned_duration_s)
        self.assertLess(high.planned_duration_s, source.planned_duration_s)

    def test_matrix_membership_balance_and_round_trip(self) -> None:
        specs = matrix_specs()
        self.assertEqual(len(specs), 64)
        self.assertEqual(len({spec.config_id for spec in specs}), 64)
        positions = Counter()
        for block in range(16):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.npu_tiles for spec in group}, set(K_VALUES))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
            for spec in group: positions[(spec.npu_tiles, spec.position)] += 1
        self.assertEqual(set(positions.values()), {4})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.tsv"; write_plan(path, specs)
            self.assertEqual(read_plan(path), specs)


if __name__ == "__main__": unittest.main()
