import tempfile
import unittest
from collections import Counter
from pathlib import Path

from phase2.p6_correlation_matrix import K_VALUES, matrix_specs, write_plan, read_plan


class P6CorrelationMatrixTests(unittest.TestCase):
    def test_plan_has_exact_balanced_membership(self) -> None:
        specs = matrix_specs()
        self.assertEqual(len(specs), 48)
        self.assertEqual([spec.sequence for spec in specs], list(range(1, 49)))
        self.assertEqual(len({spec.config_id for spec in specs}), 48)
        positions = Counter()
        for block in range(12):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual(len(group), 4)
            self.assertEqual({spec.npu_tiles for spec in group}, set(K_VALUES))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
            for spec in group:
                positions[(spec.npu_tiles, spec.position)] += 1
        self.assertEqual(set(positions.values()), {3})

    def test_plan_round_trip(self) -> None:
        specs = matrix_specs()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.tsv"
            write_plan(path, specs)
            self.assertEqual(read_plan(path), specs)


if __name__ == "__main__":
    unittest.main()
