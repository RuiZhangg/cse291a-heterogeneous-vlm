import tempfile
import unittest
from collections import Counter
from pathlib import Path

from phase2.p6b_m1_matrix import K_VALUES, matrix_specs, read_plan, write_plan


class P6BM1MatrixTests(unittest.TestCase):
    def test_plan_membership_and_position_balance(self) -> None:
        specs = matrix_specs()
        self.assertEqual(len(specs), 96)
        self.assertEqual(len({spec.config_id for spec in specs}), 96)
        positions = Counter()
        for block in range(24):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.npu_tiles for spec in group}, set(K_VALUES))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
            for spec in group: positions[(spec.npu_tiles, spec.position)] += 1
        self.assertEqual(set(positions.values()), {6})

    def test_plan_round_trip(self) -> None:
        specs = matrix_specs()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.tsv"; write_plan(path, specs)
            self.assertEqual(read_plan(path), specs)


if __name__ == "__main__": unittest.main()
