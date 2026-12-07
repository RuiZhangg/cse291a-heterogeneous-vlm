import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from phase2.arrival_traces import generate_arrival_trace
from phase2.p6b_m2_matrix import K_VALUES, matrix_specs, read_plan, write_plan
from phase2.p6b_m2_trace_set import block_reorder


class P6BM2Tests(unittest.TestCase):
    def test_block_reorder_is_deterministic_exact_multiset(self) -> None:
        source = generate_arrival_trace(requests=120, rate=1, target_scv=4, seed=202)
        first = block_reorder(source, stay=0.9, noise=0.3, candidate_seed=123)
        second = block_reorder(source, stay=0.9, noise=0.3, candidate_seed=123)
        self.assertEqual(first.gaps_s.tobytes(), second.gaps_s.tobytes())
        self.assertTrue(np.array_equal(np.sort(first.gaps_s[1:]), np.sort(source.gaps_s[1:])))

    def test_matrix_membership_balance_and_roundtrip(self) -> None:
        specs = matrix_specs(); self.assertEqual(len(specs), 48); self.assertEqual(len({s.config_id for s in specs}), 48)
        positions = Counter()
        for block in range(12):
            group = [s for s in specs if s.block == block]; self.assertEqual({s.npu_tiles for s in group}, set(K_VALUES))
            for spec in group: positions[(spec.npu_tiles, spec.position)] += 1
        self.assertEqual(set(positions.values()), {3})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.tsv"; write_plan(path, specs); self.assertEqual(read_plan(path), specs)


if __name__ == "__main__": unittest.main()
