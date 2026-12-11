import unittest
from collections import Counter
from pathlib import Path

from phase2.p11_matrix import METHODS, matrix_specs


ROOT = Path(__file__).resolve().parents[2]


class P11MatrixTests(unittest.TestCase):
    def test_complete_balanced_plan(self):
        specs = matrix_specs(ROOT / "configs/phase2/p11_heldout_traces")
        self.assertEqual(len(specs), 96)
        self.assertEqual(len({spec.config_id for spec in specs}), 96)
        self.assertEqual(Counter(spec.method for spec in specs), Counter({method: 16 for method in METHODS}))
        self.assertEqual({spec.seed for spec in specs}, {1313, 1414})
        self.assertEqual({spec.rate for spec in specs}, {0.7, 1.3})
        for block in range(16):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.method for spec in group}, set(METHODS))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
        for method in METHODS:
            counts = Counter(spec.position for spec in specs if spec.method == method)
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_registered_gate_blocks_first(self):
        specs = matrix_specs(ROOT / "configs/phase2/p11_heldout_traces")
        first = [spec for spec in specs if spec.block == 0][0]
        second = [spec for spec in specs if spec.block == 1][0]
        self.assertEqual((first.rate, first.target_scv, first.seed, first.pattern), (0.7, 1.0, 1313, "RHO_020"))
        self.assertEqual((second.rate, second.target_scv, second.seed, second.pattern), (1.3, 4.0, 1313, "RHO_085"))


if __name__ == "__main__":
    unittest.main()
