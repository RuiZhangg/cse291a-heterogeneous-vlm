import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from phase2.p8_recovery_matrix import METHODS, matrix_specs
from phase2.p8_recovery_trace_set import (
    BASE_BOUNDARY_GAP_S,
    RECOVERY_GAPS_S,
    SEEDS,
    audit_trace_set,
    create_trace_set,
    recovery_trace,
)


class P8RecoveryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name) / "traces"
        create_trace_set(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_recovery_gap_is_only_cross_level_intervention(self):
        reference, phases = recovery_trace(SEEDS[0], 0.0)
        np.testing.assert_array_equal(reference.gaps_s[1:60], reference.gaps_s[121:180])
        np.testing.assert_array_equal(phases[0].gaps_s, phases[2].gaps_s)
        self.assertEqual(reference.gaps_s[60], BASE_BOUNDARY_GAP_S)
        for gap in RECOVERY_GAPS_S:
            trace, _ = recovery_trace(SEEDS[0], gap)
            self.assertEqual(trace.gaps_s[120], BASE_BOUNDARY_GAP_S + gap)
            candidate = trace.gaps_s.copy()
            candidate[120] = reference.gaps_s[120]
            np.testing.assert_array_equal(candidate, reference.gaps_s)

    def test_trace_set_is_reproducible_and_valid(self):
        result = audit_trace_set(self.root)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["trace_count"], 12)

    def test_trace_audit_rejects_corruption(self):
        corrupted = Path(self.temporary.name) / "corrupted"
        shutil.copytree(self.root, corrupted)
        trace = corrupted / "seed-1001" / "gap-30s" / "trace.csv"
        trace.write_text(trace.read_text() + "\n")
        result = audit_trace_set(corrupted)
        self.assertFalse(result["valid"])
        self.assertTrue(any("hash mismatch" in error for error in result["errors"]))

    def test_matrix_is_complete_and_balanced(self):
        specs = matrix_specs(self.root)
        self.assertEqual(len(specs), 36)
        self.assertEqual(len({spec.config_id for spec in specs}), 36)
        self.assertEqual({spec.seed for spec in specs}, set(SEEDS))
        self.assertEqual({spec.recovery_gap_s for spec in specs}, set(RECOVERY_GAPS_S))
        for block in range(12):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.method for spec in group}, set(METHODS))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
        for method in METHODS:
            counts = Counter(spec.position for spec in specs if spec.method == method)
            self.assertEqual(counts, Counter({0: 4, 1: 4, 2: 4}))


if __name__ == "__main__":
    unittest.main()
