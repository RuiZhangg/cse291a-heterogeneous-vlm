import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from phase2.p7_changing_matrix import METHODS, matrix_specs
from phase2.p7_changing_trace_set import audit_trace_set, changing_trace, create_trace_set


class P7ChangingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name) / "traces"
        create_trace_set(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_trace_has_exact_repeated_recovery_phase(self):
        trace, phases = changing_trace("JOINT_PRESSURE", 707)
        self.assertEqual(trace.requests, 180)
        self.assertAlmostEqual(trace.planned_duration_s, 179.0)
        np.testing.assert_array_equal(trace.gaps_s[1:60], trace.gaps_s[121:180])
        np.testing.assert_array_equal(phases[0].gaps_s, phases[2].gaps_s)

    def test_trace_set_audit(self):
        result = audit_trace_set(self.root)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["trace_count"], 9)

    def test_matrix_membership_and_position_balance(self):
        specs = matrix_specs(self.root)
        self.assertEqual(len(specs), 54)
        self.assertEqual(len({spec.config_id for spec in specs}), 54)
        for block in range(9):
            self.assertEqual({spec.method for spec in specs if spec.block == block}, set(METHODS))
        for method in METHODS:
            counts = Counter(spec.position for spec in specs if spec.method == method)
            self.assertEqual(set(counts), set(range(6)))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)


if __name__ == "__main__":
    unittest.main()
