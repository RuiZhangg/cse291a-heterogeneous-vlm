import tempfile
import unittest
from pathlib import Path

from phase2.p7_stationary_matrix import METHODS, matrix_specs
from phase2.p7_trace_set import audit_trace_set, create_trace_set


class P7TraceAndMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name) / "traces"
        create_trace_set(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_heldout_trace_set_is_reproducible_and_valid(self):
        result = audit_trace_set(self.root)
        self.assertTrue(result["valid"], result["errors"])
        self.assertEqual(result["trace_count"], 18)

    def test_matrix_is_complete_balanced_and_heldout(self):
        specs = matrix_specs(self.root)
        self.assertEqual(len(specs), 108)
        self.assertEqual(len({spec.config_id for spec in specs}), 108)
        self.assertEqual({spec.seed for spec in specs}, {404, 505, 606})
        for block in range(18):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.method for spec in group}, set(METHODS))
        for method in METHODS:
            self.assertEqual(
                {spec.position for spec in specs if spec.method == method},
                set(range(6)),
            )


if __name__ == "__main__":
    unittest.main()
