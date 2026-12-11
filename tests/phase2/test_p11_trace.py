import tempfile
import unittest
from pathlib import Path

from phase2.p11_trace_set import audit_trace_set, create_trace_set


class P11TraceTests(unittest.TestCase):
    def test_create_and_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            manifest = create_trace_set(root)
            self.assertEqual(manifest["trace_count"], 16)
            self.assertEqual(set(manifest["seeds"]), {1313, 1414})
            self.assertTrue(audit_trace_set(root)["valid"])


if __name__ == "__main__":
    unittest.main()
