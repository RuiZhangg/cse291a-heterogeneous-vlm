import csv
import json
import tempfile
import unittest
from pathlib import Path

from phase2.p1_trace_set import (
    compare_trace_sets,
    create_trace_set,
    validate_trace_set,
)


class P1TraceSetTests(unittest.TestCase):
    def test_small_matrix_is_deterministic_and_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first"
            second = root / "second"
            one = create_trace_set(
                first,
                requests=40,
                target_scvs=(0.0, 0.25, 4.0),
                seeds=(101, 202),
            )
            two = create_trace_set(
                second,
                requests=40,
                target_scvs=(0.0, 0.25, 4.0),
                seeds=(101, 202),
            )
            self.assertEqual(one["trace_set_hash"], two["trace_set_hash"])
            self.assertEqual(compare_trace_sets(first, second), [])
            audit = validate_trace_set(first)
            self.assertTrue(audit["valid"], audit["errors"])
            self.assertEqual(audit["trace_count"], 6)

    def test_nonempty_destination_is_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "traces"
            root.mkdir()
            (root / "keep.txt").write_text("keep")
            with self.assertRaises(FileExistsError):
                create_trace_set(root)
            self.assertEqual((root / "keep.txt").read_text(), "keep")

    def test_corrupted_trace_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "traces"
            manifest = create_trace_set(
                root,
                requests=40,
                target_scvs=(0.0, 0.25, 4.0),
                seeds=(101,),
            )
            trace_path = root / manifest["records"][1]["trace_path"]
            with trace_path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            rows[1]["gap_s"] = "9"
            with trace_path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            audit = validate_trace_set(root)
            self.assertFalse(audit["valid"])
            self.assertTrue(any("trace file hash mismatch" in error for error in audit["errors"]))

    def test_manifest_hash_corruption_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "traces"
            create_trace_set(
                root,
                requests=40,
                target_scvs=(0.0, 0.25, 4.0),
                seeds=(101,),
            )
            path = root / "manifest.json"
            manifest = json.loads(path.read_text())
            manifest["trace_set_hash"] = "0" * 64
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            audit = validate_trace_set(root)
            self.assertIn("trace-set hash mismatch", audit["errors"])


if __name__ == "__main__":
    unittest.main()
