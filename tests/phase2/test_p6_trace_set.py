import tempfile
import unittest
from pathlib import Path

import numpy as np

from phase2.arrival_traces import generate_arrival_trace, write_trace_csv
from phase2.p6_trace_set import PATTERNS, prefix_trace, reorder_trace


class P6TraceSetTests(unittest.TestCase):
    def test_reordering_is_deterministic_and_preserves_exact_multiset(self) -> None:
        source = generate_arrival_trace(
            requests=120, rate=1.0, target_scv=1.0, seed=101
        )
        for pattern in PATTERNS:
            first = reorder_trace(source, pattern=pattern)
            second = reorder_trace(source, pattern=pattern)
            self.assertEqual(first.gaps_s.tobytes(), second.gaps_s.tobytes())
            self.assertTrue(np.array_equal(
                np.sort(first.gaps_s[1:]), np.sort(source.gaps_s[1:])
            ))
            self.assertAlmostEqual(
                first.planned_duration_s, source.planned_duration_s, places=12
            )

    def test_patterns_are_distinct(self) -> None:
        source = generate_arrival_trace(
            requests=120, rate=1.0, target_scv=4.0, seed=303
        )
        short = reorder_trace(source, pattern="SHORT_CORR")
        long = reorder_trace(source, pattern="LONG_CORR")
        self.assertNotEqual(short.trace_hash, long.trace_hash)
        self.assertFalse(np.array_equal(short.gaps_s, long.gaps_s))

    def test_unknown_pattern_is_rejected(self) -> None:
        source = generate_arrival_trace(
            requests=10, rate=1.0, target_scv=1.0, seed=101
        )
        with self.assertRaises(ValueError):
            reorder_trace(source, pattern="UNKNOWN")

    def test_prefix_is_explicitly_not_duration_matched(self) -> None:
        source = generate_arrival_trace(
            requests=20, rate=1.0, target_scv=1.0, seed=101
        )
        prefix = prefix_trace(source, 8)
        self.assertEqual(prefix.requests, 8)
        self.assertFalse(prefix.matched_duration)
        self.assertTrue(np.array_equal(prefix.gaps_s, source.gaps_s[:8]))


if __name__ == "__main__":
    unittest.main()
