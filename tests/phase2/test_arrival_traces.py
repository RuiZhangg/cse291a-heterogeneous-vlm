from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from phase2.arrival_traces import (  # noqa: E402
    generate_arrival_trace,
    read_trace_csv,
    trace_diagnostics,
    write_trace_csv,
)


class ArrivalTraceTests(unittest.TestCase):
    def test_periodic_trace_has_exact_duration_and_zero_scv(self) -> None:
        trace = generate_arrival_trace(
            requests=120, rate=1.5, target_scv=0, seed=101
        )
        self.assertAlmostEqual(trace.planned_duration_s, 119 / 1.5, places=12)
        self.assertAlmostEqual(trace.realized_rate, 1.5, places=12)
        diagnostics = trace_diagnostics(trace)
        self.assertEqual(diagnostics["realized_scv"], 0.0)
        np.testing.assert_array_equal(trace.gaps_s[1:], np.full(119, 1 / 1.5))

    def test_gamma_trace_is_seed_deterministic_and_duration_matched(self) -> None:
        kwargs = dict(requests=120, rate=1.0, target_scv=2.0)
        first = generate_arrival_trace(seed=202, **kwargs)
        repeated = generate_arrival_trace(seed=202, **kwargs)
        different = generate_arrival_trace(seed=303, **kwargs)
        np.testing.assert_array_equal(first.gaps_s, repeated.gaps_s)
        self.assertEqual(first.trace_hash, repeated.trace_hash)
        self.assertNotEqual(first.trace_hash, different.trace_hash)
        self.assertAlmostEqual(first.planned_duration_s, 119.0, places=12)
        self.assertAlmostEqual(first.realized_rate, 1.0, places=12)

    def test_duration_scaling_preserves_scv(self) -> None:
        unmatched = generate_arrival_trace(
            requests=120, rate=1.0, target_scv=4.0, seed=101,
            match_duration=False,
        )
        matched = generate_arrival_trace(
            requests=120, rate=1.0, target_scv=4.0, seed=101,
            match_duration=True,
        )
        unmatched_scv = trace_diagnostics(unmatched)["realized_scv"]
        matched_scv = trace_diagnostics(matched)["realized_scv"]
        self.assertAlmostEqual(unmatched_scv, matched_scv, places=12)

    def test_large_gamma_sample_approaches_target_scv(self) -> None:
        trace = generate_arrival_trace(
            requests=100_001, rate=1.0, target_scv=2.0, seed=101
        )
        realized = float(trace_diagnostics(trace)["realized_scv"])
        self.assertAlmostEqual(realized, 2.0, delta=0.08)

    def test_trace_csv_round_trip_is_exact(self) -> None:
        trace = generate_arrival_trace(
            requests=120, rate=1.0, target_scv=0.5, seed=303
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.csv"
            write_trace_csv(trace, path)
            restored = read_trace_csv(path)
        self.assertEqual(trace.trace_hash, restored.trace_hash)
        np.testing.assert_array_equal(trace.gaps_s, restored.gaps_s)
        np.testing.assert_array_equal(trace.arrivals_s, restored.arrivals_s)

    def test_periodic_window_counts_use_half_open_intervals(self) -> None:
        trace = generate_arrival_trace(
            requests=5, rate=2.0, target_scv=0, seed=101
        )
        diagnostics = trace_diagnostics(trace, windows_s=(1.0,))
        self.assertEqual(diagnostics["max_arrivals_1000ms"], 2)

    def test_invalid_arguments_fail(self) -> None:
        with self.assertRaises(ValueError):
            generate_arrival_trace(requests=1, rate=1, target_scv=1, seed=1)
        with self.assertRaises(ValueError):
            generate_arrival_trace(requests=2, rate=0, target_scv=1, seed=1)
        with self.assertRaises(ValueError):
            generate_arrival_trace(requests=2, rate=1, target_scv=-1, seed=1)


if __name__ == "__main__":
    unittest.main()

