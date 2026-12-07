import unittest

import numpy as np

from phase2.arrival_traces import generate_arrival_trace
from phase2.p6b_trace_set import RHO_LEVELS, extended_diagnostics, reorder_trace


class P6BTraceSetTests(unittest.TestCase):
    def test_reordering_is_deterministic_and_exact_multiset(self) -> None:
        source = generate_arrival_trace(requests=120, rate=1.0, target_scv=4.0, seed=202)
        for rho in RHO_LEVELS.values():
            first = reorder_trace(source, rho)
            second = reorder_trace(source, rho)
            self.assertEqual(first.gaps_s.tobytes(), second.gaps_s.tobytes())
            self.assertTrue(np.array_equal(np.sort(first.gaps_s[1:]), np.sort(source.gaps_s[1:])))

    def test_idc_is_finite(self) -> None:
        source = generate_arrival_trace(requests=120, rate=1.0, target_scv=1.0, seed=101)
        diagnostics = extended_diagnostics(reorder_trace(source, 0.78))
        self.assertTrue(np.isfinite(diagnostics["idc_2s"]))
        self.assertTrue(np.isfinite(diagnostics["idc_10s"]))


if __name__ == "__main__":
    unittest.main()
