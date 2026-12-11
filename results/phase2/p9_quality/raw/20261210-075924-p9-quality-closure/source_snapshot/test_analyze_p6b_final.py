import unittest

from phase2.analyze_p6b_final import interval_metrics


class AnalyzeP6BFinalTests(unittest.TestCase):
    def test_interval_metrics_area_and_union(self) -> None:
        result = interval_metrics([(0.0, 2.0), (1.0, 3.0), (5.0, 6.0)], "queue", "request_s")
        self.assertEqual(result["queue_area_request_s"], 5.0)
        self.assertEqual(result["queue_longest_busy_s"], 3.0)


if __name__ == "__main__":
    unittest.main()
