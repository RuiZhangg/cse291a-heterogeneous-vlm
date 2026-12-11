import unittest

from phase2.analyze_p1_endpoint import average_ranks, mean_range, spearman


class P1EndpointAnalysisTests(unittest.TestCase):
    def test_average_ranks_handles_ties(self) -> None:
        self.assertEqual(average_ranks([0.0, 0.0, 2.0, 1.0]), [1.5, 1.5, 4.0, 3.0])

    def test_mean_range(self) -> None:
        self.assertEqual(mean_range([3.0, -1.0, 1.0]), {"mean": 1.0, "min": -1.0, "max": 3.0})

    def test_spearman_sign_and_ties(self) -> None:
        self.assertAlmostEqual(spearman([0, 1, 2, 3], [4, 3, 2, 1]), -1.0)
        self.assertLess(spearman([0, 0, 1, 2], [3, 3, 2, 1]), -0.99)


if __name__ == "__main__":
    unittest.main()
