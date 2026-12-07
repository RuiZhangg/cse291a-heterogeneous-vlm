import unittest

from phase2.analyze_p6b_m1 import average_ranks, spearman


class AnalyzeP6BM1Tests(unittest.TestCase):
    def test_average_ranks_handles_ties(self) -> None:
        self.assertEqual(average_ranks([3, 1, 1, 2]).tolist(), [4.0, 1.5, 1.5, 3.0])

    def test_spearman_order(self) -> None:
        self.assertAlmostEqual(spearman([1, 2, 3], [4, 5, 6]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3], [6, 5, 4]), -1.0)


if __name__ == "__main__":
    unittest.main()
