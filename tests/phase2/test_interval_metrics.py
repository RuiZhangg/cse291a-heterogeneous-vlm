import unittest

from phase2.interval_metrics import (
    intersection_duration,
    interval_duration,
    merge_intervals,
    point_in_intervals,
)


class IntervalMetricTests(unittest.TestCase):
    def test_merge_unsorted_nested_overlapping_and_touching(self) -> None:
        intervals = [(5, 7), (1, 3), (2, 4), (7, 8), (2.5, 3.5)]
        self.assertEqual(merge_intervals(intervals), ((1.0, 4.0), (5.0, 8.0)))
        self.assertEqual(interval_duration(intervals), 6.0)

    def test_empty_and_zero_length(self) -> None:
        self.assertEqual(merge_intervals([]), ())
        self.assertEqual(merge_intervals([(1, 1)]), ())
        self.assertEqual(intersection_duration([], [(0, 2)]), 0.0)

    def test_intersection_uses_unions_without_double_counting(self) -> None:
        first = [(0, 3), (2, 5), (8, 10)]
        second = [(1, 2), (4, 9)]
        self.assertEqual(intersection_duration(first, second), 3.0)

    def test_half_open_point_membership(self) -> None:
        intervals = [(1, 2), (3, 4)]
        self.assertTrue(point_in_intervals(1, intervals))
        self.assertFalse(point_in_intervals(2, intervals))
        self.assertTrue(point_in_intervals(3.5, intervals))

    def test_invalid_intervals_and_points_fail(self) -> None:
        with self.assertRaises(ValueError):
            merge_intervals([(2, 1)])
        with self.assertRaises(ValueError):
            merge_intervals([(0, float("inf"))])
        with self.assertRaises(ValueError):
            point_in_intervals(float("nan"), [])


if __name__ == "__main__":
    unittest.main()
