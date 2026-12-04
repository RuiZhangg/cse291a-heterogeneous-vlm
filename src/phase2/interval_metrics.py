"""Validated interval operations for Phase 2 mechanism measurements."""

from __future__ import annotations

from collections.abc import Iterable
import math


Interval = tuple[float, float]


def merge_intervals(intervals: Iterable[Interval]) -> tuple[Interval, ...]:
    """Return sorted, nonoverlapping half-open intervals.

    Touching intervals are merged because their union has no positive gap.
    """

    checked: list[Interval] = []
    for start, end in intervals:
        start = float(start)
        end = float(end)
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("interval endpoints must be finite")
        if end < start:
            raise ValueError(f"interval end {end} precedes start {start}")
        if end > start:
            checked.append((start, end))
    checked.sort()
    merged: list[list[float]] = []
    for start, end in checked:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return tuple((start, end) for start, end in merged)


def interval_duration(intervals: Iterable[Interval]) -> float:
    """Return the duration of an interval union."""

    return sum(end - start for start, end in merge_intervals(intervals))


def intersection_duration(
    first: Iterable[Interval], second: Iterable[Interval]
) -> float:
    """Return duration covered by both interval unions."""

    left = merge_intervals(first)
    right = merge_intervals(second)
    i = 0
    j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        total += max(0.0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def point_in_intervals(point: float, intervals: Iterable[Interval]) -> bool:
    """Return whether ``point`` lies in any half-open interval."""

    point = float(point)
    if not math.isfinite(point):
        raise ValueError("point must be finite")
    return any(start <= point < end for start, end in merge_intervals(intervals))
