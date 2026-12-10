"""Deterministic arrival-trace generation and diagnostics for Phase 2."""

from __future__ import annotations

import csv
import hashlib
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np


TRACE_HASH_VERSION = b"phase2-arrival-v1\0"


@dataclass(frozen=True)
class ArrivalTrace:
    """A complete, reusable request-arrival plan.

    ``gaps_s`` has one entry per request. The first entry is always zero; every
    later entry is the delay from the previous planned arrival.
    """

    requests: int
    rate: float
    target_scv: float
    seed: int
    matched_duration: bool
    gaps_s: np.ndarray

    def __post_init__(self) -> None:
        gaps = np.asarray(self.gaps_s, dtype=np.float64)
        if self.requests < 2:
            raise ValueError("requests must be at least 2")
        if self.rate <= 0:
            raise ValueError("rate must be positive")
        if self.target_scv < 0:
            raise ValueError("target_scv must be nonnegative")
        if gaps.shape != (self.requests,):
            raise ValueError(
                f"expected {self.requests} gaps, received shape {gaps.shape}"
            )
        if gaps[0] != 0.0:
            raise ValueError("the first arrival gap must be exactly zero")
        if not np.all(np.isfinite(gaps)) or np.any(gaps < 0):
            raise ValueError("arrival gaps must be finite and nonnegative")
        object.__setattr__(self, "gaps_s", gaps.copy())

    @property
    def arrivals_s(self) -> np.ndarray:
        return np.cumsum(self.gaps_s, dtype=np.float64)

    @property
    def planned_duration_s(self) -> float:
        return float(self.gaps_s[1:].sum())

    @property
    def realized_rate(self) -> float:
        return (self.requests - 1) / self.planned_duration_s

    @property
    def trace_hash(self) -> str:
        digest = hashlib.sha256()
        digest.update(TRACE_HASH_VERSION)
        digest.update(
            struct.pack(
                "!Qddq?",
                self.requests,
                self.rate,
                self.target_scv,
                self.seed,
                self.matched_duration,
            )
        )
        digest.update(self.gaps_s.astype(">f8", copy=False).tobytes())
        return digest.hexdigest()


def generate_arrival_trace(
    *,
    requests: int,
    rate: float,
    target_scv: float,
    seed: int,
    match_duration: bool = True,
) -> ArrivalTrace:
    """Generate a periodic or Gamma-renewal request trace.

    For ``target_scv > 0``, Gamma shape is ``1 / target_scv`` and scale is
    chosen for mean gap ``1 / rate``. Duration matching rescales the finite
    sample to exactly ``(requests - 1) / rate`` without changing its CV/SCV.
    """

    if requests < 2:
        raise ValueError("requests must be at least 2")
    if rate <= 0:
        raise ValueError("rate must be positive")
    if target_scv < 0:
        raise ValueError("target_scv must be nonnegative")

    gap_count = requests - 1
    mean_gap = 1.0 / rate
    if target_scv == 0:
        positive_gaps = np.full(gap_count, mean_gap, dtype=np.float64)
    else:
        shape = 1.0 / target_scv
        scale = mean_gap / shape
        rng = np.random.default_rng(seed)
        positive_gaps = rng.gamma(shape=shape, scale=scale, size=gap_count)

    if match_duration and target_scv > 0:
        sampled_duration = float(positive_gaps.sum())
        if sampled_duration <= 0 or not np.isfinite(sampled_duration):
            raise RuntimeError("sampled arrival trace has invalid duration")
        desired_duration = gap_count / rate
        positive_gaps = positive_gaps * (desired_duration / sampled_duration)

    gaps = np.concatenate((np.array([0.0]), positive_gaps.astype(np.float64)))
    return ArrivalTrace(
        requests=requests,
        rate=float(rate),
        target_scv=float(target_scv),
        seed=int(seed),
        matched_duration=bool(match_duration),
        gaps_s=gaps,
    )


def _max_arrivals_in_window(arrivals_s: np.ndarray, window_s: float) -> int:
    if window_s <= 0:
        raise ValueError("window_s must be positive")
    best = 0
    right = 0
    for left, start in enumerate(arrivals_s):
        right = max(right, left)
        limit = start + window_s
        while right < len(arrivals_s) and arrivals_s[right] < limit:
            right += 1
        best = max(best, right - left)
    return best


def trace_diagnostics(
    trace: ArrivalTrace,
    *,
    windows_s: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0),
    service_thresholds_s: Mapping[str, float] | None = None,
) -> dict[str, float | int | str]:
    """Return finite-trace variability and burst diagnostics."""

    gaps = trace.gaps_s[1:]
    arrivals = trace.arrivals_s
    mean_gap = float(gaps.mean())
    identical_gaps = bool(np.all(gaps == gaps[0]))
    std_gap = 0.0 if identical_gaps else float(gaps.std(ddof=0))
    cv = std_gap / mean_gap if mean_gap else 0.0
    scv = cv * cv
    if len(gaps) > 1 and not identical_gaps:
        lag1 = float(np.corrcoef(gaps[:-1], gaps[1:])[0, 1])
    else:
        lag1 = 0.0

    percentiles = np.percentile(gaps, [5, 50, 95])
    result: dict[str, float | int | str] = {
        "trace_hash": trace.trace_hash,
        "requests": trace.requests,
        "target_rate": trace.rate,
        "realized_rate": trace.realized_rate,
        "target_scv": trace.target_scv,
        "realized_cv": cv,
        "realized_scv": scv,
        "mean_gap_s": mean_gap,
        "std_gap_s": std_gap,
        "min_gap_s": float(gaps.min()),
        "p05_gap_s": float(percentiles[0]),
        "p50_gap_s": float(percentiles[1]),
        "p95_gap_s": float(percentiles[2]),
        "max_gap_s": float(gaps.max()),
        "lag1_gap_autocorrelation": lag1,
        "planned_duration_s": trace.planned_duration_s,
    }
    for window in windows_s:
        label_ms = int(round(window * 1000))
        result[f"max_arrivals_{label_ms}ms"] = _max_arrivals_in_window(
            arrivals, window
        )
    for name, threshold in (service_thresholds_s or {}).items():
        if threshold <= 0:
            raise ValueError(f"service threshold {name!r} must be positive")
        result[f"fraction_gaps_below_{name}"] = float(np.mean(gaps < threshold))
    return result


def write_trace_csv(trace: ArrivalTrace, path: str | Path) -> None:
    """Write a self-describing, round-trippable trace CSV."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    arrivals = trace.arrivals_s
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "request_id",
                "gap_s",
                "arrival_s",
                "rate",
                "target_scv",
                "seed",
                "matched_duration",
                "trace_hash",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        for request_id, (gap, arrival) in enumerate(zip(trace.gaps_s, arrivals)):
            writer.writerow(
                {
                    "request_id": request_id,
                    "gap_s": format(float(gap), ".17g"),
                    "arrival_s": format(float(arrival), ".17g"),
                    "rate": format(trace.rate, ".17g"),
                    "target_scv": format(trace.target_scv, ".17g"),
                    "seed": trace.seed,
                    "matched_duration": int(trace.matched_duration),
                    "trace_hash": trace.trace_hash,
                }
            )


def read_trace_csv(path: str | Path) -> ArrivalTrace:
    """Load and validate a trace written by :func:`write_trace_csv`."""

    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 2:
        raise ValueError("trace CSV must contain at least two requests")

    expected_ids = list(range(len(rows)))
    ids = [int(row["request_id"]) for row in rows]
    if ids != expected_ids:
        raise ValueError("request IDs must be contiguous and ordered from zero")

    metadata = {
        key: {row[key] for row in rows}
        for key in ("rate", "target_scv", "seed", "matched_duration", "trace_hash")
    }
    if any(len(values) != 1 for values in metadata.values()):
        raise ValueError("trace metadata is inconsistent across CSV rows")

    trace = ArrivalTrace(
        requests=len(rows),
        rate=float(rows[0]["rate"]),
        target_scv=float(rows[0]["target_scv"]),
        seed=int(rows[0]["seed"]),
        matched_duration=bool(int(rows[0]["matched_duration"])),
        gaps_s=np.array([float(row["gap_s"]) for row in rows]),
    )
    recorded_arrivals = np.array([float(row["arrival_s"]) for row in rows])
    if not np.array_equal(trace.arrivals_s, recorded_arrivals):
        raise ValueError("recorded arrivals do not match cumulative gaps")
    if trace.trace_hash != rows[0]["trace_hash"]:
        raise ValueError("trace hash mismatch")
    return trace

