"""Select system-relevant persistence descriptors from completed P2/P6 data."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


WINDOWS = (0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
PATTERNS = ("RENEWAL", "SHORT_CORR", "LONG_CORR")
K_VALUES = (0, 2, 4, 5)
TARGETS = (1.0, 4.0)
OUTCOMES = (
    "e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p95",
    "decoder_backlog_area_request_s", "gpu_backlog_area_tile_s",
    "npu_backlog_area_tile_s",
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def average_ranks(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def spearman(left: Iterable[float], right: Iterable[float]) -> float:
    x, y = average_ranks(left), average_ranks(right)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def count_windows(arrivals: np.ndarray, window: float, offset: float) -> np.ndarray:
    duration = float(arrivals[-1])
    edges = np.arange(offset, duration + window, window)
    if len(edges) < 3:
        return np.asarray([], dtype=float)
    counts, _ = np.histogram(arrivals, bins=edges)
    return counts.astype(float)


def idc_stats(arrivals: np.ndarray, window: float) -> dict[str, float]:
    values: list[float] = []
    all_counts: list[float] = []
    for fraction in (0.0, 0.25, 0.5, 0.75):
        counts = count_windows(arrivals, window, fraction * window)
        if counts.size and counts.mean() > 0:
            values.append(float(counts.var(ddof=0) / counts.mean()))
            all_counts.extend(counts.tolist())
    counts_array = np.asarray(all_counts, dtype=float)
    return {
        "idc": float(np.mean(values)),
        "idc_phase_min": float(np.min(values)),
        "idc_phase_max": float(np.max(values)),
        "count_p50": float(np.percentile(counts_array, 50)),
        "count_p95": float(np.percentile(counts_array, 95)),
        "count_max": float(np.max(counts_array)),
    }


def integrated_autocorrelation(gaps: np.ndarray) -> float:
    centered = gaps - gaps.mean()
    variance = float(np.dot(centered, centered))
    if variance == 0:
        return 0.0
    total = 1.0
    for lag in range(1, min(30, len(gaps) - 1) + 1):
        value = float(np.dot(centered[:-lag], centered[lag:]) / variance)
        if value <= 0:
            break
        total += 2 * value
    return total


def short_runs(gaps: np.ndarray) -> tuple[float, int]:
    threshold = float(np.median(gaps))
    runs: list[int] = []
    current = 0
    for value in gaps <= threshold:
        if value:
            current += 1
        elif current:
            runs.append(current)
            current = 0
    if current:
        runs.append(current)
    return float(np.mean(runs)), max(runs)


def descriptor_row(requests: list[dict[str, str]], pattern: str) -> dict[str, Any]:
    arrivals = np.asarray([float(row["planned_arrival_s"]) for row in requests])
    gaps = np.diff(arrivals)
    mean_gap = float(gaps.mean())
    run_mean, run_max = short_runs(gaps)
    row: dict[str, Any] = {
        "seed": int(requests[0]["request_id"]) if False else int(requests[0].get("seed", 0)),
        "target_scv": float(requests[0]["target_scv"]),
        "realized_scv": float(requests[0]["realized_scv"]),
        "pattern": pattern,
        "trace_hash": requests[0]["trace_hash"],
        "mean_gap_s": mean_gap,
        "lag1_gap_correlation": float(np.corrcoef(gaps[:-1], gaps[1:])[0, 1]),
        "integrated_gap_correlation": integrated_autocorrelation(gaps),
        "short_gap_run_mean": run_mean,
        "short_gap_run_max": run_max,
    }
    for window in WINDOWS:
        label = str(window).replace(".", "p")
        stats = idc_stats(arrivals, window)
        for key, value in stats.items():
            row[f"{key}_{label}s"] = value
    return row


def interval_area_and_longest(intervals: list[tuple[float, float]]) -> tuple[float, float]:
    valid = sorted((start, end) for start, end in intervals if end >= start)
    area = float(sum(end - start for start, end in valid))
    if not valid:
        return area, 0.0
    merged: list[list[float]] = []
    for start, end in valid:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return area, max(end - start for start, end in merged)


def combined_summary(p2_root: Path, p6_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source, pattern_override in ((p2_root, "RENEWAL"), (p6_root, None)):
        for row in read_rows(source / "summary.csv"):
            if float(row["target_scv"]) not in TARGETS or int(row["npu_tiles"]) not in K_VALUES:
                continue
            rows.append(dict(
                row,
                pattern=pattern_override or row["pattern"],
                source_root=str(source),
            ))
    return rows


def build_tables(p2_root: Path, p6_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summaries = combined_summary(p2_root, p6_root)
    descriptors: dict[tuple[float, int, str], dict[str, Any]] = {}
    runs: list[dict[str, Any]] = []
    for summary in summaries:
        attempt = Path(summary["source_root"]) / summary["attempt_path"]
        requests = read_rows(attempt / "results.csv")
        tiles = read_rows(attempt / "tiles.csv")
        key = (float(summary["target_scv"]), int(summary["seed"]), summary["pattern"])
        if key not in descriptors:
            item = descriptor_row(requests, summary["pattern"])
            item["seed"] = int(summary["seed"])
            descriptors[key] = item
        decoder = [(float(row["join_ready_s"]), float(row["complete_s"])) for row in requests]
        gpu = [(float(row["enqueue_s"]), float(row["end_s"])) for row in tiles if row["actual_device"] == "GPU"]
        npu = [(float(row["enqueue_s"]), float(row["end_s"])) for row in tiles if row["actual_device"] == "NPU"]
        decoder_area, decoder_long = interval_area_and_longest(decoder)
        gpu_area, gpu_long = interval_area_and_longest(gpu)
        npu_area, npu_long = interval_area_and_longest(npu)
        run: dict[str, Any] = {
            "target_scv": float(summary["target_scv"]), "realized_scv": float(summary["realized_scv"]),
            "seed": int(summary["seed"]), "pattern": summary["pattern"],
            "npu_tiles": int(summary["npu_tiles"]), "trace_hash": summary["trace_hash"],
            "decoder_backlog_area_request_s": decoder_area,
            "decoder_longest_busy_s": decoder_long,
            "gpu_backlog_area_tile_s": gpu_area,
            "gpu_longest_busy_s": gpu_long,
            "npu_backlog_area_tile_s": npu_area,
            "npu_longest_busy_s": npu_long,
        }
        for field in ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95"):
            run[field] = float(summary[field])
        run.update({key: value for key, value in descriptors[key].items() if key not in run})
        runs.append(run)
    return list(descriptors.values()), runs


def design_matrix(rows: list[dict[str, Any]], descriptor: str | None, train: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    columns: list[list[float]] = []
    for row in rows:
        base = [1.0, float(row["target_scv"]) == 4.0]
        base.extend(float(row["npu_tiles"]) == k for k in (2, 4, 5))
        if descriptor is not None:
            base.append(float(row[descriptor]))
        columns.append(base)
    matrix = np.asarray(columns, dtype=float)
    return matrix, matrix.mean(axis=0), matrix.std(axis=0)


def loso_cv(runs: list[dict[str, Any]], descriptors: list[str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for outcome in OUTCOMES:
        if any(outcome not in row for row in runs):
            continue
        for descriptor in [None, *descriptors]:
            errors: list[float] = []
            per_seed: list[float] = []
            for seed in (101, 202, 303):
                train = [row for row in runs if int(row["seed"]) != seed]
                test = [row for row in runs if int(row["seed"]) == seed]
                x_train, _, _ = design_matrix(train, descriptor)
                x_test, _, _ = design_matrix(test, descriptor)
                if descriptor is not None:
                    mean = float(np.mean(x_train[:, -1]))
                    std = float(np.std(x_train[:, -1])) or 1.0
                    x_train[:, -1] = (x_train[:, -1] - mean) / std
                    x_test[:, -1] = (x_test[:, -1] - mean) / std
                y_train = np.log1p([float(row[outcome]) for row in train])
                y_test = np.log1p([float(row[outcome]) for row in test])
                coefficients = np.linalg.lstsq(x_train, y_train, rcond=None)[0]
                seed_errors = (x_test @ coefficients - y_test) ** 2
                errors.extend(seed_errors.tolist())
                per_seed.append(float(np.sqrt(np.mean(seed_errors))))
            output.append({
                "outcome": outcome,
                "descriptor": descriptor or "SCV_AND_K_ONLY",
                "log_rmse": float(np.sqrt(np.mean(errors))),
                "seed_rmse_min": min(per_seed),
                "seed_rmse_max": max(per_seed),
            })
    baselines = {row["outcome"]: row["log_rmse"] for row in output if row["descriptor"] == "SCV_AND_K_ONLY"}
    for row in output:
        row["rmse_improvement_fraction"] = 1 - float(row["log_rmse"]) / float(baselines[row["outcome"]])
    return output


def associations(runs: list[dict[str, Any]], descriptors: list[str]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for descriptor in descriptors:
        for outcome in OUTCOMES:
            if any(outcome not in row for row in runs):
                continue
            values: list[float] = []
            for target in TARGETS:
                for k in K_VALUES:
                    group = [row for row in runs if float(row["target_scv"]) == target and int(row["npu_tiles"]) == k]
                    values.append(spearman([row[descriptor] for row in group], [row[outcome] for row in group]))
            finite = [value for value in values if np.isfinite(value)]
            output.append({
                "descriptor": descriptor, "outcome": outcome,
                "mean_within_cell_spearman": float(np.mean(finite)),
                "min_within_cell_spearman": float(np.min(finite)),
                "max_within_cell_spearman": float(np.max(finite)),
            })
    return output


def plot_idc(descriptors: list[dict[str, Any]], figure_dir: Path) -> None:
    colors = {"RENEWAL": "#202020", "SHORT_CORR": "#0072b2", "LONG_CORR": "#d55e00"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), sharey=False)
    for axis, target in zip(axes, TARGETS):
        for pattern in PATTERNS:
            group = [row for row in descriptors if float(row["target_scv"]) == target and row["pattern"] == pattern]
            means = []
            for window in WINDOWS:
                field = f"idc_{str(window).replace('.', 'p')}s"
                means.append(float(np.mean([row[field] for row in group])))
            axis.plot(WINDOWS, means, marker="o", linewidth=2, color=colors[pattern], label=pattern.replace("_", " ").title())
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(f"Target SCV {target:g}")
        axis.set_xlabel("Counting window T (s)")
        axis.set_ylabel("Index of dispersion for counts")
        axis.grid(alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("P6B-A0: multi-timescale arrival dispersion", y=1.02)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p6b_a0_idc_curves.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2-root", type=Path, required=True)
    parser.add_argument("--p6-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    descriptors, runs = build_tables(args.p2_root, args.p6_root)
    candidates = [
        "lag1_gap_correlation", "integrated_gap_correlation",
        "short_gap_run_mean", "short_gap_run_max",
        *[f"idc_{str(window).replace('.', 'p')}s" for window in WINDOWS],
    ]
    cv = loso_cv(runs, candidates)
    assoc = associations(runs, candidates)
    write_rows(args.output_dir / "trace_descriptors.csv", descriptors)
    write_rows(args.output_dir / "run_backlog_metrics.csv", runs)
    write_rows(args.output_dir / "descriptor_loso_cv.csv", cv)
    write_rows(args.output_dir / "descriptor_associations.csv", assoc)
    plot_idc(descriptors, args.figure_dir)
    print(f"analyzed {len(descriptors)} traces and {len(runs)} run/action rows")


if __name__ == "__main__":
    main()
