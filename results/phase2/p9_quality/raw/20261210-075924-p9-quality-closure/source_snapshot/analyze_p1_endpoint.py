#!/usr/bin/env python3
"""Analyze the validated P1-B GPU/NPU endpoint spectrum.

The input is a complete run root produced by ``run_p1_endpoint_matrix.sh``.
All inferential units in the generated tables are paired trace runs; request
and tile rows are used only for mechanism and semantic-consistency diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGETS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
PRIMARY = (
    "e2e_ms_p50",
    "e2e_ms_p95",
    "external_ttft_ms_p50",
    "external_ttft_ms_p95",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean_range(values: Iterable[float]) -> dict[str, float]:
    materialized = [float(value) for value in values]
    if not materialized:
        raise ValueError("mean_range requires at least one value")
    return {
        "mean": statistics.mean(materialized),
        "min": min(materialized),
        "max": max(materialized),
    }


def average_ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + stop - 1) / 2.0 + 1.0
        for position in range(start, stop):
            ranks[order[position]] = rank
        start = stop
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Spearman inputs must have equal length >= 2")
    xr = np.asarray(average_ranks(x), dtype=np.float64)
    yr = np.asarray(average_ranks(y), dtype=np.float64)
    if np.all(xr == xr[0]) or np.all(yr == yr[0]):
        raise ValueError("Spearman correlation is undefined for a constant input")
    return float(np.corrcoef(xr, yr)[0, 1])


def config_path(run_root: Path, summary_row: dict[str, str]) -> Path:
    return run_root / summary_row["attempt_path"]


def paired_rows(pairs: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for pair in sorted(pairs, key=lambda row: (float(row["target_scv"]), int(row["seed"]))):
        output: dict[str, object] = {
            "target_scv": float(pair["target_scv"]),
            "realized_scv": float(pair["realized_scv"]),
            "seed": int(pair["seed"]),
            "trace_hash": pair["trace_hash"],
            "gpu_config_id": pair["gpu_config_id"],
            "npu_config_id": pair["npu_config_id"],
        }
        for metric in PRIMARY:
            output[f"gpu_{metric}"] = float(pair[f"gpu_{metric}"])
            output[f"npu_{metric}"] = float(pair[f"npu_{metric}"])
            output[f"npu_minus_gpu_{metric}"] = float(pair[f"npu_minus_gpu_{metric}"])
        rows.append(output)
    return rows


def target_delta_summary(paired: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        group = [row for row in paired if float(row["target_scv"]) == target]
        output: dict[str, object] = {
            "target_scv": target,
            "n_pairs": len(group),
            "realized_scv_mean": statistics.mean(float(row["realized_scv"]) for row in group),
            "realized_scv_min": min(float(row["realized_scv"]) for row in group),
            "realized_scv_max": max(float(row["realized_scv"]) for row in group),
        }
        for metric in PRIMARY:
            values = [float(row[f"npu_minus_gpu_{metric}"]) for row in group]
            stats = mean_range(values)
            output[f"npu_minus_gpu_{metric}_mean"] = stats["mean"]
            output[f"npu_minus_gpu_{metric}_min"] = stats["min"]
            output[f"npu_minus_gpu_{metric}_max"] = stats["max"]
            output[f"npu_wins_{metric}"] = sum(value < 0 for value in values)
        rows.append(output)
    return rows


def run_mechanism_rows(summary: list[dict[str, str]]) -> list[dict[str, object]]:
    fields = (
        "e2e_ms_p50",
        "e2e_ms_p95",
        "external_ttft_ms_p50",
        "external_ttft_ms_p95",
        "vision_total_ms_p50",
        "vision_total_ms_p95",
        "vision_wait_ms_p50",
        "vision_wait_ms_p95",
        "decoder_wait_ms_p50",
        "decoder_wait_ms_p95",
        "language_gpu_vision_overlap_ms_mean",
        "tile_service_ms_mean",
        "output_tokens_mean",
        "arrival_lag_ms_max",
    )
    rows: list[dict[str, object]] = []
    for row in sorted(summary, key=lambda item: (float(item["target_scv"]), item["device"], int(item["seed"]))):
        output: dict[str, object] = {
            "target_scv": float(row["target_scv"]),
            "realized_scv": float(row["realized_scv"]),
            "seed": int(row["seed"]),
            "device": row["device"],
            "config_id": row["config_id"],
            "drain_after_last_arrival_ms": (float(row["completion_s_max"]) - 119.0) * 1000.0,
        }
        output.update({field: float(row[field]) for field in fields})
        rows.append(output)
    return rows


def mechanism_target_summary(run_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    fields = (
        "vision_total_ms_p50",
        "vision_total_ms_p95",
        "vision_wait_ms_p50",
        "vision_wait_ms_p95",
        "decoder_wait_ms_p50",
        "decoder_wait_ms_p95",
        "language_gpu_vision_overlap_ms_mean",
        "tile_service_ms_mean",
        "drain_after_last_arrival_ms",
        "output_tokens_mean",
        "arrival_lag_ms_max",
    )
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        for device in ("GPU", "NPU"):
            group = [row for row in run_rows if row["target_scv"] == target and row["device"] == device]
            output: dict[str, object] = {"target_scv": target, "device": device, "n_runs": len(group)}
            for field in fields:
                output[f"{field}_mean_across_runs"] = statistics.mean(float(row[field]) for row in group)
            rows.append(output)
    return rows


def tile_conditioning_rows(run_root: Path, summary: list[dict[str, str]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for run in summary:
        if run["device"] != "GPU":
            continue
        path = config_path(run_root, run)
        tiles = read_csv(path / "tiles.csv")
        requests = read_csv(path / "results.csv")
        overlap = [row for row in tiles if float(row["language_overlap_ms"]) > 0.0]
        no_overlap = [row for row in tiles if float(row["language_overlap_ms"]) == 0.0]
        rows.append({
            "target_scv": float(run["target_scv"]),
            "realized_scv": float(run["realized_scv"]),
            "seed": int(run["seed"]),
            "config_id": run["config_id"],
            "overlap_tile_fraction": len(overlap) / len(tiles),
            "overlap_request_fraction": sum(float(row["language_gpu_vision_overlap_ms"]) > 0.0 for row in requests) / len(requests),
            "service_ms_no_language_overlap": statistics.mean(float(row["service_ms"]) for row in no_overlap),
            "service_ms_with_language_overlap": statistics.mean(float(row["service_ms"]) for row in overlap) if overlap else "",
            "decoder_outstanding_at_arrival_mean": statistics.mean(int(row["decoder_requests_outstanding_at_arrival"]) for row in requests),
            "gpu_tiles_outstanding_at_arrival_mean": statistics.mean(int(row["gpu_tiles_outstanding_at_arrival"]) for row in requests),
        })
    return sorted(rows, key=lambda row: (float(row["target_scv"]), int(row["seed"])))


def tile_target_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output_rows: list[dict[str, object]] = []
    for target in TARGETS:
        group = [row for row in rows if row["target_scv"] == target]
        overlap_service = [float(row["service_ms_with_language_overlap"]) for row in group if row["service_ms_with_language_overlap"] != ""]
        no_overlap_service = [float(row["service_ms_no_language_overlap"]) for row in group]
        output_rows.append({
            "target_scv": target,
            "n_runs": len(group),
            "overlap_tile_fraction_mean": statistics.mean(float(row["overlap_tile_fraction"]) for row in group),
            "overlap_request_fraction_mean": statistics.mean(float(row["overlap_request_fraction"]) for row in group),
            "service_ms_no_language_overlap_mean_across_runs": statistics.mean(no_overlap_service),
            "service_ms_with_language_overlap_mean_across_runs": statistics.mean(overlap_service) if overlap_service else "",
            "conditional_service_delta_ms": statistics.mean(overlap_service) - statistics.mean(no_overlap_service) if overlap_service else "",
            "decoder_outstanding_at_arrival_mean_across_runs": statistics.mean(float(row["decoder_outstanding_at_arrival_mean"]) for row in group),
            "gpu_tiles_outstanding_at_arrival_mean_across_runs": statistics.mean(float(row["gpu_tiles_outstanding_at_arrival_mean"]) for row in group),
        })
    return output_rows


def semantic_rows(run_root: Path, pairs: list[dict[str, str]], summary: list[dict[str, str]]) -> list[dict[str, object]]:
    by_config = {row["config_id"]: row for row in summary}
    rows: list[dict[str, object]] = []
    for pair in pairs:
        gpu = read_csv(config_path(run_root, by_config[pair["gpu_config_id"]]) / "results.csv")
        npu = read_csv(config_path(run_root, by_config[pair["npu_config_id"]]) / "results.csv")
        if [row["request_id"] for row in gpu] != [row["request_id"] for row in npu]:
            raise ValueError("paired request identity drift")
        rows.append({
            "target_scv": float(pair["target_scv"]),
            "realized_scv": float(pair["realized_scv"]),
            "seed": int(pair["seed"]),
            "mean_npu_minus_gpu_output_tokens": statistics.mean(int(n["output_tokens"]) - int(g["output_tokens"]) for g, n in zip(gpu, npu)),
            "exact_caption_agreement_fraction": sum(g["caption"] == n["caption"] for g, n in zip(gpu, npu)) / len(gpu),
        })
    return sorted(rows, key=lambda row: (float(row["target_scv"]), int(row["seed"])))


def plot_latency(paired: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.1), constrained_layout=True)
    styles = {"GPU": ("o", "C0"), "NPU": ("s", "C1")}
    for axis, metric, title in zip(axes, ("e2e_ms_p50", "e2e_ms_p95"), ("Median (p50)", "Tail (p95)")):
        for device, (marker, color) in styles.items():
            prefix = device.lower()
            for seed in (101, 202, 303):
                group = [row for row in paired if row["seed"] == seed]
                axis.plot(
                    [float(row["realized_scv"]) for row in group],
                    [float(row[f"{prefix}_{metric}"]) for row in group],
                    marker=marker, color=color, alpha=0.28, linewidth=0.9, markersize=4,
                )
            means = []
            xs = []
            for target in TARGETS:
                group = [row for row in paired if row["target_scv"] == target]
                xs.append(statistics.mean(float(row["realized_scv"]) for row in group))
                means.append(statistics.mean(float(row[f"{prefix}_{metric}"]) for row in group))
            axis.plot(xs, means, marker=marker, color=color, linewidth=2.3, markersize=7, label=f"{device} vision mean")
        axis.set_title(title)
        axis.set_xlabel("Realized arrival SCV")
        axis.set_ylabel("End-to-end latency (ms)")
        axis.grid(alpha=0.22)
        axis.legend(frameon=False)
    fig.suptitle("P1-B: endpoint placement reverses as arrival variability rises", fontweight="semibold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_mechanism(run_rows: list[dict[str, object]], tile_summary: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.8), constrained_layout=True)
    positions = np.arange(len(TARGETS))
    for device, color in (("GPU", "C0"), ("NPU", "C1")):
        values = []
        for target in TARGETS:
            group = [row for row in run_rows if row["target_scv"] == target and row["device"] == device]
            values.append(statistics.mean(float(row["decoder_wait_ms_p95"]) for row in group))
        axes[0].plot(positions, values, marker="o", color=color, linewidth=2, label=device)
    axes[0].set_yscale("log")
    axes[0].set_title("Language-queue tail")
    axes[0].set_ylabel("Decoder wait p95 (ms, log)")
    axes[0].legend(frameon=False)

    axes[1].plot(positions, [100 * float(row["overlap_tile_fraction_mean"]) for row in tile_summary], marker="o", color="C0", linewidth=2)
    axes[1].set_title("GPU vision exposed to language")
    axes[1].set_ylabel("GPU tiles overlapping language (%)")
    axes[1].set_ylim(-3, 100)

    no_overlap = [float(row["service_ms_no_language_overlap_mean_across_runs"]) for row in tile_summary]
    overlap = [float(row["service_ms_with_language_overlap_mean_across_runs"]) if row["service_ms_with_language_overlap_mean_across_runs"] != "" else np.nan for row in tile_summary]
    axes[2].plot(positions, no_overlap, marker="o", linewidth=2, label="No overlap")
    axes[2].plot(positions, overlap, marker="s", linewidth=2, label="With overlap")
    axes[2].set_title("Conditional GPU tile service")
    axes[2].set_ylabel("Mean service per tile (ms)")
    axes[2].legend(frameon=False)

    for axis in axes:
        axis.set_xlabel("Target arrival SCV")
        axis.set_xticks(positions, ["0", "0.25", "0.5", "1", "2", "4"])
        axis.grid(alpha=0.22)
    fig.suptitle("P1-B mechanism: burstiness creates GPU interference and decoder backlog", fontweight="semibold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()

    validation = json.loads((args.run_root / "matrix_validation.json").read_text())
    if not validation.get("valid") or validation.get("valid_configurations") != 36 or validation.get("valid_pairs") != 18:
        raise SystemExit("P1-B matrix must be valid with 36 configurations and 18 pairs")
    pairs = read_csv(args.run_root / "pairs.csv")
    summary = read_csv(args.run_root / "summary.csv")
    if len(pairs) != 18 or len(summary) != 36:
        raise SystemExit("unexpected P1-B aggregate row counts")

    paired = paired_rows(pairs)
    deltas = target_delta_summary(paired)
    run_rows = run_mechanism_rows(summary)
    mechanism = mechanism_target_summary(run_rows)
    tile_runs = tile_conditioning_rows(args.run_root, summary)
    tile_targets = tile_target_summary(tile_runs)
    semantics = semantic_rows(args.run_root, pairs, summary)

    write_csv(args.table_dir / "paired_deltas.csv", paired)
    write_csv(args.table_dir / "target_delta_summary.csv", deltas)
    write_csv(args.table_dir / "run_mechanism.csv", run_rows)
    write_csv(args.table_dir / "mechanism_target_summary.csv", mechanism)
    write_csv(args.table_dir / "gpu_tile_conditioning_runs.csv", tile_runs)
    write_csv(args.table_dir / "gpu_tile_conditioning_targets.csv", tile_targets)
    write_csv(args.table_dir / "semantic_consistency.csv", semantics)

    correlations = {
        metric: spearman(
            [float(row["realized_scv"]) for row in paired],
            [float(row[f"npu_minus_gpu_{metric}"]) for row in paired],
        )
        for metric in PRIMARY
    }
    (args.table_dir / "spearman_correlations.json").write_text(json.dumps(correlations, indent=2, sort_keys=True) + "\n")

    plot_latency(paired, args.figure_dir / "p1_endpoint_latency_spectrum")
    plot_mechanism(run_rows, tile_targets, args.figure_dir / "p1_endpoint_mechanism")
    print(json.dumps({"pairs": len(paired), "runs": len(run_rows), "correlations": correlations}, sort_keys=True))


if __name__ == "__main__":
    main()
