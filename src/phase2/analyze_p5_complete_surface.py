#!/usr/bin/env python3
"""Create comprehensive all-action P5-C tables and figures from frozen summaries."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


TARGETS = (0.0, 1.0, 4.0)
ACTIONS = tuple(range(6))
PRIMARY = (
    "e2e_ms_p50",
    "e2e_ms_p95",
    "external_ttft_ms_p50",
    "external_ttft_ms_p95",
)
MECHANISM = ("decoder_wait_ms_p50", "decoder_wait_ms_p95")
LABELS = {
    "e2e_ms_p50": "E2E p50",
    "e2e_ms_p95": "E2E p95",
    "external_ttft_ms_p50": "TTFT p50",
    "external_ttft_ms_p95": "TTFT p95",
    "decoder_wait_ms_p50": "Decoder wait p50",
    "decoder_wait_ms_p95": "Decoder wait p95",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_matrix(rows: list[dict[str, str]]) -> None:
    keys = {(float(row["target_scv"]), int(row["seed"]), int(row["npu_tiles"])) for row in rows}
    expected = {(target, seed, action) for target in TARGETS for seed in (101, 202, 303) for action in ACTIONS}
    if keys != expected or len(rows) != 54:
        raise ValueError("P5 surface must contain exactly 54 unique target/seed/action rows")


def latency_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    validate_matrix(rows)
    best = {}
    for target in TARGETS:
        for seed in (101, 202, 303):
            group = [row for row in rows if float(row["target_scv"]) == target and int(row["seed"]) == seed]
            for metric in PRIMARY:
                best[(target, seed, metric)] = min(float(row[metric]) for row in group)
    output = []
    for target in TARGETS:
        for action in ACTIONS:
            group = [row for row in rows if float(row["target_scv"]) == target and int(row["npu_tiles"]) == action]
            record: dict[str, object] = {"target_scv": target, "npu_tiles": action, "n_seeds": len(group)}
            for metric in PRIMARY + MECHANISM + ("vision_total_ms_p50", "vision_total_ms_p95"):
                values = [float(row[metric]) for row in group]
                record[f"{metric}_mean"] = statistics.mean(values)
                record[f"{metric}_min"] = min(values)
                record[f"{metric}_max"] = max(values)
            for metric in PRIMARY:
                regrets = [
                    100 * (float(row[metric]) - best[(target, int(row["seed"]), metric)])
                    / best[(target, int(row["seed"]), metric)]
                    for row in group
                ]
                record[f"{metric}_regret_pct_mean"] = statistics.mean(regrets)
                record[f"{metric}_regret_pct_max"] = max(regrets)
            output.append(record)
    return output


def demand_summary(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    keys = {(float(row["target_scv"]), int(row["seed"]), int(row["npu_tiles"])) for row in rows}
    expected = {(target, seed, action) for target in TARGETS for seed in (101, 202, 303) for action in ACTIONS}
    if keys != expected or len(rows) != 54:
        raise ValueError("paired demand table must contain 54 unique rows")
    output = []
    for target in TARGETS:
        for action in ACTIONS:
            group = [row for row in rows if float(row["target_scv"]) == target and int(row["npu_tiles"]) == action]
            record: dict[str, object] = {"target_scv": target, "npu_tiles": action, "n_seeds": len(group)}
            for metric in PRIMARY + MECHANISM:
                for demand in ("p5", "p2"):
                    record[f"{demand}_{metric}_mean"] = statistics.mean(float(row[f"{demand}_{metric}"]) for row in group)
                deltas = [float(row[f"p5_minus_p2_{metric}"]) for row in group]
                record[f"p5_minus_p2_{metric}_mean"] = statistics.mean(deltas)
                record[f"p5_minus_p2_{metric}_min"] = min(deltas)
                record[f"p5_minus_p2_{metric}_max"] = max(deltas)
            output.append(record)
    return output


def matrix(rows: list[dict[str, object]], field: str) -> np.ndarray:
    return np.array([
        [float(next(row[field] for row in rows if row["target_scv"] == target and row["npu_tiles"] == action)) for action in ACTIONS]
        for target in TARGETS
    ])


def annotated_heatmap(axis, values: np.ndarray, title: str, label: str, cmap="viridis", norm=None, fmt=".0f") -> None:
    image = axis.imshow(values, aspect="auto", cmap=cmap, norm=norm)
    axis.set_title(title)
    axis.set_xticks(range(len(ACTIONS)), ACTIONS)
    axis.set_yticks(range(len(TARGETS)), [f"{target:g}" for target in TARGETS])
    axis.set_xlabel("NPU vision tiles k (of 5)")
    axis.set_ylabel("Target SCV")
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            red, green, blue, _ = image.cmap(image.norm(values[row, column]))
            luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
            color = "black" if luminance > 0.55 else "white"
            value = values[row, column]
            annotation = "0" if fmt.startswith("+") and abs(value) < 0.5 else format(value, fmt)
            axis.text(column, row, annotation, ha="center", va="center", fontsize=7, color=color)
    plt.colorbar(image, ax=axis, shrink=0.78, label=label)


def plot_latency(summary: list[dict[str, object]], output: Path) -> None:
    figure, axes = plt.subplots(2, 4, figsize=(16, 7.2), constrained_layout=True)
    for column, metric in enumerate(PRIMARY):
        annotated_heatmap(
            axes[0, column], matrix(summary, f"{metric}_mean"),
            f"{LABELS[metric]}: 2-token latency", "milliseconds", fmt=".0f",
        )
        annotated_heatmap(
            axes[1, column], matrix(summary, f"{metric}_regret_pct_mean"),
            f"{LABELS[metric]}: mean regret", "percent above per-seed best", cmap="magma", fmt=".1f",
        )
    figure.suptitle("P5-C complete six-action latency and regret surface", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def plot_demand(summary: list[dict[str, object]], output: Path) -> None:
    fields = ("e2e_ms_p50", "e2e_ms_p95", "decoder_wait_ms_p50", "decoder_wait_ms_p95")
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 6.7), constrained_layout=True)
    for axis, metric in zip(axes.flat, fields):
        values = matrix(summary, f"p5_minus_p2_{metric}_mean")
        bound = max(abs(float(values.min())), abs(float(values.max())), 1e-9)
        norm = TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound)
        annotated_heatmap(
            axis, values, f"{LABELS[metric]} change", "P5 minus P2 (ms)",
            cmap="RdBu_r", norm=norm, fmt="+.0f",
        )
    figure.suptitle("Effect of reducing decoder demand from 32 to 2 tokens", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    latency = latency_summary(read_csv(args.surface))
    demand = demand_summary(read_csv(args.paired))
    write_csv(args.table_dir / "all_k_latency_summary.csv", latency)
    write_csv(args.table_dir / "all_k_demand_effect_summary.csv", demand)
    plot_latency(latency, args.figure_dir / "p5_complete_all_k_latency")
    plot_demand(demand, args.figure_dir / "p5_complete_all_k_demand_mechanism")
    metadata = {"surface_rows": 54, "summary_cells": 18, "targets": TARGETS, "actions": ACTIONS, "seed_unit": [101, 202, 303]}
    (args.table_dir / "all_k_analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
