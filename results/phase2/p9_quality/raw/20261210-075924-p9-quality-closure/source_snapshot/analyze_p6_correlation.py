"""Analyze P6 correlated gap orderings against matched P2 renewal controls."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PATTERNS = ("RENEWAL", "SHORT_CORR", "LONG_CORR")
K_VALUES = (0, 2, 4, 5)
TARGETS = (1.0, 4.0)
PRIMARY = (
    "e2e_ms_p50", "e2e_ms_p95",
    "external_ttft_ms_p50", "external_ttft_ms_p95",
)
MECHANISM = (
    "decoder_wait_ms_p50", "decoder_wait_ms_p95",
    "vision_total_ms_p50", "vision_total_ms_p95",
    "gpu_tile_queue_wait_ms_p50", "gpu_tile_queue_wait_ms_p95",
    "npu_tile_queue_wait_ms_p50", "npu_tile_queue_wait_ms_p95",
    "language_gpu_vision_overlap_ms_p50", "language_gpu_vision_overlap_ms_p95",
    "completion_s_max",
)
METRICS = PRIMARY + MECHANISM


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({field for row in rows for field in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def available_values(rows: Iterable[dict[str, Any]], field: str) -> list[float]:
    return [float(row[field]) for row in rows if row.get(field, "") not in ("", None)]


def combined_rows(p6_root: Path, p2_root: Path) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for row in read_rows(p6_root / "summary.csv"):
        if float(row["target_scv"]) in TARGETS and int(row["npu_tiles"]) in K_VALUES:
            output.append(dict(row, source_root=str(p6_root)))
    for row in read_rows(p2_root / "summary.csv"):
        if float(row["target_scv"]) in TARGETS and int(row["npu_tiles"]) in K_VALUES:
            output.append(dict(row, pattern="RENEWAL", rho="0", source_root=str(p2_root)))
    expected = len(TARGETS) * len(PATTERNS) * len(K_VALUES) * 3
    if len(output) != expected:
        raise ValueError(f"expected {expected} logical matrix rows, found {len(output)}")
    return output


def surface(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for pattern in PATTERNS:
            for k in K_VALUES:
                group = [row for row in rows if float(row["target_scv"]) == target and row["pattern"] == pattern and int(row["npu_tiles"]) == k]
                item: dict[str, Any] = {
                    "target_scv": target, "pattern": pattern, "npu_tiles": k,
                    "seed_count": len(group),
                }
                for metric in METRICS:
                    values = available_values(group, metric)
                    item[f"{metric}_mean"] = float(np.mean(values)) if values else ""
                    item[f"{metric}_min"] = float(np.min(values)) if values else ""
                    item[f"{metric}_max"] = float(np.max(values)) if values else ""
                output.append(item)
    return output


def paired_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = {
        (float(row["target_scv"]), int(row["seed"]), row["pattern"], int(row["npu_tiles"])): row
        for row in rows
    }
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            for k in K_VALUES:
                for left, right in (
                    ("SHORT_CORR", "RENEWAL"),
                    ("LONG_CORR", "SHORT_CORR"),
                    ("LONG_CORR", "RENEWAL"),
                ):
                    a = indexed[(target, seed, left, k)]
                    b = indexed[(target, seed, right, k)]
                    item: dict[str, Any] = {
                        "target_scv": target, "seed": seed, "npu_tiles": k,
                        "contrast": f"{left}_minus_{right}",
                    }
                    for metric in METRICS:
                        if a.get(metric, "") not in ("", None) and b.get(metric, "") not in ("", None):
                            item[f"delta_{metric}"] = float(a[metric]) - float(b[metric])
                    output.append(item)
    return output


def best_actions(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for pattern in PATTERNS:
            for metric in PRIMARY:
                group = [row for row in aggregate if float(row["target_scv"]) == target and row["pattern"] == pattern]
                best = min(group, key=lambda row: (float(row[f"{metric}_mean"]), int(row["npu_tiles"])))
                output.append({
                    "level": "three_seed_mean", "target_scv": target,
                    "pattern": pattern, "seed": "ALL", "metric": metric,
                    "best_k": int(best["npu_tiles"]),
                    "best_value_ms": float(best[f"{metric}_mean"]),
                })
                for seed in (101, 202, 303):
                    seed_rows = [row for row in rows if float(row["target_scv"]) == target and row["pattern"] == pattern and int(row["seed"]) == seed]
                    seed_best = min(seed_rows, key=lambda row: (float(row[metric]), int(row["npu_tiles"])))
                    output.append({
                        "level": "single_seed", "target_scv": target,
                        "pattern": pattern, "seed": seed, "metric": metric,
                        "best_k": int(seed_best["npu_tiles"]),
                        "best_value_ms": float(seed_best[metric]),
                    })
    return output


def semantic_checks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    indexed = {
        (float(row["target_scv"]), int(row["seed"]), row["pattern"], int(row["npu_tiles"])): row
        for row in rows
    }
    cache: dict[Path, list[dict[str, str]]] = {}

    def requests(row: dict[str, Any]) -> list[dict[str, str]]:
        path = Path(row["source_root"]) / row["attempt_path"] / "results.csv"
        if path not in cache:
            cache[path] = read_rows(path)
        return cache[path]

    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            for k in K_VALUES:
                for left, right in (
                    ("SHORT_CORR", "RENEWAL"),
                    ("LONG_CORR", "SHORT_CORR"),
                    ("LONG_CORR", "RENEWAL"),
                ):
                    a = requests(indexed[(target, seed, left, k)])
                    b = requests(indexed[(target, seed, right, k)])
                    if [row["request_id"] for row in a] != [row["request_id"] for row in b]:
                        raise ValueError("request IDs differ across patterns")
                    if [row["frame_id"] for row in a] != [row["frame_id"] for row in b]:
                        raise ValueError("frame order differs across patterns")
                    output.append({
                        "target_scv": target, "seed": seed, "npu_tiles": k,
                        "contrast": f"{left}_vs_{right}", "request_count": len(a),
                        "exact_caption_fraction": float(np.mean([x["caption"] == y["caption"] for x, y in zip(a, b)])),
                        "token_delta_mean": float(np.mean([int(x["output_tokens"]) - int(y["output_tokens"]) for x, y in zip(a, b)])),
                        "token_delta_max_abs": max(abs(int(x["output_tokens"]) - int(y["output_tokens"])) for x, y in zip(a, b)),
                    })
    return output


def mean_metric(aggregate: list[dict[str, Any]], target: float, pattern: str, k: int, metric: str) -> float:
    row = next(row for row in aggregate if float(row["target_scv"]) == target and row["pattern"] == pattern and int(row["npu_tiles"]) == k)
    return float(row[f"{metric}_mean"])


def plot_latency(aggregate: list[dict[str, Any]], figure_dir: Path) -> None:
    colors = {"RENEWAL": "#202020", "SHORT_CORR": "#0072b2", "LONG_CORR": "#d55e00"}
    labels = (("external_ttft_ms_p50", "External TTFT p50 (ms)"), ("external_ttft_ms_p95", "External TTFT p95 (ms)"))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True)
    for col, target in enumerate(TARGETS):
        for row_index, (metric, label) in enumerate(labels):
            axis = axes[row_index, col]
            for pattern in PATTERNS:
                values = [mean_metric(aggregate, target, pattern, k, metric) for k in K_VALUES]
                axis.plot(K_VALUES, values, marker="o", linewidth=2, color=colors[pattern], label=pattern.replace("_", " ").title())
            axis.set_title(f"Target SCV {target:g}")
            axis.set_ylabel(label)
            axis.set_yscale("log")
            axis.grid(alpha=0.25)
    for axis in axes[-1]:
        axis.set_xlabel("NPU tiles out of 5")
        axis.set_xticks(K_VALUES)
    handles, labels_out = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("P6: identical gap distribution, different temporal correlation", y=0.995)
    fig.legend(handles, labels_out, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p6_correlation_latency.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mechanism(aggregate: list[dict[str, Any]], figure_dir: Path) -> None:
    colors = {"RENEWAL": "#202020", "SHORT_CORR": "#0072b2", "LONG_CORR": "#d55e00"}
    labels = (("decoder_wait_ms_p50", "Decoder wait p50 (ms)"), ("vision_total_ms_p95", "Arrival-to-vision-end p95 (ms)"))
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True)
    for col, target in enumerate(TARGETS):
        for row_index, (metric, label) in enumerate(labels):
            axis = axes[row_index, col]
            for pattern in PATTERNS:
                values = [mean_metric(aggregate, target, pattern, k, metric) for k in K_VALUES]
                axis.plot(K_VALUES, values, marker="o", linewidth=2, color=colors[pattern], label=pattern.replace("_", " ").title())
            axis.set_title(f"Target SCV {target:g}")
            axis.set_ylabel(label)
            axis.set_yscale("symlog", linthresh=1.0)
            axis.grid(alpha=0.25)
    for axis in axes[-1]:
        axis.set_xlabel("NPU tiles out of 5")
        axis.set_xticks(K_VALUES)
    handles, labels_out = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("P6 mechanism: persistence extends backlog and moves the bottleneck", y=0.995)
    fig.legend(handles, labels_out, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p6_correlation_mechanism.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_timeline(rows: list[dict[str, Any]], figure_dir: Path) -> None:
    """Show the representative sustained-backlog effect without pooling requests."""

    colors = {"SHORT_CORR": "#0072b2", "LONG_CORR": "#d55e00"}
    selected = {
        (row["pattern"], int(row["npu_tiles"])): row
        for row in rows
        if float(row["target_scv"]) == 4.0
        and int(row["seed"]) == 202
        and row["pattern"] in colors
        and int(row["npu_tiles"]) in (0, 4)
    }
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 6.8), sharex=True)
    for col, k in enumerate((0, 4)):
        for pattern in colors:
            row = selected[(pattern, k)]
            requests = read_rows(Path(row["source_root"]) / row["attempt_path"] / "results.csv")
            x = [int(item["request_id"]) for item in requests]
            axes[0, col].plot(
                x, [float(item["external_ttft_ms"]) for item in requests],
                color=colors[pattern], linewidth=1.3, alpha=0.9,
                label=pattern.replace("_", " ").title(),
            )
            axes[1, col].plot(
                x, [int(item["decoder_requests_outstanding_at_arrival"]) for item in requests],
                color=colors[pattern], linewidth=1.3, alpha=0.9,
                label=pattern.replace("_", " ").title(),
            )
        axes[0, col].set_title(f"SCV 4, seed 202, k_NPU={k}")
        axes[0, col].set_ylabel("External TTFT (ms)")
        axes[0, col].set_yscale("log")
        axes[1, col].set_ylabel("Decoder requests outstanding")
        axes[1, col].set_xlabel("Request position")
        for axis in axes[:, col]:
            axis.grid(alpha=0.25)
    handles, labels_out = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("P6 representative trace: persistence creates sustained backlog", y=0.995)
    fig.legend(handles, labels_out, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p6_correlation_timeline.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p6-root", type=Path, required=True)
    parser.add_argument("--p2-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = combined_rows(args.p6_root, args.p2_root)
    aggregate = surface(rows)
    effects = paired_effects(rows)
    best = best_actions(rows, aggregate)
    semantics = semantic_checks(rows)
    write_rows(args.output_dir / "pattern_surface.csv", aggregate)
    write_rows(args.output_dir / "paired_pattern_effects.csv", effects)
    write_rows(args.output_dir / "best_actions.csv", best)
    write_rows(args.output_dir / "semantic_checks.csv", semantics)
    plot_latency(aggregate, args.figure_dir)
    plot_mechanism(aggregate, args.figure_dir)
    plot_timeline(rows, args.figure_dir)
    print(f"analyzed {len(rows)} logical rows; {len(semantics)} semantic checks")


if __name__ == "__main__":
    main()
