"""Analyze P4 serial-order controls against the paired P2 parallel surface."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    "e2e_ms_p50",
    "e2e_ms_p95",
    "external_ttft_ms_p50",
    "external_ttft_ms_p95",
    "vision_total_ms_p50",
    "vision_total_ms_p95",
    "vision_wait_ms_p50",
    "vision_wait_ms_p95",
    "vision_makespan_ms_p50",
    "vision_makespan_ms_p95",
    "decoder_wait_ms_p50",
    "decoder_wait_ms_p95",
    "language_gpu_vision_overlap_ms_p50",
    "language_gpu_vision_overlap_ms_p95",
)
PRIMARY = METRICS[:4]
ORDERS = ("GPU_FIRST", "NPU_FIRST")
TARGETS = (0.0, 1.0, 4.0)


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


def key(row: dict[str, str]) -> tuple[int, float, int]:
    return int(row["seed"]), float(row["target_scv"]), int(row["npu_tiles"])


def mean(rows: Iterable[dict[str, Any]], field: str) -> float:
    return float(np.mean([float(row[field]) for row in rows]))


def grouped_means(
    rows: list[dict[str, Any]], fields: tuple[str, ...]
) -> list[dict[str, Any]]:
    groups: dict[tuple[float, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(
            float(row["target_scv"]), int(row["npu_tiles"]), str(row["serial_order"])
        )].append(row)
    output = []
    for (target_scv, npu_tiles, serial_order), group in sorted(groups.items()):
        item: dict[str, Any] = {
            "target_scv": target_scv,
            "npu_tiles": npu_tiles,
            "serial_order": serial_order,
            "seed_count": len(group),
        }
        for field in fields:
            values = np.asarray([float(row[field]) for row in group])
            item[f"{field}_mean"] = float(values.mean())
            item[f"{field}_min"] = float(values.min())
            item[f"{field}_max"] = float(values.max())
        output.append(item)
    return output


def selected_attempt(root: Path, summary_row: dict[str, str]) -> Path:
    return root / summary_row["attempt_path"]


def semantic_comparisons(
    p4_root: Path,
    p2_root: Path,
    p4_rows: list[dict[str, str]],
    p2_by_key: dict[tuple[int, float, int], dict[str, str]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    request_cache: dict[Path, list[dict[str, str]]] = {}

    def requests(path: Path) -> list[dict[str, str]]:
        if path not in request_cache:
            request_cache[path] = read_rows(path / "results.csv")
        return request_cache[path]

    p4_by_pair = {
        (int(row["seed"]), float(row["target_scv"]), int(row["npu_tiles"]), row["serial_order"]): row
        for row in p4_rows
    }
    for row in p4_rows:
        trace_key = key(row)
        serial = requests(selected_attempt(p4_root, row))
        parallel = requests(selected_attempt(p2_root, p2_by_key[trace_key]))
        if [item["request_id"] for item in serial] != [item["request_id"] for item in parallel]:
            raise ValueError(f"request IDs differ for {trace_key}/{row['serial_order']}")
        if [item["frame_id"] for item in serial] != [item["frame_id"] for item in parallel]:
            raise ValueError(f"frame order differs for {trace_key}/{row['serial_order']}")
        output.append({
            "seed": trace_key[0], "target_scv": trace_key[1],
            "npu_tiles": trace_key[2], "serial_order": row["serial_order"],
            "comparison": "serial_vs_parallel",
            "exact_caption_fraction": float(np.mean([
                left["caption"] == right["caption"]
                for left, right in zip(serial, parallel)
            ])),
            "serial_output_tokens_mean": float(np.mean([
                int(item["output_tokens"]) for item in serial
            ])),
            "reference_output_tokens_mean": float(np.mean([
                int(item["output_tokens"]) for item in parallel
            ])),
            "token_delta_mean": float(np.mean([
                int(left["output_tokens"]) - int(right["output_tokens"])
                for left, right in zip(serial, parallel)
            ])),
        })

    for seed, target_scv, npu_tiles in sorted({key(row) for row in p4_rows}):
        gpu_row = p4_by_pair[(seed, target_scv, npu_tiles, "GPU_FIRST")]
        npu_row = p4_by_pair[(seed, target_scv, npu_tiles, "NPU_FIRST")]
        gpu = requests(selected_attempt(p4_root, gpu_row))
        npu = requests(selected_attempt(p4_root, npu_row))
        output.append({
            "seed": seed, "target_scv": target_scv, "npu_tiles": npu_tiles,
            "serial_order": "NPU_FIRST_MINUS_GPU_FIRST",
            "comparison": "serial_order_pair",
            "exact_caption_fraction": float(np.mean([
                left["caption"] == right["caption"] for left, right in zip(npu, gpu)
            ])),
            "serial_output_tokens_mean": float(np.mean([
                int(item["output_tokens"]) for item in npu
            ])),
            "reference_output_tokens_mean": float(np.mean([
                int(item["output_tokens"]) for item in gpu
            ])),
            "token_delta_mean": float(np.mean([
                int(left["output_tokens"]) - int(right["output_tokens"])
                for left, right in zip(npu, gpu)
            ])),
        })
    return output


def plot_latency(
    p4_rows: list[dict[str, str]],
    p2_rows: list[dict[str, str]],
    figure_dir: Path,
) -> None:
    labels = (("e2e_ms_p50", "E2E p50 (ms)"), ("e2e_ms_p95", "E2E p95 (ms)"))
    colors = {"parallel": "#202020", "GPU_FIRST": "#d55e00", "NPU_FIRST": "#0072b2"}
    markers = {"parallel": "o", "GPU_FIRST": "s", "NPU_FIRST": "^"}
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.4), sharex=True)
    for column, target in enumerate(TARGETS):
        p2_target = [row for row in p2_rows if float(row["target_scv"]) == target]
        for row_index, (metric, label) in enumerate(labels):
            axis = axes[row_index, column]
            parallel_x = list(range(6))
            parallel_y = [
                mean([row for row in p2_target if int(row["npu_tiles"]) == k], metric)
                for k in parallel_x
            ]
            axis.plot(
                parallel_x, parallel_y, color=colors["parallel"], marker=markers["parallel"],
                linewidth=1.8, label="P2 parallel",
            )
            for order in ORDERS:
                selected = [
                    row for row in p4_rows
                    if float(row["target_scv"]) == target and row["serial_order"] == order
                ]
                xs = sorted({int(row["npu_tiles"]) for row in selected})
                ys = [mean([row for row in selected if int(row["npu_tiles"]) == k], metric) for k in xs]
                axis.plot(
                    xs, ys, color=colors[order], marker=markers[order],
                    linewidth=1.8, linestyle="--", label=order.replace("_", " ").title(),
                )
                for item in selected:
                    axis.scatter(
                        int(item["npu_tiles"]), float(item[metric]),
                        color=colors[order], alpha=0.24, s=18,
                    )
            axis.set_title(f"Target SCV {target:g}")
            axis.set_ylabel(label)
            axis.set_xticks(range(6))
            axis.grid(alpha=0.25)
    for axis in axes[-1]:
        axis.set_xlabel("NPU tiles out of 5")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("P4: parallel partial offload versus serial-order controls", y=0.995)
    fig.legend(
        handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
        ncol=3, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p4_serial_parallel_latency.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mechanism(
    p4_rows: list[dict[str, str]],
    p2_rows: list[dict[str, str]],
    figure_dir: Path,
) -> None:
    colors = {"parallel": "#202020", "GPU_FIRST": "#d55e00", "NPU_FIRST": "#0072b2"}
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.5), sharex=True)
    for column, k in enumerate((2, 4)):
        for row_index, (metric, label, log_scale) in enumerate((
            ("vision_total_ms_p50", "Arrival-to-vision-end p50 (ms)", False),
            ("decoder_wait_ms_p95", "Decoder wait p95 (ms)", True),
        )):
            axis = axes[row_index, column]
            parallel = [row for row in p2_rows if int(row["npu_tiles"]) == k and float(row["target_scv"]) in TARGETS]
            axis.plot(
                TARGETS, [mean([row for row in parallel if float(row["target_scv"]) == target], metric) for target in TARGETS],
                marker="o", linewidth=1.8, color=colors["parallel"], label="P2 parallel",
            )
            for order, marker in (("GPU_FIRST", "s"), ("NPU_FIRST", "^")):
                selected = [row for row in p4_rows if int(row["npu_tiles"]) == k and row["serial_order"] == order]
                axis.plot(
                    TARGETS, [mean([row for row in selected if float(row["target_scv"]) == target], metric) for target in TARGETS],
                    marker=marker, linestyle="--", linewidth=1.8,
                    color=colors[order], label=order.replace("_", " ").title(),
                )
            axis.set_title(f"k_NPU={k}")
            axis.set_ylabel(label)
            axis.grid(alpha=0.25)
            if log_scale:
                axis.set_yscale("symlog", linthresh=1.0)
    for axis in axes[-1]:
        axis.set_xlabel("Target arrival SCV")
        axis.set_xticks(TARGETS)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(
        "P4 mechanism: parallel vision speedup versus decoder-backlog relief",
        y=0.995,
    )
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965),
        ncol=3, frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p4_mechanism_decomposition.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def analyze(p4_root: Path, p2_root: Path, table_dir: Path, figure_dir: Path) -> dict[str, Any]:
    p4_rows = read_rows(p4_root / "summary.csv")
    p2_rows = read_rows(p2_root / "summary.csv")
    if len(p4_rows) != 42 or len(p2_rows) != 108:
        raise ValueError(f"unexpected summary sizes P4={len(p4_rows)} P2={len(p2_rows)}")
    p2_by_key = {key(row): row for row in p2_rows}
    if len(p2_by_key) != 108:
        raise ValueError("P2 keys are not unique")

    comparisons: list[dict[str, Any]] = []
    for serial in p4_rows:
        trace_key = key(serial)
        parallel = p2_by_key[trace_key]
        gpu = p2_by_key[(trace_key[0], trace_key[1], 0)]
        npu = p2_by_key[(trace_key[0], trace_key[1], 5)]
        row: dict[str, Any] = {
            "seed": trace_key[0], "target_scv": trace_key[1],
            "realized_scv": float(serial["realized_scv"]),
            "trace_hash": serial["trace_hash"], "npu_tiles": trace_key[2],
            "serial_order": serial["serial_order"],
            "serial_config_id": serial["config_id"],
            "parallel_config_id": parallel["config_id"],
            "serial_output_tokens_mean": float(serial["output_tokens_mean"]),
            "parallel_output_tokens_mean": float(parallel["output_tokens_mean"]),
        }
        for metric in METRICS:
            serial_value = float(serial[metric])
            parallel_value = float(parallel[metric])
            gpu_value = float(gpu[metric])
            npu_value = float(npu[metric])
            endpoint = min(gpu_value, npu_value)
            row[f"serial_{metric}"] = serial_value
            row[f"parallel_{metric}"] = parallel_value
            row[f"all_gpu_{metric}"] = gpu_value
            row[f"all_npu_{metric}"] = npu_value
            row[f"serial_minus_parallel_{metric}"] = serial_value - parallel_value
            row[f"serial_minus_gpu_{metric}"] = serial_value - gpu_value
            row[f"serial_minus_npu_{metric}"] = serial_value - npu_value
            row[f"serial_minus_better_endpoint_{metric}"] = serial_value - endpoint
        comparisons.append(row)

    order_effects: list[dict[str, Any]] = []
    by_order = {
        (int(row["seed"]), float(row["target_scv"]), int(row["npu_tiles"]), row["serial_order"]): row
        for row in p4_rows
    }
    for seed, target_scv, npu_tiles in sorted({key(row) for row in p4_rows}):
        gpu = by_order[(seed, target_scv, npu_tiles, "GPU_FIRST")]
        npu = by_order[(seed, target_scv, npu_tiles, "NPU_FIRST")]
        row: dict[str, Any] = {
            "seed": seed, "target_scv": target_scv,
            "realized_scv": float(gpu["realized_scv"]),
            "trace_hash": gpu["trace_hash"], "npu_tiles": npu_tiles,
        }
        for metric in METRICS:
            row[f"gpu_first_{metric}"] = float(gpu[metric])
            row[f"npu_first_{metric}"] = float(npu[metric])
            row[f"npu_minus_gpu_first_{metric}"] = float(npu[metric]) - float(gpu[metric])
        order_effects.append(row)

    semantic = semantic_comparisons(p4_root, p2_root, p4_rows, p2_by_key)
    numeric_comparison_fields = (
        "serial_output_tokens_mean", "parallel_output_tokens_mean",
        *tuple(
            f"{prefix}{metric}"
            for metric in METRICS
            for prefix in (
                "serial_", "parallel_", "all_gpu_", "all_npu_",
                "serial_minus_parallel_", "serial_minus_gpu_",
                "serial_minus_npu_", "serial_minus_better_endpoint_",
            )
        ),
    )
    target_means = grouped_means(comparisons, numeric_comparison_fields)
    table_dir.mkdir(parents=True, exist_ok=True)
    write_rows(table_dir / "run_comparisons.csv", comparisons)
    write_rows(table_dir / "target_means.csv", target_means)
    write_rows(table_dir / "order_effects.csv", order_effects)
    write_rows(table_dir / "semantic_consistency.csv", semantic)
    plot_latency(p4_rows, p2_rows, figure_dir)
    plot_mechanism(p4_rows, p2_rows, figure_dir)

    summary: dict[str, Any] = {"p4_runs": len(p4_rows), "paired_conditions": len(comparisons)}
    for metric in PRIMARY:
        deltas = np.asarray([float(row[f"serial_minus_parallel_{metric}"]) for row in comparisons])
        summary[f"serial_beats_parallel_{metric}"] = int(np.sum(deltas < 0))
        summary[f"serial_minus_parallel_{metric}_mean"] = float(deltas.mean())
    for metric in PRIMARY:
        deltas = np.asarray([float(row[f"npu_minus_gpu_first_{metric}"]) for row in order_effects])
        summary[f"npu_first_beats_gpu_first_{metric}"] = int(np.sum(deltas < 0))
        summary[f"npu_minus_gpu_first_{metric}_mean"] = float(deltas.mean())
    (table_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("p4_root", type=Path)
    parser.add_argument("--p2-root", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(args.p4_root, args.p2_root, args.table_dir, args.figure_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
