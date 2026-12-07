"""Analyze the P6B-M1 persistence response surface at seed/run level."""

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


RHO_VALUES = (0.20, 0.65, 0.78, 0.85)
TARGETS = (1.0, 4.0)
K_VALUES = (0, 2, 4, 5)
PRIMARY = (
    "e2e_ms_p50",
    "e2e_ms_p95",
    "external_ttft_ms_p50",
    "external_ttft_ms_p95",
)
MECHANISM = (
    "decoder_wait_ms_p50",
    "decoder_wait_ms_p95",
    "vision_total_ms_p50",
    "vision_total_ms_p95",
    "gpu_tile_queue_wait_ms_p50",
    "gpu_tile_queue_wait_ms_p95",
    "npu_tile_queue_wait_ms_p50",
    "npu_tile_queue_wait_ms_p95",
    "language_gpu_vision_overlap_ms_p50",
    "language_gpu_vision_overlap_ms_p95",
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


def average_ranks(values: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    index = 0
    while index < len(array):
        end = index + 1
        while end < len(array) and array[order[end]] == array[order[index]]:
            end += 1
        ranks[order[index:end]] = (index + end - 1) / 2 + 1
        index = end
    return ranks


def spearman(left: Iterable[float], right: Iterable[float]) -> float:
    x = average_ranks(left)
    y = average_ranks(right)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def selected_rows(run_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in read_rows(run_root / "summary.csv"):
        target = float(raw["target_scv"])
        rho = float(raw["rho"])
        k = int(raw["npu_tiles"])
        if target in TARGETS and rho in RHO_VALUES and k in K_VALUES:
            rows.append(dict(raw, target_scv=target, rho=rho, npu_tiles=k, seed=int(raw["seed"])))
    if len(rows) != 96:
        raise ValueError(f"expected 96 M1 rows, found {len(rows)}")
    return rows


def surface(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for rho in RHO_VALUES:
            for k in K_VALUES:
                group = [r for r in rows if r["target_scv"] == target and r["rho"] == rho and r["npu_tiles"] == k]
                item: dict[str, Any] = {
                    "target_scv": target,
                    "rho": rho,
                    "npu_tiles": k,
                    "seed_count": len(group),
                    "idc_2s_mean": float(np.mean([float(r["idc_2s"]) for r in group])),
                    "idc_10s_mean": float(np.mean([float(r["idc_10s"]) for r in group])),
                }
                for metric in METRICS:
                    values = [float(r[metric]) for r in group if r.get(metric, "") not in ("", None)]
                    item[f"{metric}_mean"] = float(np.mean(values)) if values else ""
                    item[f"{metric}_min"] = float(np.min(values)) if values else ""
                    item[f"{metric}_max"] = float(np.max(values)) if values else ""
                output.append(item)
    return output


def best_actions(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for rho in RHO_VALUES:
            for metric in PRIMARY:
                group = [r for r in aggregate if r["target_scv"] == target and r["rho"] == rho]
                best = min(group, key=lambda r: (float(r[f"{metric}_mean"]), int(r["npu_tiles"])))
                output.append({
                    "level": "three_seed_mean", "target_scv": target, "rho": rho,
                    "seed": "ALL", "metric": metric, "best_k": int(best["npu_tiles"]),
                    "best_value_ms": float(best[f"{metric}_mean"]),
                })
                for seed in (101, 202, 303):
                    seed_rows = [r for r in rows if r["target_scv"] == target and r["rho"] == rho and r["seed"] == seed]
                    seed_best = min(seed_rows, key=lambda r: (float(r[metric]), int(r["npu_tiles"])))
                    output.append({
                        "level": "single_seed", "target_scv": target, "rho": rho,
                        "seed": seed, "metric": metric, "best_k": int(seed_best["npu_tiles"]),
                        "best_value_ms": float(seed_best[metric]),
                    })
    return output


def paired_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {(r["target_scv"], r["seed"], r["rho"], r["npu_tiles"]): r for r in rows}
    contrasts = tuple(zip(RHO_VALUES[:-1], RHO_VALUES[1:])) + ((RHO_VALUES[0], RHO_VALUES[-1]),)
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            for k in K_VALUES:
                for low, high in contrasts:
                    left = index[(target, seed, low, k)]
                    right = index[(target, seed, high, k)]
                    item: dict[str, Any] = {
                        "target_scv": target, "seed": seed, "npu_tiles": k,
                        "rho_low": low, "rho_high": high,
                        "delta_idc_2s": float(right["idc_2s"]) - float(left["idc_2s"]),
                        "delta_idc_10s": float(right["idc_10s"]) - float(left["idc_10s"]),
                    }
                    for metric in METRICS:
                        if left.get(metric, "") in ("", None) or right.get(metric, "") in ("", None):
                            continue
                        delta = float(right[metric]) - float(left[metric])
                        item[f"delta_{metric}"] = delta
                        item[f"relative_{metric}"] = delta / float(left[metric]) if float(left[metric]) else ""
                    output.append(item)
    return output


def descriptor_associations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for k in K_VALUES:
            group = [r for r in rows if r["target_scv"] == target and r["npu_tiles"] == k]
            for descriptor in ("rho", "idc_2s", "idc_10s"):
                for metric in METRICS:
                    complete = [r for r in group if r.get(descriptor, "") not in ("", None) and r.get(metric, "") not in ("", None)]
                    output.append({
                        "target_scv": target, "npu_tiles": k, "descriptor": descriptor,
                        "metric": metric, "run_count": len(complete),
                        "spearman": spearman([float(r[descriptor]) for r in complete], [float(r[metric]) for r in complete]),
                    })
    return output


def mean_metric(surface_rows: list[dict[str, Any]], target: float, rho: float, k: int, metric: str) -> float:
    row = next(r for r in surface_rows if r["target_scv"] == target and r["rho"] == rho and r["npu_tiles"] == k)
    return float(row[f"{metric}_mean"])


def plot_surface(surface_rows: list[dict[str, Any]], figure_dir: Path, metrics: tuple[tuple[str, str], ...], stem: str, title: str) -> None:
    colors = {0: "#202020", 2: "#009e73", 4: "#0072b2", 5: "#d55e00"}
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4), sharex=True)
    for column, target in enumerate(TARGETS):
        for row_index, (metric, label) in enumerate(metrics):
            axis = axes[row_index, column]
            for k in K_VALUES:
                axis.plot(RHO_VALUES, [mean_metric(surface_rows, target, rho, k, metric) for rho in RHO_VALUES],
                          marker="o", linewidth=2, color=colors[k], label=f"k={k}")
            axis.set_title(f"Target SCV {target:g}")
            axis.set_ylabel(label)
            axis.set_yscale("log")
            axis.grid(alpha=0.25)
    for axis in axes[-1]:
        axis.set_xlabel("AR persistence parameter rho")
        axis.set_xticks(RHO_VALUES)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"{stem}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = selected_rows(args.run_root)
    aggregate = surface(rows)
    write_rows(args.output_dir / "m1_surface.csv", aggregate)
    write_rows(args.output_dir / "m1_best_actions.csv", best_actions(rows, aggregate))
    write_rows(args.output_dir / "m1_paired_rho_effects.csv", paired_effects(rows))
    write_rows(args.output_dir / "m1_descriptor_associations.csv", descriptor_associations(rows))
    plot_surface(aggregate, args.figure_dir,
                 (("e2e_ms_p50", "E2E p50 (ms)"), ("e2e_ms_p95", "E2E p95 (ms)")),
                 "p6b_m1_latency_surface", "P6B-M1: persistence response surface")
    plot_surface(aggregate, args.figure_dir,
                 (("decoder_wait_ms_p50", "Decoder wait p50 (ms)"), ("vision_total_ms_p95", "Vision total p95 (ms)")),
                 "p6b_m1_mechanism_surface", "P6B-M1 mechanism: decoder and vision pressure")
    print(f"analyzed {len(rows)} run-level rows")


if __name__ == "__main__":
    main()
