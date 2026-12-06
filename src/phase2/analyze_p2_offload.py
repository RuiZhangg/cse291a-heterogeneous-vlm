#!/usr/bin/env python3
"""Post-process the completed P2 offload response surface.

Run/trace pairs are the replication unit. Request rows are consulted only for
caption/output consistency; no request-level observation is treated as an
independent replicate.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TARGETS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
K_VALUES = tuple(range(6))
PRIMARY = (
    "e2e_ms_p50",
    "e2e_ms_p95",
    "external_ttft_ms_p50",
    "external_ttft_ms_p95",
)
MECHANISM = (
    "vision_total_ms_p50",
    "vision_total_ms_p95",
    "decoder_wait_ms_p50",
    "decoder_wait_ms_p95",
    "gpu_npu_overlap_ms_mean",
    "language_gpu_vision_overlap_ms_mean",
    "join_wait_ms_mean",
    "gpu_tile_service_ms_mean",
    "npu_tile_service_ms_mean",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(rows[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def values(rows: Iterable[dict[str, object]], field: str) -> list[float]:
    return [
        float(row[field])
        for row in rows
        if row.get(field, "") not in ("", None)
    ]


def run_rows(summary: list[dict[str, str]]) -> list[dict[str, object]]:
    fields = PRIMARY + MECHANISM + (
        "output_tokens_mean", "completion_s_max", "arrival_lag_ms_max"
    )
    output: list[dict[str, object]] = []
    for row in sorted(
        summary,
        key=lambda item: (
            float(item["target_scv"]), int(item["seed"]), int(item["npu_tiles"])
        ),
    ):
        record: dict[str, object] = {
            "target_scv": float(row["target_scv"]),
            "realized_scv": float(row["realized_scv"]),
            "seed": int(row["seed"]),
            "npu_tiles": int(row["npu_tiles"]),
            "offload_fraction": float(row["offload_fraction"]),
            "config_id": row["config_id"],
            "attempt_path": row["attempt_path"],
            "trace_hash": row["trace_hash"],
        }
        for field in fields:
            record[field] = float(row[field]) if row.get(field, "") != "" else ""
        record["drain_after_last_arrival_ms"] = (
            float(row["completion_s_max"]) - 119.0
        ) * 1000.0
        output.append(record)
    return output


def target_surface(runs: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for target in TARGETS:
        for k in K_VALUES:
            group = [
                row for row in runs
                if row["target_scv"] == target and row["npu_tiles"] == k
            ]
            record: dict[str, object] = {
                "target_scv": target,
                "npu_tiles": k,
                "offload_fraction": k / 5.0,
                "n_runs": len(group),
                "realized_scv_mean": statistics.mean(values(group, "realized_scv")),
            }
            for field in PRIMARY + MECHANISM + (
                "output_tokens_mean", "drain_after_last_arrival_ms",
                "arrival_lag_ms_max",
            ):
                metric = values(group, field)
                if metric:
                    record[f"{field}_mean"] = statistics.mean(metric)
                    record[f"{field}_min"] = min(metric)
                    record[f"{field}_max"] = max(metric)
                else:
                    record[f"{field}_mean"] = ""
                    record[f"{field}_min"] = ""
                    record[f"{field}_max"] = ""
            output.append(record)
    return output


def trace_optima(runs: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            group = [
                row for row in runs
                if row["target_scv"] == target and row["seed"] == seed
            ]
            record: dict[str, object] = {
                "target_scv": target,
                "realized_scv": float(group[0]["realized_scv"]),
                "seed": seed,
                "trace_hash": group[0]["trace_hash"],
            }
            for field in PRIMARY:
                best = min(group, key=lambda row: float(row[field]))
                endpoints = [
                    float(row[field]) for row in group if row["npu_tiles"] in (0, 5)
                ]
                record[f"best_k_{field}"] = int(best["npu_tiles"])
                record[f"best_{field}"] = float(best[field])
                record[f"advantage_over_best_endpoint_{field}"] = (
                    min(endpoints) - float(best[field])
                )
            output.append(record)
    return output


def interior_summary(optima: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for field in PRIMARY:
        best_k = [int(row[f"best_k_{field}"]) for row in optima]
        margins = [
            float(row[f"advantage_over_best_endpoint_{field}"])
            for row in optima
            if int(row[f"best_k_{field}"]) in (1, 2, 3, 4)
            and float(row[f"advantage_over_best_endpoint_{field}"]) > 0
        ]
        counts = Counter(best_k)
        output.append({
            "metric": field,
            "interior_wins": len(margins),
            "trace_count": len(optima),
            "best_k0_count": counts[0],
            "best_k1_count": counts[1],
            "best_k2_count": counts[2],
            "best_k3_count": counts[3],
            "best_k4_count": counts[4],
            "best_k5_count": counts[5],
            "interior_advantage_ms_mean": statistics.mean(margins),
            "interior_advantage_ms_min": min(margins),
            "interior_advantage_ms_max": max(margins),
        })
    return output


def endpoint_stability(
    p2_runs: list[dict[str, object]], p1_summary: list[dict[str, str]]
) -> list[dict[str, object]]:
    output = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            for device, k in (("GPU", 0), ("NPU", 5)):
                p1 = next(
                    row for row in p1_summary
                    if float(row["target_scv"]) == target
                    and int(row["seed"]) == seed
                    and row["device"] == device
                )
                p2 = next(
                    row for row in p2_runs
                    if row["target_scv"] == target
                    and row["seed"] == seed
                    and row["npu_tiles"] == k
                )
                record: dict[str, object] = {
                    "target_scv": target,
                    "realized_scv": p2["realized_scv"],
                    "seed": seed,
                    "device": device,
                    "npu_tiles": k,
                }
                for field in PRIMARY:
                    record[f"p1_{field}"] = float(p1[field])
                    record[f"p2_{field}"] = float(p2[field])
                    record[f"p2_minus_p1_{field}"] = float(p2[field]) - float(p1[field])
                output.append(record)
    return output


def semantic_summary(
    run_root: Path, runs: list[dict[str, object]]
) -> list[dict[str, object]]:
    per_k: dict[int, dict[str, list[float]]] = {
        k: {"tokens": [], "agree_k0": [], "agree_k5": [], "token_delta_k0": [], "token_delta_k5": []}
        for k in K_VALUES
    }
    for target in TARGETS:
        for seed in (101, 202, 303):
            group = {
                int(row["npu_tiles"]): row
                for row in runs
                if row["target_scv"] == target and row["seed"] == seed
            }
            requests = {
                k: read_csv(run_root / str(row["attempt_path"]) / "results.csv")
                for k, row in group.items()
            }
            for k in K_VALUES:
                current = requests[k]
                per_k[k]["tokens"].append(
                    statistics.mean(int(row["output_tokens"]) for row in current)
                )
                for reference in (0, 5):
                    other = requests[reference]
                    per_k[k][f"agree_k{reference}"].append(
                        sum(a["caption"] == b["caption"] for a, b in zip(current, other))
                        / len(current)
                    )
                    per_k[k][f"token_delta_k{reference}"].append(
                        statistics.mean(
                            int(a["output_tokens"]) - int(b["output_tokens"])
                            for a, b in zip(current, other)
                        )
                    )
    output = []
    for k in K_VALUES:
        record: dict[str, object] = {"npu_tiles": k, "offload_fraction": k / 5.0}
        for field, metric in per_k[k].items():
            record[f"{field}_mean"] = statistics.mean(metric)
            record[f"{field}_min"] = min(metric)
            record[f"{field}_max"] = max(metric)
        output.append(record)
    return output


def plot_response(runs: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), constrained_layout=True)
    labels = {
        "e2e_ms_p50": "E2E p50 (ms)",
        "e2e_ms_p95": "E2E p95 (ms)",
        "external_ttft_ms_p50": "External TTFT p50 (ms)",
        "external_ttft_ms_p95": "External TTFT p95 (ms)",
    }
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(TARGETS)))
    for axis, field in zip(axes.flat, PRIMARY):
        for target, color in zip(TARGETS, colors):
            means = []
            for k in K_VALUES:
                group = [
                    row for row in runs
                    if row["target_scv"] == target and row["npu_tiles"] == k
                ]
                means.append(statistics.mean(values(group, field)))
                axis.scatter(
                    [k - 0.06, k, k + 0.06], values(group, field),
                    color=color, s=12, alpha=0.28, linewidths=0,
                )
            axis.plot(K_VALUES, means, marker="o", color=color, linewidth=1.8, label=f"SCV {target:g}")
        axis.set_xlabel("NPU vision tiles out of 5")
        axis.set_ylabel(labels[field])
        axis.set_xticks(K_VALUES)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("P2: latency-optimal NPU offload increases with arrival variability", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_optima(optima: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), constrained_layout=True)
    for axis, field, title in zip(
        axes,
        ("e2e_ms_p50", "e2e_ms_p95"),
        ("Median-optimal offload", "Tail-optimal offload"),
    ):
        for seed, marker in ((101, "o"), (202, "s"), (303, "^")):
            group = [row for row in optima if row["seed"] == seed]
            axis.plot(
                [float(row["realized_scv"]) for row in group],
                [int(row[f"best_k_{field}"]) for row in group],
                marker=marker, linewidth=1.2, alpha=0.75, label=f"seed {seed}",
            )
        axis.set_title(title)
        axis.set_xlabel("Realized arrival SCV")
        axis.set_ylabel("Best NPU tiles out of 5")
        axis.set_yticks(K_VALUES)
        axis.set_ylim(-0.2, 5.2)
        axis.grid(alpha=0.22)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Per-trace static optimum shifts toward NPU as burstiness rises", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_mechanism(surface: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.9), constrained_layout=True)
    fields = (
        ("vision_total_ms_p50_mean", "Vision total p50 (ms)", False),
        ("decoder_wait_ms_p95_mean", "Decoder wait p95 (ms, log)", True),
        ("gpu_npu_overlap_ms_mean_mean", "GPU/NPU overlap mean (ms)", False),
    )
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(TARGETS)))
    for axis, (field, title, log_scale) in zip(axes, fields):
        for target, color in zip(TARGETS, colors):
            group = [row for row in surface if row["target_scv"] == target]
            axis.plot(
                K_VALUES, [float(row[field]) for row in group],
                marker="o", color=color, linewidth=1.8, label=f"SCV {target:g}",
            )
        if log_scale:
            axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xlabel("NPU vision tiles out of 5")
        axis.set_xticks(K_VALUES)
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Milliseconds")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle("P2 mechanism: heterogeneous parallelism versus GPU decoder backlog", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--p1-root", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()

    validation = json.loads((args.run_root / "matrix_validation.json").read_text())
    if validation != {
        "errors": [], "valid": True, "valid_blocks": 18,
        "valid_configurations": 108,
    }:
        raise SystemExit(f"unexpected P2 validation state: {validation}")
    summary = read_csv(args.run_root / "summary.csv")
    if len(summary) != 108:
        raise SystemExit(f"expected 108 P2 summaries, found {len(summary)}")
    runs = run_rows(summary)
    surface = target_surface(runs)
    optima = trace_optima(runs)
    interior = interior_summary(optima)
    stability = endpoint_stability(runs, read_csv(args.p1_root / "summary.csv"))
    semantics = semantic_summary(args.run_root, runs)

    write_csv(args.table_dir / "surface_runs.csv", runs)
    write_csv(args.table_dir / "target_surface.csv", surface)
    write_csv(args.table_dir / "trace_optima.csv", optima)
    write_csv(args.table_dir / "interior_advantage.csv", interior)
    write_csv(args.table_dir / "endpoint_stability.csv", stability)
    write_csv(args.table_dir / "semantic_consistency.csv", semantics)
    plot_response(runs, args.figure_dir / "p2_offload_response")
    plot_optima(optima, args.figure_dir / "p2_optimal_offload")
    plot_mechanism(surface, args.figure_dir / "p2_offload_mechanism")
    print(json.dumps({
        "runs": len(runs),
        "traces": len(optima),
        "interior_wins": {
            row["metric"]: row["interior_wins"] for row in interior
        },
    }, sort_keys=True))


if __name__ == "__main__":
    main()
