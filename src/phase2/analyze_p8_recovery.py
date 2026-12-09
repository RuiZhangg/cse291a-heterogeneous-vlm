"""Analyze P8 recovery-gap latency, boundary backlog, and subsystem drain."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.analyze_p6b_idc_gate import interval_area_and_longest
from phase2.p8_recovery_matrix import METHODS


METRICS = ("e2e_ms", "external_ttft_ms", "decoder_wait_ms", "vision_total_ms")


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


def numeric(row: dict[str, str]) -> dict[str, Any]:
    output: dict[str, Any] = dict(row)
    for key, value in row.items():
        try:
            output[key] = float(value)
        except (TypeError, ValueError):
            pass
    return output


def groups(rows: list[dict[str, Any]]) -> dict[tuple[int, float], dict[str, dict[str, Any]]]:
    output: dict[tuple[int, float], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        output[(int(row["seed"]), float(row["recovery_gap_s"]))][row["method"]] = row
    if len(output) != 12 or any(set(group) != set(METHODS) for group in output.values()):
        raise ValueError("expected 12 complete seed/gap blocks")
    return dict(output)


def stats(values: list[float], prefix: str) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        f"{prefix}_mean": float(array.mean()),
        f"{prefix}_p50": float(np.percentile(array, 50)),
        f"{prefix}_p95": float(np.percentile(array, 95)),
        f"{prefix}_max": float(array.max()),
    }


def phase_metrics(
    root: Path,
    grouped: dict[tuple[int, float], dict[str, dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[tuple[int, float, str], list[dict[str, str]]]]:
    output: list[dict[str, Any]] = []
    raw: dict[tuple[int, float, str], list[dict[str, str]]] = {}
    for (seed, gap), group in grouped.items():
        for method, summary in group.items():
            attempt = root / summary["attempt_path"]
            requests = read_rows(attempt / "results.csv")
            tiles = read_rows(attempt / "tiles.csv")
            raw[(seed, gap, method)] = requests
            for phase, start in enumerate((0, 60, 120), 1):
                selected = requests[start:start + 60]
                ids = set(range(start, start + 60))
                selected_tiles = [row for row in tiles if int(row["request_id"]) in ids]
                row: dict[str, Any] = {
                    "seed": seed,
                    "recovery_gap_s": gap,
                    "method": method,
                    "phase": phase,
                    "request_count": len(selected),
                }
                for metric in METRICS:
                    row.update(stats([float(item[metric]) for item in selected], metric))
                decoder = [(float(item["join_ready_s"]), float(item["decode_start_s"])) for item in selected]
                row["decoder_queue_area_request_s"], row["decoder_queue_longest_busy_s"] = interval_area_and_longest(decoder)
                for device in ("GPU", "NPU"):
                    intervals = [
                        (float(item["enqueue_s"]), float(item["end_s"]))
                        for item in selected_tiles
                        if item["actual_device"] == device
                    ]
                    area, longest = interval_area_and_longest(intervals)
                    row[f"{device.lower()}_subsystem_area_tile_s"] = area
                    row[f"{device.lower()}_subsystem_longest_busy_s"] = longest
                output.append(row)
    return output, raw


def recovery_rows(
    phases: list[dict[str, Any]],
    raw: dict[tuple[int, float, str], list[dict[str, str]]],
    root: Path,
    grouped: dict[tuple[int, float], dict[str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    indexed = {
        (int(row["seed"]), float(row["recovery_gap_s"]), row["method"], int(row["phase"])): row
        for row in phases
    }
    output: list[dict[str, Any]] = []
    for seed, gap, method in sorted(raw):
        requests = raw[(seed, gap, method)]
        boundary = requests[120]
        first = indexed[(seed, gap, method, 1)]
        final = indexed[(seed, gap, method, 3)]
        attempt = root / grouped[(seed, gap)][method]["attempt_path"]
        tiles = read_rows(attempt / "tiles.csv")
        phase2_tiles = [row for row in tiles if 60 <= int(row["request_id"]) < 120]
        phase2_requests = requests[60:120]
        last_arrival = float(requests[119]["actual_arrival_s"])
        row: dict[str, Any] = {
            "seed": seed,
            "recovery_gap_s": gap,
            "method": method,
            "boundary_gpu_tiles_outstanding": int(boundary["policy_gpu_tiles_outstanding"]),
            "boundary_npu_tiles_outstanding": int(boundary["policy_npu_tiles_outstanding"]),
            "boundary_decoder_requests_outstanding": int(boundary["policy_decoder_requests_outstanding"]),
            "phase2_request_drain_after_last_arrival_s": max(float(item["complete_s"]) for item in phase2_requests) - last_arrival,
        }
        for device in ("GPU", "NPU"):
            ends = [float(item["end_s"]) for item in phase2_tiles if item["actual_device"] == device]
            row[f"phase2_{device.lower()}_drain_after_last_arrival_s"] = max(ends, default=last_arrival) - last_arrival
        for metric in ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95"):
            phase1 = float(first[metric])
            phase3 = float(final[metric])
            row[f"phase1_{metric}"] = phase1
            row[f"phase3_{metric}"] = phase3
            row[f"phase3_minus_phase1_{metric}"] = phase3 - phase1
            row[f"phase3_pct_phase1_{metric}"] = 100 * (phase3 / phase1 - 1) if phase1 else 0.0
        for count in (10, 20):
            selected = requests[120:120 + count]
            for metric in ("e2e_ms", "external_ttft_ms"):
                values = [float(item[metric]) for item in selected]
                row[f"first{count}_{metric}_p50"] = float(np.percentile(values, 50))
                row[f"first{count}_{metric}_p95"] = float(np.percentile(values, 95))
        output.append(row)
    return output


def output_agreement(
    raw: dict[tuple[int, float, str], list[dict[str, str]]]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for seed in sorted({key[0] for key in raw}):
        for method in METHODS:
            reference = raw[(seed, 0.0, method)]
            for gap in (10.0, 30.0, 60.0):
                rows = raw[(seed, gap, method)]
                output.append(
                    {
                        "seed": seed,
                        "method": method,
                        "recovery_gap_s": gap,
                        "request_count": 180,
                        "caption_exact_count": sum(a["caption"] == b["caption"] for a, b in zip(rows, reference)),
                        "token_exact_count": sum(a["output_tokens"] == b["output_tokens"] for a, b in zip(rows, reference)),
                        "mean_token_delta": float(
                            np.mean([int(a["output_tokens"]) - int(b["output_tokens"]) for a, b in zip(rows, reference)])
                        ),
                    }
                )
    return output


def aggregate(recovery: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for method in METHODS:
        for gap in (0.0, 10.0, 30.0, 60.0):
            rows = [row for row in recovery if row["method"] == method and row["recovery_gap_s"] == gap]
            for metric in (
                "phase3_minus_phase1_e2e_ms_p50",
                "phase3_minus_phase1_e2e_ms_p95",
                "phase3_minus_phase1_external_ttft_ms_p50",
                "phase3_minus_phase1_external_ttft_ms_p95",
                "boundary_gpu_tiles_outstanding",
                "boundary_npu_tiles_outstanding",
                "boundary_decoder_requests_outstanding",
            ):
                values = np.asarray([float(row[metric]) for row in rows])
                output.append(
                    {
                        "method": method,
                        "recovery_gap_s": gap,
                        "metric": metric,
                        "seed_count": len(rows),
                        "mean": float(values.mean()),
                        "median": float(np.median(values)),
                        "minimum": float(values.min()),
                        "maximum": float(values.max()),
                    }
                )
    return output


def plot(recovery: list[dict[str, Any]], figure_dir: Path) -> None:
    colors = {"fixed-4": "#666666", "fixed-5": "#009e73", "arrival": "#0072b2"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for method in METHODS:
        for seed in sorted({int(row["seed"]) for row in recovery}):
            rows = sorted(
                [row for row in recovery if row["method"] == method and int(row["seed"]) == seed],
                key=lambda row: row["recovery_gap_s"],
            )
            axes[0, 0].plot(
                [row["recovery_gap_s"] for row in rows],
                [row["phase3_pct_phase1_external_ttft_ms_p95"] for row in rows],
                color=colors[method], alpha=0.35, marker="o",
            )
            axes[0, 1].plot(
                [row["recovery_gap_s"] for row in rows],
                [row["phase3_pct_phase1_e2e_ms_p50"] for row in rows],
                color=colors[method], alpha=0.35, marker="o",
            )
        means = []
        gaps = (0.0, 10.0, 30.0, 60.0)
        for gap in gaps:
            selected = [row for row in recovery if row["method"] == method and row["recovery_gap_s"] == gap]
            means.append(np.mean([row["phase3_pct_phase1_external_ttft_ms_p95"] for row in selected]))
        axes[0, 0].plot(gaps, means, color=colors[method], linewidth=2.4, label=method)
    axes[0, 0].axhline(0, color="#444", linewidth=0.8)
    axes[0, 1].axhline(0, color="#444", linewidth=0.8)
    axes[0, 0].set(title="Repeated quiet-phase TTFT p95", ylabel="phase 3 vs phase 1 (%)")
    axes[0, 1].set(title="Repeated quiet-phase E2E p50", ylabel="phase 3 vs phase 1 (%)")
    for method in METHODS:
        rows = sorted([row for row in recovery if row["method"] == method], key=lambda row: row["recovery_gap_s"])
        axes[1, 0].scatter(
            [row["recovery_gap_s"] for row in rows],
            [row["boundary_gpu_tiles_outstanding"] + row["boundary_decoder_requests_outstanding"] for row in rows],
            color=colors[method], label=method, alpha=0.7,
        )
        axes[1, 1].scatter(
            [row["recovery_gap_s"] for row in rows],
            [row["boundary_npu_tiles_outstanding"] for row in rows],
            color=colors[method], label=method, alpha=0.7,
        )
    axes[1, 0].set(title="GPU/decode work at phase-3 boundary", ylabel="GPU tiles + decoder requests")
    axes[1, 1].set(title="NPU work at phase-3 boundary", ylabel="NPU tiles")
    for axis in axes.flat:
        axis.set_xlabel("added recovery gap (s)")
        axis.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False)
    axes[1, 1].legend(frameon=False)
    fig.suptitle("P8 recovery-gap causal control")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p8_recovery_gap.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = [numeric(row) for row in read_rows(args.root / "summary.csv")]
    grouped = groups(summary)
    phases, raw = phase_metrics(args.root, grouped)
    recovery = recovery_rows(phases, raw, args.root, grouped)
    agreement = output_agreement(raw)
    write_rows(args.output_dir / "p8_phase_metrics.csv", phases)
    write_rows(args.output_dir / "p8_recovery_pairs.csv", recovery)
    write_rows(args.output_dir / "p8_recovery_aggregate.csv", aggregate(recovery))
    write_rows(args.output_dir / "p8_output_agreement.csv", agreement)
    plot(recovery, args.figure_dir)
    print(f"analyzed {len(summary)} runs, {len(phases)} phase rows, and {len(recovery)} recovery rows")


if __name__ == "__main__":
    main()
