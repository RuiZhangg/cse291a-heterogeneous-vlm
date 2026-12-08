"""Complete P6B mechanism accounting from retained M1/M2 event logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.analyze_p6b_idc_gate import interval_area_and_longest


RHO_VALUES = (0.20, 0.65, 0.78, 0.85)
K_VALUES = (0, 2, 4, 5)
TARGETS = (1.0, 4.0)
MECHANISM_FIELDS = (
    "decoder_queue_area_request_s",
    "decoder_queue_longest_busy_s",
    "decoder_subsystem_area_request_s",
    "decoder_subsystem_longest_busy_s",
    "gpu_queue_area_tile_s",
    "gpu_queue_longest_busy_s",
    "gpu_subsystem_area_tile_s",
    "gpu_subsystem_longest_busy_s",
    "npu_queue_area_tile_s",
    "npu_queue_longest_busy_s",
    "npu_subsystem_area_tile_s",
    "npu_subsystem_longest_busy_s",
    "post_last_arrival_drain_s",
    "completion_throughput_rps",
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


def interval_metrics(intervals: list[tuple[float, float]], prefix: str, area_unit: str) -> dict[str, float]:
    area, longest = interval_area_and_longest(intervals)
    return {f"{prefix}_area_{area_unit}": area, f"{prefix}_longest_busy_s": longest}


def mechanism_row(root: Path, summary: dict[str, str]) -> dict[str, Any]:
    attempt = root / summary["attempt_path"]
    requests = read_rows(attempt / "results.csv")
    tiles = read_rows(attempt / "tiles.csv")
    decoder_queue = [(float(r["join_ready_s"]), float(r["decode_start_s"])) for r in requests]
    decoder_subsystem = [(float(r["join_ready_s"]), float(r["complete_s"])) for r in requests]
    output: dict[str, Any] = {
        "target_scv": float(summary["target_scv"]),
        "seed": int(summary["seed"]),
        "npu_tiles": int(summary["npu_tiles"]),
        "trace_hash": summary["trace_hash"],
        "attempt_path": summary["attempt_path"],
        "request_count": len(requests),
        "tile_count": len(tiles),
    }
    output.update(interval_metrics(decoder_queue, "decoder_queue", "request_s"))
    output.update(interval_metrics(decoder_subsystem, "decoder_subsystem", "request_s"))
    for device in ("gpu", "npu"):
        selected = [r for r in tiles if r["actual_device"].lower() == device]
        queue = [(float(r["enqueue_s"]), float(r["start_s"])) for r in selected]
        subsystem = [(float(r["enqueue_s"]), float(r["end_s"])) for r in selected]
        output.update(interval_metrics(queue, f"{device}_queue", "tile_s"))
        output.update(interval_metrics(subsystem, f"{device}_subsystem", "tile_s"))
    final_completion = max(float(r["complete_s"]) for r in requests)
    last_arrival = max(float(r["planned_arrival_s"]) for r in requests)
    output["post_last_arrival_drain_s"] = final_completion - last_arrival
    output["completion_throughput_rps"] = len(requests) / final_completion
    return output


def m1_rows(root: Path) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for summary in read_rows(root / "summary.csv"):
        if float(summary["rho"]) not in RHO_VALUES:
            continue
        row = mechanism_row(root, summary)
        row.update({"rho": float(summary["rho"]), "idc_2s": float(summary["idc_2s"]), "idc_10s": float(summary["idc_10s"])})
        output.append(row)
    if len(output) != 96:
        raise ValueError(f"expected 96 M1 mechanism rows, found {len(output)}")
    return output


def reference_summaries(m1_root: Path, p6_root: Path) -> dict[tuple[float, int, str, int], tuple[Path, dict[str, str]]]:
    output: dict[tuple[float, int, str, int], tuple[Path, dict[str, str]]] = {}
    for summary in read_rows(m1_root / "summary.csv"):
        if summary["pattern"] == "RHO_078":
            output[(float(summary["target_scv"]), int(summary["seed"]), "MEDIUM", int(summary["npu_tiles"]))] = (m1_root, summary)
    for summary in read_rows(p6_root / "summary.csv"):
        if summary["pattern"] == "LONG_CORR":
            output[(float(summary["target_scv"]), int(summary["seed"]), "LONG", int(summary["npu_tiles"]))] = (p6_root, summary)
    if len(output) != 48:
        raise ValueError(f"expected 48 references, found {len(output)}")
    return output


def m2_pairs(m2_root: Path, m1_root: Path, p6_root: Path) -> list[dict[str, Any]]:
    references = reference_summaries(m1_root, p6_root)
    output: list[dict[str, Any]] = []
    for summary in read_rows(m2_root / "summary.csv"):
        key = (float(summary["target_scv"]), int(summary["seed"]), summary["persistence_target"], int(summary["npu_tiles"]))
        reference_root, reference_summary = references[key]
        if summary["reference_trace_hash"] != reference_summary["trace_hash"]:
            raise ValueError(f"reference mismatch for {key}")
        block = mechanism_row(m2_root, summary)
        reference = mechanism_row(reference_root, reference_summary)
        row: dict[str, Any] = {
            "target_scv": key[0], "seed": key[1], "persistence_target": key[2], "npu_tiles": key[3],
            "delta_idc_2s": float(summary["idc_2s"]) - float(summary["target_idc_2s"]),
            "delta_idc_10s": float(summary["idc_10s"]) - float(summary["target_idc_10s"]),
            "block_trace_hash": summary["trace_hash"], "reference_trace_hash": reference_summary["trace_hash"],
        }
        for field in MECHANISM_FIELDS:
            block_value = float(block[field])
            reference_value = float(reference[field])
            row[f"block_{field}"] = block_value
            row[f"reference_{field}"] = reference_value
            row[f"delta_{field}"] = block_value - reference_value
        output.append(row)
    if len(output) != 48:
        raise ValueError(f"expected 48 M2 mechanism pairs, found {len(output)}")
    return output


def mean_value(rows: list[dict[str, Any]], target: float, rho: float, k: int, field: str) -> float:
    values = [float(r[field]) for r in rows if r["target_scv"] == target and r["rho"] == rho and r["npu_tiles"] == k]
    return float(np.mean(values))


def plot_summary(m1: list[dict[str, Any]], m2: list[dict[str, Any]], best_path: Path, figure_dir: Path) -> None:
    colors = {4: "#0072b2", 5: "#d55e00"}
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))
    for target, linestyle in ((1.0, "-"), (4.0, "--")):
        for k in (4, 5):
            axes[0, 0].plot(RHO_VALUES, [mean_value(m1, target, rho, k, "decoder_queue_area_request_s") for rho in RHO_VALUES],
                            marker="o", color=colors[k], linestyle=linestyle, label=f"SCV {target:g}, k={k}")
            axes[0, 1].plot(RHO_VALUES, [mean_value(m1, target, rho, k, "npu_subsystem_area_tile_s") for rho in RHO_VALUES],
                            marker="o", color=colors[k], linestyle=linestyle, label=f"SCV {target:g}, k={k}")
    axes[0, 0].set_title("M1 decoder queue area")
    axes[0, 0].set_ylabel("request-seconds")
    axes[0, 1].set_title("M1 NPU subsystem area")
    axes[0, 1].set_ylabel("tile-seconds")
    for axis in axes[0]:
        axis.set_xlabel("AR persistence rho")
        axis.set_xticks(RHO_VALUES)
        axis.set_yscale("symlog", linthresh=1.0)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, frameon=False)

    for k in K_VALUES:
        selected = [r for r in m2 if r["npu_tiles"] == k]
        axes[1, 0].scatter([r["delta_idc_10s"] for r in selected], [r["delta_decoder_queue_area_request_s"] for r in selected],
                           s=42, alpha=0.8, label=f"k={k}")
    axes[1, 0].axhline(0, color="#777777", linewidth=0.8)
    axes[1, 0].axvline(0, color="#777777", linewidth=0.8)
    axes[1, 0].set_title("M2 matched-IDC2 queue-area difference")
    axes[1, 0].set_xlabel("Block - AR IDC at 10 s")
    axes[1, 0].set_ylabel("Decoder queue-area delta (request-s)")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(fontsize=8, frameon=False)

    best = read_rows(best_path)
    labels = ("E2E p50", "E2E p95", "External TTFT p50", "External TTFT p95")
    metrics = ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95")
    counts = [sum(int(r["action_changed"]) for r in best if r["metric"] == metric) for metric in metrics]
    axes[1, 1].bar(labels, counts, color=("#009e73", "#d55e00", "#56b4e9", "#cc79a7"))
    axes[1, 1].set_ylim(0, 12)
    axes[1, 1].set_ylabel("Changed best action out of 12 trace pairs")
    axes[1, 1].set_title("M2 placement consequence")
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].grid(axis="y", alpha=0.25)

    fig.suptitle("P6B final mechanism synthesis", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p6b_final_mechanism_summary.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def claims() -> list[dict[str, str]]:
    return [
        {"claim": "Persistence is a causal workload dimension", "evidence": "M1 rho 0.20 to 0.85 raises E2E p50 and p95 in 24/24 paired endpoint cells", "scope": "five-tile InternVL2-1B pipeline at 1 request/s, SCV 1 and 4"},
        {"claim": "Short-window IDC is insufficient", "evidence": "M2 matched IDC2 within 3.4% yet median absolute E2E differences are 46.3% p50 and 16.1% p95", "scope": "AR versus block ordering with identical gap multisets"},
        {"claim": "Placement depends on temporal shape", "evidence": "M2 changes the best E2E action in 4/12 p50 and 8/12 p95 trace pairs", "scope": "tested k values 0, 2, 4, and 5"},
        {"claim": "Multi-timescale information is the minimum supported descriptor", "evidence": "IDC10 direction agrees with E2E p95 in 34/48 M2 action pairs", "scope": "does not prove joint IDC2 plus IDC10 sufficiency or insufficiency"},
        {"claim": "The bottleneck migrates with offload", "evidence": "larger k suppresses decoder queue area while increasing NPU subsystem occupancy and tail exposure", "scope": "one serialized GPU language worker and sequential static tile calls"},
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-root", type=Path, required=True)
    parser.add_argument("--m2-root", type=Path, required=True)
    parser.add_argument("--p6-root", type=Path, required=True)
    parser.add_argument("--best-actions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    m1 = m1_rows(args.m1_root)
    m2 = m2_pairs(args.m2_root, args.m1_root, args.p6_root)
    write_rows(args.output_dir / "p6b_final_m1_mechanisms.csv", m1)
    write_rows(args.output_dir / "p6b_final_m2_mechanism_pairs.csv", m2)
    write_rows(args.output_dir / "p6b_final_claims.csv", claims())
    plot_summary(m1, m2, args.best_actions, args.figure_dir)
    print(f"completed mechanism accounting for {len(m1)} M1 runs and {len(m2)} M2 pairs")


if __name__ == "__main__":
    main()
