"""Analyze P6B-M2 block traces against their frozen AR reference traces."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.analyze_p6b_m1 import spearman


TARGETS = (1.0, 4.0)
SEEDS = (101, 202, 303)
K_VALUES = (0, 2, 4, 5)
PERSISTENCE_TARGETS = ("MEDIUM", "LONG")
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


def reference_index(m1_root: Path, p6_root: Path) -> dict[tuple[float, int, str, int], dict[str, Any]]:
    output: dict[tuple[float, int, str, int], dict[str, Any]] = {}
    for row in read_rows(m1_root / "summary.csv"):
        if row["pattern"] == "RHO_078":
            key = (float(row["target_scv"]), int(row["seed"]), "MEDIUM", int(row["npu_tiles"]))
            output[key] = dict(row, source_root=str(m1_root), reference_family="RHO_078")
    for row in read_rows(p6_root / "summary.csv"):
        if row["pattern"] == "LONG_CORR":
            key = (float(row["target_scv"]), int(row["seed"]), "LONG", int(row["npu_tiles"]))
            output[key] = dict(row, source_root=str(p6_root), reference_family="LONG_CORR")
    if len(output) != 48:
        raise ValueError(f"expected 48 reference rows, found {len(output)}")
    return output


def paired_rows(m2_root: Path, m1_root: Path, p6_root: Path) -> list[dict[str, Any]]:
    references = reference_index(m1_root, p6_root)
    output: list[dict[str, Any]] = []
    for block in read_rows(m2_root / "summary.csv"):
        key = (
            float(block["target_scv"]), int(block["seed"]),
            block["persistence_target"], int(block["npu_tiles"]),
        )
        reference = references[key]
        if block["reference_trace_hash"] != reference["trace_hash"]:
            raise ValueError(f"reference trace hash mismatch for {key}")
        item: dict[str, Any] = {
            "target_scv": key[0], "seed": key[1], "persistence_target": key[2], "npu_tiles": key[3],
            "reference_family": reference["reference_family"],
            "block_trace_hash": block["trace_hash"], "reference_trace_hash": reference["trace_hash"],
            "block_idc_2s": float(block["idc_2s"]), "reference_idc_2s": float(block["target_idc_2s"]),
            "delta_idc_2s": float(block["idc_2s"]) - float(block["target_idc_2s"]),
            "block_idc_10s": float(block["idc_10s"]), "reference_idc_10s": float(block["target_idc_10s"]),
            "delta_idc_10s": float(block["idc_10s"]) - float(block["target_idc_10s"]),
            "block_attempt_path": block["attempt_path"], "reference_attempt_path": reference["attempt_path"],
            "block_source_root": str(m2_root), "reference_source_root": reference["source_root"],
        }
        for metric in METRICS:
            if block.get(metric, "") in ("", None) or reference.get(metric, "") in ("", None):
                continue
            block_value = float(block[metric])
            reference_value = float(reference[metric])
            delta = block_value - reference_value
            item[f"block_{metric}"] = block_value
            item[f"reference_{metric}"] = reference_value
            item[f"delta_{metric}"] = delta
            item[f"relative_{metric}"] = delta / reference_value if reference_value else ""
            item[f"idc10_direction_concordant_{metric}"] = int(np.sign(delta) == np.sign(item["delta_idc_10s"]))
        output.append(item)
    if len(output) != 48:
        raise ValueError(f"expected 48 paired rows, found {len(output)}")
    return output


def aggregate_effects(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for persistence in PERSISTENCE_TARGETS:
            for k in K_VALUES:
                group = [r for r in pairs if r["target_scv"] == target and r["persistence_target"] == persistence and r["npu_tiles"] == k]
                item: dict[str, Any] = {
                    "target_scv": target, "persistence_target": persistence,
                    "npu_tiles": k, "seed_count": len(group),
                    "delta_idc_2s_mean": float(np.mean([r["delta_idc_2s"] for r in group])),
                    "delta_idc_10s_mean": float(np.mean([r["delta_idc_10s"] for r in group])),
                }
                for metric in METRICS:
                    complete = [r for r in group if f"delta_{metric}" in r]
                    if not complete:
                        continue
                    item[f"block_{metric}_mean"] = float(np.mean([r[f"block_{metric}"] for r in complete]))
                    item[f"reference_{metric}_mean"] = float(np.mean([r[f"reference_{metric}"] for r in complete]))
                    item[f"delta_{metric}_mean"] = float(np.mean([r[f"delta_{metric}"] for r in complete]))
                    relative = [r[f"relative_{metric}"] for r in complete if r[f"relative_{metric}"] != ""]
                    item[f"relative_{metric}_median"] = float(np.median(relative)) if relative else ""
                    item[f"idc10_concordant_count_{metric}"] = sum(r[f"idc10_direction_concordant_{metric}"] for r in complete)
                output.append(item)
    return output


def associations(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for k in K_VALUES:
        group = [r for r in pairs if r["npu_tiles"] == k]
        for metric in METRICS:
            complete = [r for r in group if f"delta_{metric}" in r]
            if not complete:
                continue
            relative = [abs(r[f"relative_{metric}"]) for r in complete if r[f"relative_{metric}"] != ""]
            output.append({
                "npu_tiles": k, "metric": metric, "pair_count": len(complete),
                "spearman_delta_idc2": spearman([r["delta_idc_2s"] for r in complete], [r[f"delta_{metric}"] for r in complete]),
                "spearman_delta_idc10": spearman([r["delta_idc_10s"] for r in complete], [r[f"delta_{metric}"] for r in complete]),
                "idc10_direction_concordant_count": sum(r[f"idc10_direction_concordant_{metric}"] for r in complete),
                "median_absolute_relative_difference": float(np.median(relative)) if relative else "",
            })
    return output


def best_action_changes(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in SEEDS:
            for persistence in PERSISTENCE_TARGETS:
                group = [r for r in pairs if r["target_scv"] == target and r["seed"] == seed and r["persistence_target"] == persistence]
                for metric in PRIMARY:
                    block_best = min(group, key=lambda r: (r[f"block_{metric}"], r["npu_tiles"]))
                    reference_best = min(group, key=lambda r: (r[f"reference_{metric}"], r["npu_tiles"]))
                    output.append({
                        "target_scv": target, "seed": seed, "persistence_target": persistence,
                        "metric": metric, "reference_best_k": reference_best["npu_tiles"],
                        "block_best_k": block_best["npu_tiles"],
                        "action_changed": int(reference_best["npu_tiles"] != block_best["npu_tiles"]),
                        "reference_best_value_ms": reference_best[f"reference_{metric}"],
                        "block_best_value_ms": block_best[f"block_{metric}"],
                    })
    return output


def semantic_checks(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cache: dict[Path, list[dict[str, str]]] = {}

    def requests(root: str, attempt: str) -> list[dict[str, str]]:
        path = Path(root) / attempt / "results.csv"
        if path not in cache:
            cache[path] = read_rows(path)
        return cache[path]

    output: list[dict[str, Any]] = []
    for pair in pairs:
        block = requests(pair["block_source_root"], pair["block_attempt_path"])
        reference = requests(pair["reference_source_root"], pair["reference_attempt_path"])
        if [r["request_id"] for r in block] != [r["request_id"] for r in reference]:
            raise ValueError("request IDs differ")
        if [r["frame_id"] for r in block] != [r["frame_id"] for r in reference]:
            raise ValueError("frame order differs")
        output.append({
            "target_scv": pair["target_scv"], "seed": pair["seed"],
            "persistence_target": pair["persistence_target"], "npu_tiles": pair["npu_tiles"],
            "request_count": len(block),
            "exact_caption_fraction": float(np.mean([a["caption"] == b["caption"] for a, b in zip(block, reference)])),
            "token_delta_mean": float(np.mean([int(a["output_tokens"]) - int(b["output_tokens"]) for a, b in zip(block, reference)])),
            "token_delta_max_abs": max(abs(int(a["output_tokens"]) - int(b["output_tokens"])) for a, b in zip(block, reference)),
        })
    return output


def plot_deltas(pairs: list[dict[str, Any]], figure_dir: Path, metrics: tuple[tuple[str, str], ...], stem: str, title: str) -> None:
    colors = {1.0: "#0072b2", 4.0: "#d55e00"}
    markers = {"MEDIUM": "o", "LONG": "s"}
    fig, axes = plt.subplots(len(metrics), len(K_VALUES), figsize=(14.0, 3.7 * len(metrics)), sharex=True)
    if len(metrics) == 1:
        axes = np.asarray([axes])
    for row_index, (metric, label) in enumerate(metrics):
        for column, k in enumerate(K_VALUES):
            axis = axes[row_index, column]
            group = [r for r in pairs if r["npu_tiles"] == k and f"delta_{metric}" in r]
            for target in TARGETS:
                for persistence in PERSISTENCE_TARGETS:
                    selected = [r for r in group if r["target_scv"] == target and r["persistence_target"] == persistence]
                    axis.scatter([r["delta_idc_10s"] for r in selected], [r[f"delta_{metric}"] for r in selected],
                                 color=colors[target], marker=markers[persistence], s=55, alpha=0.9,
                                 label=f"SCV {target:g}, {persistence.lower()}")
            axis.axhline(0, color="#777777", linewidth=0.8)
            axis.axvline(0, color="#777777", linewidth=0.8)
            axis.grid(alpha=0.22)
            axis.set_title(f"k={k}")
            if column == 0:
                axis.set_ylabel(label)
            if row_index == len(metrics) - 1:
                axis.set_xlabel("Block - AR IDC at 10 s")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=0.995)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"{stem}.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def summary_text(pairs: list[dict[str, Any]], changes: list[dict[str, Any]]) -> str:
    lines = ["P6B-M2 bounded descriptor conclusion"]
    for metric in PRIMARY:
        complete = [r for r in pairs if f"delta_{metric}" in r]
        concordant = sum(r[f"idc10_direction_concordant_{metric}"] for r in complete)
        median_abs = float(np.median([abs(r[f"relative_{metric}"]) for r in complete]))
        changed = sum(r["action_changed"] for r in changes if r["metric"] == metric)
        lines.append(f"{metric}: IDC10 direction concordant {concordant}/{len(complete)}; median absolute relative difference {median_abs:.6f}; best action changed {changed}/12")
    for metric in ("e2e_ms_p50", "e2e_ms_p95"):
        values = [r[f"relative_{metric}"] for r in pairs]
        lines.append(f"{metric}: median signed relative difference {float(np.median(values)):.6f}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m2-root", type=Path, required=True)
    parser.add_argument("--m1-root", type=Path, required=True)
    parser.add_argument("--p6-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()
    pairs = paired_rows(args.m2_root, args.m1_root, args.p6_root)
    changes = best_action_changes(pairs)
    write_rows(args.output_dir / "m2_paired_effects.csv", pairs)
    write_rows(args.output_dir / "m2_aggregate_effects.csv", aggregate_effects(pairs))
    write_rows(args.output_dir / "m2_descriptor_delta_associations.csv", associations(pairs))
    write_rows(args.output_dir / "m2_best_action_changes.csv", changes)
    write_rows(args.output_dir / "m2_semantic_checks.csv", semantic_checks(pairs))
    (args.output_dir / "m2_summary.txt").write_text(summary_text(pairs, changes))
    plot_deltas(pairs, args.figure_dir,
                (("e2e_ms_p50", "Block - AR E2E p50 (ms)"), ("e2e_ms_p95", "Block - AR E2E p95 (ms)")),
                "p6b_m2_latency_deltas", "P6B-M2: matched IDC2, different IDC10 and temporal shape")
    plot_deltas(pairs, args.figure_dir,
                (("decoder_wait_ms_p50", "Decoder-wait p50 delta (ms)"), ("vision_total_ms_p95", "Vision-total p95 delta (ms)")),
                "p6b_m2_mechanism_deltas", "P6B-M2 mechanism: backlog moves despite matched short IDC")
    print(f"analyzed {len(pairs)} matched action pairs")


if __name__ == "__main__":
    main()
