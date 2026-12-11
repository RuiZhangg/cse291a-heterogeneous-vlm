#!/usr/bin/env python3
"""Analyze P5 as a paired decoder-demand intervention against P2."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.analyze_p2_offload import MECHANISM, PRIMARY, read_csv, run_rows, write_csv


TARGETS = (0.0, 1.0, 4.0)
K_VALUES = tuple(range(6))
COMPARE_FIELDS = PRIMARY + MECHANISM + ("output_tokens_mean",)
TEXT_FIELDS = {"config_id", "attempt_path", "trace_hash"}


def select_p2(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for row in rows:
        if float(row["target_scv"]) not in TARGETS:
            continue
        converted: dict[str, object] = {}
        for key, value in row.items():
            if key in TEXT_FIELDS or value == "":
                converted[key] = value
            elif key in ("seed", "npu_tiles"):
                converted[key] = int(value)
            else:
                converted[key] = float(value)
        output.append(converted)
    return output


def paired_effects(
    p5: list[dict[str, object]], p2: list[dict[str, object]]
) -> list[dict[str, object]]:
    old = {
        (float(row["target_scv"]), int(row["seed"]), int(row["npu_tiles"])): row
        for row in p2
    }
    output: list[dict[str, object]] = []
    for short in p5:
        key = (float(short["target_scv"]), int(short["seed"]), int(short["npu_tiles"]))
        normal = old.get(key)
        if normal is None:
            raise ValueError(f"missing paired P2 row: {key}")
        if short["trace_hash"] != normal["trace_hash"]:
            raise ValueError(f"trace hash mismatch: {key}")
        record: dict[str, object] = {
            "target_scv": key[0], "seed": key[1], "npu_tiles": key[2],
            "trace_hash": short["trace_hash"],
        }
        for field in COMPARE_FIELDS:
            p5_value, p2_value = short.get(field, ""), normal.get(field, "")
            record[f"p5_{field}"] = p5_value
            record[f"p2_{field}"] = p2_value
            record[f"p5_minus_p2_{field}"] = (
                float(p5_value) - float(p2_value)
                if p5_value not in ("", None) and p2_value not in ("", None) else ""
            )
        output.append(record)
    if len(output) not in (36, 54):
        raise ValueError(f"expected 36 or 54 paired rows, found {len(output)}")
    return output


def optima(
    p5: list[dict[str, object]], p2: list[dict[str, object]]
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            short = [row for row in p5 if row["target_scv"] == target and row["seed"] == seed]
            normal = [row for row in p2 if row["target_scv"] == target and row["seed"] == seed]
            actions = {int(row["npu_tiles"]) for row in short}
            if actions not in ({0, 2, 4, 5}, set(K_VALUES)):
                raise ValueError(f"incomplete action surface for {(target, seed)}")
            normal = [row for row in normal if int(row["npu_tiles"]) in actions]
            if len(short) != len(actions) or len(normal) != len(actions):
                raise ValueError(f"incomplete action surface for {(target, seed)}")
            record: dict[str, object] = {
                "target_scv": target, "seed": seed,
                "realized_scv": short[0]["realized_scv"], "trace_hash": short[0]["trace_hash"],
            }
            for field in PRIMARY:
                p5_best = min(short, key=lambda row: float(row[field]))
                p2_best = min(normal, key=lambda row: float(row[field]))
                record[f"p5_best_k_{field}"] = int(p5_best["npu_tiles"])
                record[f"p2_best_k_{field}"] = int(p2_best["npu_tiles"])
                record[f"best_k_shift_{field}"] = int(p5_best["npu_tiles"]) - int(p2_best["npu_tiles"])
                record[f"p5_best_{field}"] = float(p5_best[field])
                record[f"p2_best_{field}"] = float(p2_best[field])
            output.append(record)
    return output


def optimum_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for field in PRIMARY:
        for target in TARGETS:
            shifts = [int(row[f"best_k_shift_{field}"]) for row in rows if row["target_scv"] == target]
            output.append({
                "metric": field, "target_scv": target, "n_seeds": len(shifts),
                "shift_mean": statistics.mean(shifts), "shift_min": min(shifts), "shift_max": max(shifts),
                "downward_seed_count": sum(value < 0 for value in shifts),
                "unchanged_seed_count": sum(value == 0 for value in shifts),
                "upward_seed_count": sum(value > 0 for value in shifts),
            })
    return output


def semantic_checks(p5: list[dict[str, object]]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for target in TARGETS:
        for seed in (101, 202, 303):
            group = {
                int(row["npu_tiles"]): read_csv(
                    Path(str(row["source_root"])) / str(row["attempt_path"]) / "results.csv"
                )
                for row in p5 if row["target_scv"] == target and row["seed"] == seed
            }
            for k in sorted(group):
                rows = group[k]
                tokens = [int(row["output_tokens"]) for row in rows]
                output.append({
                    "target_scv": target, "seed": seed, "npu_tiles": k,
                    "requests": len(rows), "tokens_mean": statistics.mean(tokens),
                    "tokens_min": min(tokens), "tokens_max": max(tokens),
                    "fraction_at_cap": sum(value == 2 for value in tokens) / len(tokens),
                    "caption_agreement_k0": sum(a["caption"] == b["caption"] for a, b in zip(rows, group[0])) / len(rows),
                    "caption_agreement_k5": sum(a["caption"] == b["caption"] for a, b in zip(rows, group[5])) / len(rows),
                })
    return output


def plot_surfaces(p5: list[dict[str, object]], p2: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), constrained_layout=True)
    labels = ("E2E p50 (ms)", "E2E p95 (ms)", "TTFT p50 (ms)", "TTFT p95 (ms)")
    colors = plt.cm.viridis(np.linspace(0.08, 0.9, len(TARGETS)))
    actions = tuple(sorted({int(row["npu_tiles"]) for row in p5}))
    for axis, field, label in zip(axes.flat, PRIMARY, labels):
        for target, color in zip(TARGETS, colors):
            for rows, style, marker, demand in ((p2, "--", "s", "32 tokens"), (p5, "-", "o", "2 tokens")):
                means = [statistics.mean(float(row[field]) for row in rows
                                         if row["target_scv"] == target and row["npu_tiles"] == k)
                         for k in actions]
                axis.plot(actions, means, linestyle=style, marker=marker, color=color,
                          alpha=0.9, linewidth=1.6, label=f"SCV {target:g}, {demand}")
        axis.set_xlabel("NPU vision tiles out of 5")
        axis.set_ylabel(label)
        axis.set_xticks(K_VALUES)
        axis.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("P5: decoder-demand intervention on the offload response surface", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_optimum_shift(rows: list[dict[str, object]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0), constrained_layout=True)
    for axis, field, title in zip(axes, ("e2e_ms_p50", "e2e_ms_p95"), ("Median optimum", "Tail optimum")):
        for seed, marker in ((101, "o"), (202, "s"), (303, "^")):
            group = [row for row in rows if row["seed"] == seed]
            x = [row["realized_scv"] for row in group]
            axis.plot(x, [row[f"p2_best_k_{field}"] for row in group], "--", marker=marker,
                      alpha=0.55, label=f"32-token, seed {seed}")
            axis.plot(x, [row[f"p5_best_k_{field}"] for row in group], "-", marker=marker,
                      label=f"2-token, seed {seed}")
        axis.set_title(title)
        axis.set_xlabel("Realized arrival SCV")
        axis.set_ylabel("Best NPU tiles out of 5")
        axis.set_yticks(K_VALUES)
        axis.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=7, ncol=2)
    fig.suptitle("Does lower decoder demand move the static placement boundary?", fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--completion-root", type=Path)
    parser.add_argument("--p2-runs", type=Path, required=True)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--figure-prefix", default="p5")
    args = parser.parse_args()
    validation = json.loads((args.run_root / "matrix_validation.json").read_text())
    if not validation.get("valid") or validation.get("errors") or validation.get("valid_blocks") != 9 or validation.get("valid_configurations") not in (36, 54):
        raise SystemExit(f"unexpected P5 validation state: {validation}")
    p5 = run_rows(read_csv(args.run_root / "summary.csv"))
    for row in p5:
        row["source_root"] = str(args.run_root)
    if args.completion_root is not None:
        completion_validation = json.loads(
            (args.completion_root / "matrix_validation.json").read_text()
        )
        expected_completion = {
            "actions": [1, 3], "errors": [], "valid": True,
            "valid_blocks": 9, "valid_configurations": 18,
        }
        if completion_validation != expected_completion:
            raise SystemExit(
                f"unexpected P5 completion validation state: {completion_validation}"
            )
        completion = run_rows(read_csv(args.completion_root / "summary.csv"))
        for row in completion:
            row["source_root"] = str(args.completion_root)
        p5.extend(completion)
        keys = {
            (float(row["target_scv"]), int(row["seed"]), int(row["npu_tiles"]))
            for row in p5
        }
        if len(p5) != 54 or len(keys) != 54:
            raise SystemExit("combined P5 surface is not 54 unique trace/action rows")
    p2 = select_p2(read_csv(args.p2_runs))
    effects = paired_effects(p5, p2)
    best = optima(p5, p2)
    write_csv(args.table_dir / "p5_surface_runs.csv", p5)
    write_csv(args.table_dir / "paired_demand_effects.csv", effects)
    write_csv(args.table_dir / "optimum_shift_by_trace.csv", best)
    write_csv(args.table_dir / "optimum_shift_summary.csv", optimum_summary(best))
    write_csv(args.table_dir / "semantic_checks.csv", semantic_checks(p5))
    plot_surfaces(p5, p2, args.figure_dir / f"{args.figure_prefix}_demand_response")
    plot_optimum_shift(best, args.figure_dir / f"{args.figure_prefix}_optimum_shift")
    print(json.dumps({"p5_runs": len(p5), "paired_runs": len(effects), "traces": len(best)}, sort_keys=True))


if __name__ == "__main__":
    main()
