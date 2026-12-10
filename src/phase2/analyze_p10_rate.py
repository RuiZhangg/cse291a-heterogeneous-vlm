"""Analyze the P10 rate-generalization matrix at run/trace level."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from phase2.analyze_p6b_final import MECHANISM_FIELDS, mechanism_row


RATES = (0.7, 1.3)
TARGETS = (1.0, 4.0)
RHOS = (0.20, 0.85)
K_VALUES = (0, 2, 4, 5)
METRICS = ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def numeric(row: dict[str, str]) -> dict[str, Any]:
    output: dict[str, Any] = dict(row)
    for key, value in row.items():
        try: output[key] = float(value)
        except (TypeError, ValueError): pass
    return output


def group_rows(rows: list[dict[str, Any]]) -> dict[int, dict[int, dict[str, Any]]]:
    groups: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows: groups[int(row["block"])][int(row["npu_tiles"])] = row
    if len(groups) != 16 or any(set(group) != set(K_VALUES) for group in groups.values()):
        raise ValueError("expected 16 complete four-action blocks")
    return dict(groups)


def enrich_runs(root: Path, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for summary in rows:
        converted = {key: str(value) for key, value in summary.items()}
        converted["seed"] = str(int(summary["seed"])); converted["npu_tiles"] = str(int(summary["npu_tiles"]))
        mechanism = mechanism_row(root, converted)
        attempt = root / str(summary["attempt_path"])
        requests = read_rows(attempt / "results.csv")
        row = dict(summary)
        for field in MECHANISM_FIELDS: row[field] = mechanism[field]
        final = max(requests, key=lambda item: float(item["planned_arrival_s"]))
        for field in ("gpu_tiles_outstanding_at_arrival", "npu_tiles_outstanding_at_arrival", "decoder_requests_outstanding_at_arrival"):
            row[f"last_{field}"] = int(final[field])
        row["output_tokens_total"] = sum(int(item["output_tokens"]) for item in requests)
        row["output_tokens_p95"] = float(np.percentile([int(item["output_tokens"]) for item in requests], 95))
        output.append(row)
    if len(output) != 64: raise ValueError(f"expected 64 runs, found {len(output)}")
    return output


def aggregate_surface(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    fields = METRICS + MECHANISM_FIELDS + (
        "last_gpu_tiles_outstanding_at_arrival", "last_npu_tiles_outstanding_at_arrival",
        "last_decoder_requests_outstanding_at_arrival", "output_tokens_mean",
    )
    for rate in RATES:
        for target in TARGETS:
            for rho in RHOS:
                for k in K_VALUES:
                    selected = [r for r in rows if r["rate"] == rate and r["target_scv"] == target and r["rho"] == rho and r["npu_tiles"] == k]
                    if len(selected) != 2: raise ValueError(f"expected two seeds for {(rate,target,rho,k)}")
                    item: dict[str, Any] = {"rate": rate, "target_scv": target, "rho": rho, "npu_tiles": k, "seed_count": 2}
                    for field in fields:
                        values = [float(row[field]) for row in selected]
                        item[f"{field}_mean"] = float(np.mean(values)); item[f"{field}_min"] = float(np.min(values)); item[f"{field}_max"] = float(np.max(values))
                    output.append(item)
    return output


def best_actions(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for rate in RATES:
        for target in TARGETS:
            for rho in RHOS:
                for metric in METRICS:
                    group = [r for r in aggregate if r["rate"] == rate and r["target_scv"] == target and r["rho"] == rho]
                    best = min(group, key=lambda row: (float(row[f"{metric}_mean"]), int(row["npu_tiles"])))
                    output.append({"level": "two_seed_mean", "rate": rate, "target_scv": target, "rho": rho, "seed": "ALL", "metric": metric,
                                   "best_k": int(best["npu_tiles"]), "best_value_ms": float(best[f"{metric}_mean"])})
                    for seed in (101, 202):
                        seed_rows = [r for r in rows if r["rate"] == rate and r["target_scv"] == target and r["rho"] == rho and int(r["seed"]) == seed]
                        seed_best = min(seed_rows, key=lambda row: (float(row[metric]), int(row["npu_tiles"])))
                        output.append({"level": "single_seed", "rate": rate, "target_scv": target, "rho": rho, "seed": seed, "metric": metric,
                                       "best_k": int(seed_best["npu_tiles"]), "best_value_ms": float(seed_best[metric])})
    return output


def regret_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for key in ((rate, target, rho, seed) for rate in RATES for target in TARGETS for rho in RHOS for seed in (101, 202)):
        rate, target, rho, seed = key
        group = [r for r in rows if r["rate"] == rate and r["target_scv"] == target and r["rho"] == rho and int(r["seed"]) == seed]
        for metric in METRICS:
            best = min(float(r[metric]) for r in group)
            best_k = min(int(r["npu_tiles"]) for r in group if float(r[metric]) == best)
            for row in group:
                value = float(row[metric])
                output.append({"rate": rate, "target_scv": target, "rho": rho, "seed": seed, "metric": metric,
                               "npu_tiles": int(row["npu_tiles"]), "value_ms": value, "best_k": best_k, "best_value_ms": best,
                               "regret_ms": value - best, "regret_pct": 100 * (value / best - 1)})
    return output


def rate_pairs(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = {(r["target_scv"], int(r["seed"]), r["rho"], int(r["npu_tiles"]), r["rate"]): r for r in rows}
    output: list[dict[str, Any]] = []
    fields = METRICS + ("decoder_queue_area_request_s", "gpu_subsystem_area_tile_s", "npu_subsystem_area_tile_s", "post_last_arrival_drain_s")
    for target in TARGETS:
        for seed in (101, 202):
            for rho in RHOS:
                for k in K_VALUES:
                    low = index[(target, seed, rho, k, 0.7)]; high = index[(target, seed, rho, k, 1.3)]
                    item: dict[str, Any] = {"target_scv": target, "seed": seed, "rho": rho, "npu_tiles": k,
                                           "low_trace_hash": low["trace_hash"], "high_trace_hash": high["trace_hash"]}
                    for field in fields:
                        left, right = float(low[field]), float(high[field])
                        item[f"low_{field}"] = left; item[f"high_{field}"] = right; item[f"delta_{field}"] = right - left
                        item[f"ratio_{field}"] = right / left if left else ""
                    output.append(item)
    return output


def action_changes(best: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [r for r in best if r["level"] in ("single_seed", "two_seed_mean")]
    index = {(r["level"], r["target_scv"], r["rho"], str(r["seed"]), r["metric"], r["rate"]): r for r in rows}
    output: list[dict[str, Any]] = []
    for level in ("single_seed", "two_seed_mean"):
        seeds = ("101", "202") if level == "single_seed" else ("ALL",)
        for target in TARGETS:
            for rho in RHOS:
                for seed in seeds:
                    for metric in METRICS:
                        low = index[(level, target, rho, seed, metric, 0.7)]; high = index[(level, target, rho, seed, metric, 1.3)]
                        output.append({"level": level, "target_scv": target, "rho": rho, "seed": seed, "metric": metric,
                                       "low_best_k": int(low["best_k"]), "high_best_k": int(high["best_k"]),
                                       "action_changed": int(low["best_k"] != high["best_k"]),
                                       "low_best_value_ms": low["best_value_ms"], "high_best_value_ms": high["best_value_ms"]})
    return output


def output_agreement(root: Path, groups: dict[int, dict[int, dict[str, Any]]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for block, group in sorted(groups.items()):
        raw = {k: read_rows(root / str(row["attempt_path"]) / "results.csv") for k, row in group.items()}
        base = raw[0]
        for k in K_VALUES:
            compared = raw[k]
            output.append({"block": block, "rate": group[k]["rate"], "target_scv": group[k]["target_scv"], "rho": group[k]["rho"],
                           "seed": int(group[k]["seed"]), "npu_tiles": k, "request_count": len(base),
                           "caption_exact_count": sum(a["caption"] == b["caption"] for a, b in zip(compared, base)),
                           "token_exact_count": sum(a["output_tokens"] == b["output_tokens"] for a, b in zip(compared, base)),
                           "mean_token_delta": float(np.mean([int(a["output_tokens"]) - int(b["output_tokens"]) for a, b in zip(compared, base)]))})
    return output


def plot_regret(regrets: list[dict[str, Any]], figure_dir: Path) -> None:
    shapes = [(1.0, 0.20), (1.0, 0.85), (4.0, 0.20), (4.0, 0.85)]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), sharex=True)
    colors = {0: "#202020", 2: "#009e73", 4: "#0072b2", 5: "#d55e00"}
    for axis, (target, rho) in zip(axes.flat, shapes):
        selected = [r for r in regrets if r["target_scv"] == target and r["rho"] == rho and r["metric"] == "e2e_ms_p95"]
        for k in K_VALUES:
            means = [np.mean([r["regret_pct"] for r in selected if r["rate"] == rate and r["npu_tiles"] == k]) for rate in RATES]
            mins = [min(r["regret_pct"] for r in selected if r["rate"] == rate and r["npu_tiles"] == k) for rate in RATES]
            maxs = [max(r["regret_pct"] for r in selected if r["rate"] == rate and r["npu_tiles"] == k) for rate in RATES]
            axis.errorbar(RATES, means, yerr=[np.array(means)-np.array(mins), np.array(maxs)-np.array(means)], marker="o", linewidth=2, color=colors[k], capsize=3, label=f"k={k}")
        axis.set_title(f"SCV {target:g}, rho {rho:.2f}"); axis.set_ylabel("E2E p95 regret vs best tested (%)"); axis.grid(alpha=.25); axis.set_xticks(RATES)
    for axis in axes[-1]: axis.set_xlabel("Mean arrival rate (request/s)")
    handles, labels = axes[0,0].get_legend_handles_labels(); fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(.5,.96), frameon=False)
    fig.suptitle("P10: rate-dependent tail placement regret", y=.995); fig.tight_layout(rect=(0,0,1,.92)); figure_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"): fig.savefig(figure_dir / f"p10_rate_regret.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_mechanism(surface: list[dict[str, Any]], changes: list[dict[str, Any]], figure_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8.2))
    colors = {0: "#202020", 2: "#009e73", 4: "#0072b2", 5: "#d55e00"}
    for axis, field, title, ylabel in (
        (axes[0,0], "decoder_queue_area_request_s_mean", "Decoder queue area", "request-seconds"),
        (axes[0,1], "npu_subsystem_area_tile_s_mean", "NPU subsystem area", "tile-seconds"),
        (axes[1,0], "post_last_arrival_drain_s_mean", "Post-arrival drain", "seconds"),
    ):
        for k in K_VALUES:
            values = [np.mean([r[field] for r in surface if r["rate"] == rate and r["npu_tiles"] == k]) for rate in RATES]
            axis.plot(RATES, values, marker="o", linewidth=2, color=colors[k], label=f"k={k}")
        axis.set_title(title + " (mean across shapes/seeds)"); axis.set_xlabel("Mean arrival rate (request/s)"); axis.set_ylabel(ylabel); axis.set_xticks(RATES); axis.set_yscale("symlog", linthresh=1.0); axis.grid(alpha=.25)
    primary = [r for r in changes if r["level"] == "single_seed"]
    labels = ("E2E p50", "E2E p95", "TTFT p50", "TTFT p95")
    metrics = METRICS
    counts = [sum(int(r["action_changed"]) for r in primary if r["metric"] == metric) for metric in metrics]
    axes[1,1].bar(labels, counts, color=("#009e73", "#d55e00", "#56b4e9", "#cc79a7")); axes[1,1].set_ylim(0,8); axes[1,1].set_ylabel("changed best action out of 8 paired cells"); axes[1,1].set_title("Rate changes action identity"); axes[1,1].tick_params(axis="x", rotation=20); axes[1,1].grid(axis="y", alpha=.25)
    handles, labels = axes[0,0].get_legend_handles_labels(); fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(.5,.96), frameon=False)
    fig.suptitle("P10: rate and bottleneck migration", y=.995); fig.tight_layout(rect=(0,0,1,.92))
    for suffix in ("png", "pdf"): fig.savefig(figure_dir / f"p10_rate_mechanism.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--output-dir", type=Path, required=True); parser.add_argument("--figure-dir", type=Path, required=True); args = parser.parse_args()
    if not (args.root / "matrix_validation.json").exists(): raise ValueError("missing final matrix validation")
    rows = [numeric(row) for row in read_rows(args.root / "summary.csv")]
    groups = group_rows(rows); enriched = enrich_runs(args.root, rows); surface = aggregate_surface(enriched)
    best = best_actions(enriched, surface); regrets = regret_rows(enriched); pairs = rate_pairs(enriched); changes = action_changes(best); agreement = output_agreement(args.root, groups)
    write_rows(args.output_dir / "p10_run_metrics.csv", enriched); write_rows(args.output_dir / "p10_surface.csv", surface)
    write_rows(args.output_dir / "p10_best_actions.csv", best); write_rows(args.output_dir / "p10_action_regret.csv", regrets)
    write_rows(args.output_dir / "p10_rate_pairs.csv", pairs); write_rows(args.output_dir / "p10_action_changes.csv", changes)
    write_rows(args.output_dir / "p10_output_agreement.csv", agreement)
    plot_regret(regrets, args.figure_dir); plot_mechanism(surface, changes, args.figure_dir)
    print(f"analyzed {len(enriched)} runs, {len(surface)} surface cells, {len(pairs)} rate pairs")


if __name__ == "__main__": main()
