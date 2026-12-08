"""Paired P7-B policy analysis from validated stationary run artifacts."""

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


METHODS = ("fixed-0", "fixed-2", "fixed-4", "fixed-5", "arrival", "queue")
POLICIES = ("arrival", "queue")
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


def group_rows(summary_rows: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    groups: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in summary_rows: groups[int(row["block"])][str(row["method"])] = row
    if len(groups) != 18 or any(set(group) != set(METHODS) for group in groups.values()):
        raise ValueError("expected 18 complete six-method blocks")
    return dict(groups)


def enrich_runs(root: Path, groups: dict[int, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for block, group in groups.items():
        raw_by_method = {method: read_rows(root / row["attempt_path"] / "results.csv") for method, row in group.items()}
        for method, summary in group.items():
            row = dict(summary); row["block"] = block
            mechanism_input = {k: str(v) for k, v in summary.items()}
            mechanism_input["seed"] = str(int(summary["seed"]))
            mechanism_input["npu_tiles"] = str(int(summary["fixed_k"]))
            mechanism = mechanism_row(root, mechanism_input)
            for field in MECHANISM_FIELDS: row[field] = mechanism[field]
            raw = raw_by_method[method]
            row["output_tokens_mean"] = float(np.mean([int(item["output_tokens"]) for item in raw]))
            row["output_tokens_p95"] = float(np.percentile([int(item["output_tokens"]) for item in raw], 95))
            if method in POLICIES:
                actions = [int(item["selected_npu_tiles"]) for item in raw]
                for action in (0, 2, 4, 5): row[f"action_{action}_fraction"] = actions.count(action) / len(actions)
                row["action_switch_fraction"] = sum(left != right for left, right in zip(actions, actions[1:])) / (len(actions) - 1)
            output.append(row)
    return output


def paired_rows(root: Path, groups: dict[int, dict[str, dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs: list[dict[str, Any]] = []; agreement: list[dict[str, Any]] = []
    for block, group in sorted(groups.items()):
        fixed = [group[f"fixed-{k}"] for k in (0, 2, 4, 5)]
        raw = {method: read_rows(root / row["attempt_path"] / "results.csv") for method, row in group.items()}
        base = {"block": block, "target_scv": group["queue"]["target_scv"], "seed": int(group["queue"]["seed"]),
                "pattern": group["queue"]["pattern"], "rho": group["queue"]["rho"], "trace_hash": group["queue"]["trace_hash"]}
        for policy in POLICIES:
            for metric in METRICS:
                policy_value = float(group[policy][metric]); fixed4 = float(group["fixed-4"][metric])
                best_row = min(fixed, key=lambda row: float(row[metric])); best = float(best_row[metric])
                pairs.append({**base, "policy": policy, "metric": metric, "policy_value": policy_value,
                    "fixed4_value": fixed4, "best_fixed_value": best, "best_fixed_method": best_row["method"],
                    "delta_vs_fixed4": policy_value - fixed4, "pct_vs_fixed4": 100 * (policy_value / fixed4 - 1),
                    "delta_vs_best_fixed": policy_value - best, "pct_vs_best_fixed": 100 * (policy_value / best - 1)})
            reference = raw["fixed-4"]
            compared = raw[policy]
            agreement.append({**base, "policy": policy,
                "caption_exact_count": sum(a["caption"] == b["caption"] for a, b in zip(compared, reference)),
                "token_exact_count": sum(a["output_tokens"] == b["output_tokens"] for a, b in zip(compared, reference)),
                "request_count": len(reference),
                "mean_token_delta": float(np.mean([int(a["output_tokens"]) - int(b["output_tokens"]) for a, b in zip(compared, reference)]))})
    return pairs, agreement


def aggregate_rows(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for policy in POLICIES:
        for metric in METRICS:
            selected = [row for row in pairs if row["policy"] == policy and row["metric"] == metric]
            pct = np.asarray([row["pct_vs_fixed4"] for row in selected], dtype=float)
            regret = np.asarray([row["pct_vs_best_fixed"] for row in selected], dtype=float)
            output.append({"policy": policy, "metric": metric, "trace_count": len(selected),
                "wins_vs_fixed4": int(sum(row["delta_vs_fixed4"] < 0 for row in selected)),
                "pct_vs_fixed4_mean": float(pct.mean()), "pct_vs_fixed4_median": float(np.median(pct)),
                "pct_vs_fixed4_min": float(pct.min()), "pct_vs_fixed4_max": float(pct.max()),
                "pct_vs_best_fixed_median": float(np.median(regret)),
                "within_5pct_best_fixed": int(sum(value <= 5 for value in regret))})
    return output


def plot_results(run_rows: list[dict[str, Any]], pairs: list[dict[str, Any]], figure_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    colors = {"arrival": "#0072b2", "queue": "#d55e00"}
    for index, metric in enumerate(("e2e_ms_p50", "e2e_ms_p95")):
        axis = axes[0, index]
        for policy, offset in (("arrival", -0.12), ("queue", 0.12)):
            selected = sorted((row for row in pairs if row["policy"] == policy and row["metric"] == metric), key=lambda row: (row["target_scv"], row["rho"], row["seed"]))
            axis.scatter(np.arange(18) + offset, [row["pct_vs_fixed4"] for row in selected], label=policy, color=colors[policy], s=32)
        axis.axhline(0, color="#555555", linewidth=0.9); axis.set_title(metric.replace("_ms_", " ").upper() + " vs fixed k=4")
        axis.set_xlabel("held-out trace (sorted by SCV, rho, seed)"); axis.set_ylabel("paired difference (%)"); axis.grid(alpha=0.25); axis.legend(frameon=False)
    axis = axes[1, 0]
    labels=[]; arrival=[]; queue=[]
    for target in (1.0, 4.0):
        for rho in (0.20, 0.78, 0.85):
            labels.append(f"{target:g}/{rho:.2f}")
            for policy, output in (("arrival", arrival), ("queue", queue)):
                selected=[row for row in run_rows if row["method"] == policy and row["target_scv"] == target and abs(row["rho"]-rho)<1e-9]
                output.append(float(np.mean([row["selected_npu_tiles_mean"] for row in selected])))
    x=np.arange(len(labels)); axis.bar(x-0.18, arrival, .36, label="arrival", color=colors["arrival"]); axis.bar(x+0.18, queue, .36, label="queue", color=colors["queue"])
    axis.set_xticks(x, labels, rotation=30); axis.set_xlabel("SCV/rho"); axis.set_ylabel("mean selected NPU tiles"); axis.set_ylim(0,5); axis.set_title("Policy actions"); axis.legend(frameon=False); axis.grid(axis="y", alpha=.25)
    axis=axes[1,1]
    fields=("decoder_queue_area_request_s","gpu_subsystem_area_tile_s","npu_subsystem_area_tile_s")
    labels=("decoder queue","GPU subsystem","NPU subsystem")
    width=.35; x=np.arange(3)
    for policy, offset in (("arrival",-width/2),("queue",width/2)):
        deltas=[]
        for field in fields:
            values=[]
            for block in range(18):
                p=next(r for r in run_rows if int(r["block"])==block and r["method"]==policy)
                f=next(r for r in run_rows if int(r["block"])==block and r["method"]=="fixed-4")
                values.append(100*(p[field]/f[field]-1) if f[field] else 0)
            deltas.append(float(np.median(values)))
        axis.bar(x+offset,deltas,width,label=policy,color=colors[policy])
    axis.axhline(0,color="#555",linewidth=.9); axis.set_xticks(x,labels,rotation=20); axis.set_ylabel("median paired difference (%)"); axis.set_title("Queue/subsystem consequence"); axis.legend(frameon=False); axis.grid(axis="y",alpha=.25)
    fig.suptitle("P7-B held-out stationary policy evaluation"); fig.tight_layout(rect=(0,0,1,.97)); figure_dir.mkdir(parents=True,exist_ok=True)
    for suffix in ("png","pdf"): fig.savefig(figure_dir/f"p7_stationary_policy_summary.{suffix}",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--root",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); parser.add_argument("--figure-dir",type=Path,required=True); args=parser.parse_args()
    summaries=[numeric(row) for row in read_rows(args.root/"summary.csv")]; groups=group_rows(summaries)
    runs=enrich_runs(args.root,groups); pairs,agreement=paired_rows(args.root,groups); aggregate=aggregate_rows(pairs)
    write_rows(args.output_dir/"p7_stationary_run_metrics.csv",runs); write_rows(args.output_dir/"p7_stationary_policy_pairs.csv",pairs)
    write_rows(args.output_dir/"p7_stationary_output_agreement.csv",agreement); write_rows(args.output_dir/"p7_stationary_aggregate.csv",aggregate)
    plot_results(runs,pairs,args.figure_dir)
    print(f"analyzed {len(runs)} runs, {len(pairs)} policy-metric pairs, and {len(agreement)} output comparisons")


if __name__ == "__main__": main()
