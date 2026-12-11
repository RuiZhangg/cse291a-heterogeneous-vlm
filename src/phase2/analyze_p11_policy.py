"""Preregistered paired analysis for the held-out P11 policy matrix."""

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


METHODS = ("fixed-2", "fixed-4", "fixed-5", "arrival", "rate", "guard")
POLICIES = ("arrival", "rate", "guard")
METRICS = ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def numeric(row: dict[str, str]) -> dict[str, Any]:
    output: dict[str, Any] = dict(row)
    for key, value in row.items():
        try: output[key] = float(value)
        except (TypeError, ValueError): pass
    return output


def group_rows(rows: list[dict[str, Any]]) -> dict[int, dict[str, dict[str, Any]]]:
    groups: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows: groups[int(row["block"])][str(row["method"])] = row
    if len(groups) != 16 or any(set(group) != set(METHODS) for group in groups.values()):
        raise ValueError("expected 16 complete six-method blocks")
    return dict(groups)


def enrich_runs(root: Path, groups: dict[int, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    output = []
    for block, group in groups.items():
        for method, summary in group.items():
            row = dict(summary); row["block"] = block
            mechanism_input = {key: str(value) for key, value in summary.items()}
            mechanism_input["seed"] = str(int(summary["seed"])); mechanism_input["npu_tiles"] = str(int(summary["fixed_k"]))
            mechanism = mechanism_row(root, mechanism_input)
            for field in MECHANISM_FIELDS: row[field] = mechanism[field]
            raw = read_rows(root / summary["attempt_path"] / "results.csv")
            row["output_tokens_mean"] = float(np.mean([int(item["output_tokens"]) for item in raw]))
            actions = [int(item["selected_npu_tiles"]) for item in raw]
            for action in (0, 2, 4, 5): row[f"action_{action}_fraction"] = actions.count(action) / len(actions)
            row["action_switch_fraction"] = sum(left != right for left, right in zip(actions, actions[1:])) / (len(actions) - 1)
            reasons = Counter(item.get("policy_guard_reason", "") for item in raw)
            for reason in ("rate-base", "protect-gpu-from-k2", "high-decoder-gpu-pressure", "hold-k5-hysteresis", "bounded-k5-stepdown"):
                row[f"guard_{reason}_count"] = reasons[reason]
            output.append(row)
    return output


def paired_rows(root: Path, groups: dict[int, dict[str, dict[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pairs = []; agreement = []
    for block, group in sorted(groups.items()):
        fixed = [group[f"fixed-{k}"] for k in (2, 4, 5)]
        raw = {method: read_rows(root / row["attempt_path"] / "results.csv") for method, row in group.items()}
        base = {"block": block, "rate": group["guard"]["rate"], "target_scv": group["guard"]["target_scv"],
                "seed": int(group["guard"]["seed"]), "pattern": group["guard"]["pattern"],
                "rho": group["guard"]["rho"], "trace_hash": group["guard"]["trace_hash"]}
        for policy in POLICIES:
            for metric in METRICS:
                value = float(group[policy][metric]); fixed4 = float(group["fixed-4"][metric])
                best_row = min(fixed, key=lambda row: float(row[metric])); best = float(best_row[metric])
                pairs.append({**base, "policy": policy, "metric": metric, "policy_value": value,
                    "fixed4_value": fixed4, "best_fixed_value": best, "best_fixed_method": best_row["method"],
                    "delta_vs_fixed4": value-fixed4, "pct_vs_fixed4": 100*(value/fixed4-1),
                    "delta_vs_best_fixed": value-best, "pct_vs_best_fixed": 100*(value/best-1)})
            reference = raw["fixed-4"]; compared = raw[policy]
            agreement.append({**base, "policy": policy, "request_count": len(reference),
                "caption_exact_count": sum(a["caption"] == b["caption"] for a, b in zip(compared, reference)),
                "token_exact_count": sum(a["output_tokens"] == b["output_tokens"] for a, b in zip(compared, reference)),
                "mean_token_delta": float(np.mean([int(a["output_tokens"])-int(b["output_tokens"]) for a,b in zip(compared,reference)]))})
    return pairs, agreement


def aggregate_rows(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for rate in ("all", 0.7, 1.3):
        for policy in POLICIES:
            for metric in METRICS:
                selected = [row for row in pairs if row["policy"] == policy and row["metric"] == metric and (rate == "all" or row["rate"] == rate)]
                pct = np.asarray([row["pct_vs_fixed4"] for row in selected]); regret = np.asarray([row["pct_vs_best_fixed"] for row in selected])
                output.append({"rate": rate, "policy": policy, "metric": metric, "trace_count": len(selected),
                    "wins_vs_fixed4": int(sum(row["delta_vs_fixed4"] < 0 for row in selected)),
                    "pct_vs_fixed4_mean": float(pct.mean()), "pct_vs_fixed4_median": float(np.median(pct)),
                    "pct_vs_fixed4_min": float(pct.min()), "pct_vs_fixed4_max": float(pct.max()),
                    "pct_vs_best_fixed_median": float(np.median(regret)), "within_5pct_best_fixed": int(sum(value <= 5 for value in regret))})
    return output


def plot_results(runs: list[dict[str, Any]], pairs: list[dict[str, Any]], figure_dir: Path) -> None:
    colors = {"arrival": "#777777", "rate": "#0072b2", "guard": "#d55e00"}
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for index, metric in enumerate(("e2e_ms_p50", "e2e_ms_p95")):
        axis = axes[0, index]
        for policy, offset in (("arrival",-0.18),("rate",0),("guard",0.18)):
            rows = sorted((row for row in pairs if row["policy"] == policy and row["metric"] == metric), key=lambda row:(row["rate"],row["target_scv"],row["rho"],row["seed"]))
            axis.scatter(np.arange(16)+offset,[row["pct_vs_fixed4"] for row in rows],label=policy,color=colors[policy],s=30)
        axis.axhline(0,color="#555",linewidth=.9); axis.axhline(5,color="#999",linewidth=.8,linestyle="--")
        axis.set_title(metric.replace("_ms_"," ").upper()+" vs fixed k=4"); axis.set_xlabel("held-out trace"); axis.set_ylabel("paired difference (%)"); axis.grid(alpha=.25); axis.legend(frameon=False)
    axis=axes[1,0]; x=np.arange(2); width=.25
    for offset, policy in zip((-width,0,width),POLICIES):
        means=[np.mean([row["selected_npu_tiles_mean"] for row in runs if row["method"]==policy and row["rate"]==rate]) for rate in (0.7,1.3)]
        axis.bar(x+offset,means,width,label=policy,color=colors[policy])
    axis.set_xticks(x,["0.7","1.3"]); axis.set_ylim(0,5); axis.set_xlabel("rate (request/s)"); axis.set_ylabel("mean selected NPU tiles"); axis.set_title("Policy actions"); axis.legend(frameon=False); axis.grid(axis="y",alpha=.25)
    axis=axes[1,1]; fields=("decoder_queue_area_request_s","gpu_subsystem_area_tile_s","npu_subsystem_area_tile_s"); labels=("decoder","GPU","NPU"); x=np.arange(3)
    for offset,policy in zip((-width,0,width),POLICIES):
        values=[]
        for field in fields:
            deltas=[]
            for block in range(16):
                p=next(row for row in runs if int(row["block"])==block and row["method"]==policy); f=next(row for row in runs if int(row["block"])==block and row["method"]=="fixed-4")
                deltas.append(100*(p[field]/f[field]-1) if f[field] else 0)
            values.append(np.median(deltas))
        axis.bar(x+offset,values,width,label=policy,color=colors[policy])
    axis.axhline(0,color="#555",linewidth=.9); axis.set_xticks(x,labels); axis.set_ylabel("median paired area difference (%)"); axis.set_title("Bottleneck consequence"); axis.legend(frameon=False); axis.grid(axis="y",alpha=.25)
    fig.suptitle("P11 held-out rate-aware policy evaluation"); fig.tight_layout(rect=(0,0,1,.97)); figure_dir.mkdir(parents=True,exist_ok=True)
    for suffix in ("png","pdf"): fig.savefig(figure_dir/f"p11_policy_summary.{suffix}",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--root",type=Path,required=True); parser.add_argument("--output-dir",type=Path,required=True); parser.add_argument("--figure-dir",type=Path,required=True); args=parser.parse_args()
    summaries=[numeric(row) for row in read_rows(args.root/"summary.csv")]; groups=group_rows(summaries)
    runs=enrich_runs(args.root,groups); pairs,agreement=paired_rows(args.root,groups); aggregate=aggregate_rows(pairs)
    write_rows(args.output_dir/"p11_run_metrics.csv",runs); write_rows(args.output_dir/"p11_policy_pairs.csv",pairs); write_rows(args.output_dir/"p11_output_agreement.csv",agreement); write_rows(args.output_dir/"p11_aggregate.csv",aggregate)
    plot_results(runs,pairs,args.figure_dir); print(f"analyzed {len(runs)} runs and {len(pairs)} policy-metric pairs")


if __name__ == "__main__": main()
