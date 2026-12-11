"""Post-run P11 diagnostics: direct policy contrasts and guard activation."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95")
POLICIES = ("arrival", "rate", "guard")
COMPARISONS = (("rate", "arrival"), ("guard", "rate"), ("guard", "arrival"))
MECHANISM_FIELDS = ("decoder_queue_area_request_s", "gpu_subsystem_area_tile_s", "npu_subsystem_area_tile_s", "post_last_arrival_drain_s")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n"); writer.writeheader(); writer.writerows(rows)


def direct_rows(runs: list[dict[str, str]]) -> list[dict[str, Any]]:
    index = {(int(float(row["block"])), row["method"]): row for row in runs}; output = []
    for block in range(16):
        for first, second in COMPARISONS:
            left, right = index[(block, first)], index[(block, second)]
            base = {"block": block, "rate": float(left["rate"]), "target_scv": float(left["target_scv"]),
                    "rho": float(left["rho"]), "seed": int(float(left["seed"])), "first": first, "second": second}
            for metric in METRICS:
                a, b = float(left[metric]), float(right[metric])
                output.append({**base, "metric": metric, "first_value": a, "second_value": b,
                               "delta": a-b, "pct_first_vs_second": 100*(a/b-1)})
    return output


def direct_aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output=[]
    for first,second in COMPARISONS:
        for rate in ("all",0.7,1.3):
            for metric in METRICS:
                selected=[row for row in rows if row["first"]==first and row["second"]==second and row["metric"]==metric and (rate=="all" or row["rate"]==rate)]
                if not selected:
                    continue
                values=np.asarray([row["pct_first_vs_second"] for row in selected])
                output.append({"first":first,"second":second,"rate":rate,"metric":metric,"trace_count":len(selected),
                    "wins":int(sum(value<0 for value in values)),"pct_mean":float(values.mean()),"pct_median":float(np.median(values)),
                    "pct_min":float(values.min()),"pct_max":float(values.max())})
    return output


def shape_rows(pairs: list[dict[str, str]]) -> list[dict[str, Any]]:
    output=[]
    for rate in (0.7,1.3):
        for scv in (1.0,4.0):
            for rho in (0.2,0.85):
                for policy in POLICIES:
                    for metric in ("e2e_ms_p50","e2e_ms_p95"):
                        selected=[row for row in pairs if row["policy"]==policy and row["metric"]==metric and float(row["rate"])==rate and float(row["target_scv"])==scv and abs(float(row["rho"])-rho)<1e-9]
                        values=np.asarray([float(row["pct_vs_fixed4"]) for row in selected])
                        output.append({"rate":rate,"target_scv":scv,"rho":rho,"policy":policy,"metric":metric,
                            "seed_count":len(values),"pct_vs_fixed4_mean":float(values.mean()),"pct_vs_fixed4_min":float(values.min()),"pct_vs_fixed4_max":float(values.max())})
    return output


def action_rows(runs: list[dict[str, str]]) -> list[dict[str, Any]]:
    output=[]; reasons=("guard_rate-base_count","guard_protect-gpu-from-k2_count","guard_high-decoder-gpu-pressure_count","guard_hold-k5-hysteresis_count","guard_bounded-k5-stepdown_count")
    for policy in POLICIES:
        for rate in (0.7,1.3):
            selected=[row for row in runs if row["method"]==policy and float(row["rate"])==rate]; requests=120*len(selected)
            counts={k:int(round(sum(float(row[f"action_{k}_fraction"])*120 for row in selected))) for k in (0,2,4,5)}
            switches=np.asarray([float(row["action_switch_fraction"]) for row in selected]); overhead=np.asarray([float(row["policy_overhead_ms_p95"]) for row in selected])
            item={"policy":policy,"rate":rate,"trace_count":len(selected),"request_count":requests,
                **{f"action_{k}_count":count for k,count in counts.items()},
                "mean_selected_k":sum(k*count for k,count in counts.items())/requests,
                "switch_fraction_mean":float(switches.mean()),"switch_fraction_median":float(np.median(switches)),"switch_fraction_max":float(switches.max()),
                "traces_switch_over_25pct":int(sum(value>0.25 for value in switches)),
                "policy_overhead_p95_ms_median":float(np.median(overhead)),"policy_overhead_p95_ms_max":float(overhead.max())}
            for reason in reasons: item[reason]=int(round(sum(float(row[reason]) for row in selected)))
            output.append(item)
    return output


def mechanism_rows(runs: list[dict[str, str]]) -> list[dict[str, Any]]:
    index={(int(float(row["block"])),row["method"]):row for row in runs}; output=[]
    for block in range(16):
        for first,second in (("arrival","fixed-4"),("rate","fixed-4"),("guard","fixed-4"),("guard","rate")):
            left,right=index[(block,first)],index[(block,second)]
            for field in MECHANISM_FIELDS:
                a,b=float(left[field]),float(right[field]); output.append({"block":block,"rate":float(left["rate"]),"target_scv":float(left["target_scv"]),"rho":float(left["rho"]),"seed":int(float(left["seed"])),"first":first,"second":second,"field":field,"first_value":a,"second_value":b,"delta":a-b,"pct_first_vs_second":100*(a/b-1) if abs(b)>1e-12 else ""})
    return output


def plot(shape: list[dict[str, Any]], direct: list[dict[str, Any]], actions: list[dict[str, Any]], figure_dir: Path) -> None:
    colors={"arrival":"#777777","rate":"#0072b2","guard":"#d55e00"}; fig,axes=plt.subplots(2,2,figsize=(13,8.5))
    labels=[]
    for rate in (0.7,1.3):
        for scv in (1.,4.):
            for rho in (.2,.85): labels.append(f"{rate:g}/{scv:g}/{rho:.2f}")
    for axis,metric in zip(axes[0],("e2e_ms_p50","e2e_ms_p95")):
        for policy in POLICIES:
            rows=[next(row for row in shape if row["rate"]==rate and row["target_scv"]==scv and row["rho"]==rho and row["policy"]==policy and row["metric"]==metric) for rate in (0.7,1.3) for scv in (1.,4.) for rho in (.2,.85)]
            axis.plot(range(8),[row["pct_vs_fixed4_mean"] for row in rows],marker="o",label=policy,color=colors[policy])
        axis.axhline(0,color="#555",linewidth=.9); axis.axhline(5,color="#999",linestyle="--",linewidth=.8); axis.set_xticks(range(8),labels,rotation=35,ha="right"); axis.set_ylabel("two-seed mean difference (%)"); axis.set_title(metric.replace("_ms_"," ").upper()+" vs fixed k=4"); axis.grid(alpha=.25); axis.legend(frameon=False)
    axis=axes[1,0]; x=np.arange(4); width=.22
    for offset,(first,second,color) in zip((-width,0,width),(('rate','arrival','#0072b2'),('guard','rate','#d55e00'),('guard','arrival','#009e73'))):
        vals=[]
        for rate in (.7,1.3):
            for metric in ('e2e_ms_p50','e2e_ms_p95'):
                selected=[row["pct_first_vs_second"] for row in direct if row["first"]==first and row["second"]==second and row["rate"]==rate and row["metric"]==metric]
                vals.append(float(np.median(selected)))
        axis.bar(x+offset,vals,width,label=f"{first} vs {second}",color=color)
    axis.axhline(0,color="#555",linewidth=.9); axis.set_xticks(x,["0.7 p50","0.7 p95","1.3 p50","1.3 p95"],rotation=20); axis.set_ylabel("median direct difference (%)"); axis.set_title("Direct policy comparison"); axis.legend(frameon=False); axis.grid(axis="y",alpha=.25)
    axis=axes[1,1]; guard=[row for row in actions if row["policy"]=="guard"]
    x=np.arange(2); protected=[row["guard_protect-gpu-from-k2_count"] for row in guard]; high=[row["guard_high-decoder-gpu-pressure_count"] for row in guard]
    axis.bar(x-.18,protected,.36,label="k2 to k4 protection",color="#d55e00"); axis.bar(x+.18,high,.36,label="k4 to k5 trigger",color="#cc79a7")
    axis.set_xticks(x,["0.7","1.3"]); axis.set_xlabel("rate (request/s)"); axis.set_ylabel("requests"); axis.set_title("Guard activation (960 requests/rate)"); axis.legend(frameon=False); axis.grid(axis="y",alpha=.25)
    fig.suptitle("P11 policy behavior and direct comparisons"); fig.tight_layout(rect=(0,0,1,.97)); figure_dir.mkdir(parents=True,exist_ok=True)
    for suffix in ("png","pdf"): fig.savefig(figure_dir/f"p11_policy_deep_dive.{suffix}",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--analysis-dir",type=Path,required=True); parser.add_argument("--figure-dir",type=Path,required=True); args=parser.parse_args()
    runs=read_rows(args.analysis_dir/"p11_run_metrics.csv"); pairs=read_rows(args.analysis_dir/"p11_policy_pairs.csv")
    direct=direct_rows(runs); aggregate=direct_aggregate(direct); shape=shape_rows(pairs); actions=action_rows(runs); mechanism=mechanism_rows(runs)
    write_rows(args.analysis_dir/"p11_direct_policy_pairs.csv",direct); write_rows(args.analysis_dir/"p11_direct_policy_aggregate.csv",aggregate); write_rows(args.analysis_dir/"p11_shape_summary.csv",shape); write_rows(args.analysis_dir/"p11_action_summary.csv",actions); write_rows(args.analysis_dir/"p11_mechanism_pairs.csv",mechanism)
    plot(shape,direct,actions,args.figure_dir); print(f"wrote {len(direct)} direct comparisons, {len(shape)} shape rows, and {len(mechanism)} mechanism pairs")


if __name__=="__main__": main()
