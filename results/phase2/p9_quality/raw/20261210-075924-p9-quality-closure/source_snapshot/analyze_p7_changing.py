"""Whole-run, per-phase, and recovery analysis for P7-C."""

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
from phase2.p7_stationary_matrix import METHODS


POLICIES=("arrival","queue")
METRICS=("e2e_ms_p50","e2e_ms_p95","external_ttft_ms_p50","external_ttft_ms_p95")


def read_rows(path:Path)->list[dict[str,str]]:
    with path.open(newline="") as handle:return list(csv.DictReader(handle))


def write_rows(path:Path,rows:list[dict[str,Any]])->None:
    path.parent.mkdir(parents=True,exist_ok=True);fields=sorted({k for r in rows for k in r})
    with path.open("w",newline="") as handle:w=csv.DictWriter(handle,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)


def numeric(row:dict[str,str])->dict[str,Any]:
    out=dict(row)
    for k,v in row.items():
        try:out[k]=float(v)
        except (ValueError,TypeError):pass
    return out


def groups(rows:list[dict[str,Any]])->dict[int,dict[str,dict[str,Any]]]:
    out:dict[int,dict[str,dict[str,Any]]]=defaultdict(dict)
    for row in rows:out[int(row["block"])][row["method"]]=row
    if len(out)!=9 or any(set(v)!=set(METHODS) for v in out.values()):raise ValueError("expected nine complete blocks")
    return dict(out)


def stats(values:list[float],prefix:str)->dict[str,float]:
    a=np.asarray(values,dtype=float);return {f"{prefix}_mean":float(a.mean()),f"{prefix}_p50":float(np.percentile(a,50)),f"{prefix}_p95":float(np.percentile(a,95)),f"{prefix}_max":float(a.max())}


def phase_metrics(root:Path,grouped:dict[int,dict[str,dict[str,Any]]])->tuple[list[dict[str,Any]],dict[tuple[int,str],list[dict[str,str]]]]:
    output=[];raw_cache={}
    for block,group in grouped.items():
        for method,summary in group.items():
            attempt=root/summary["attempt_path"];requests=read_rows(attempt/"results.csv");tiles=read_rows(attempt/"tiles.csv");raw_cache[(block,method)]=requests
            for phase,start in enumerate((0,60,120),1):
                selected=requests[start:start+60];ids=set(range(start,start+60));selected_tiles=[r for r in tiles if int(r["request_id"]) in ids]
                row={"block":block,"family":summary["family"],"seed":int(summary["seed"]),"method":method,"phase":phase,"trace_hash":summary["trace_hash"]}
                for metric in ("e2e_ms","external_ttft_ms","decoder_wait_ms","vision_total_ms"):row.update(stats([float(r[metric]) for r in selected],metric))
                dq=[(float(r["join_ready_s"]),float(r["decode_start_s"])) for r in selected];row["decoder_queue_area_request_s"],row["decoder_queue_longest_busy_s"]=interval_area_and_longest(dq)
                for device in ("GPU","NPU"):
                    chosen=[r for r in selected_tiles if r["actual_device"]==device];intervals=[(float(r["enqueue_s"]),float(r["end_s"])) for r in chosen]
                    area,longest=interval_area_and_longest(intervals);row[f"{device.lower()}_subsystem_area_tile_s"]=area;row[f"{device.lower()}_subsystem_longest_busy_s"]=longest
                actions=[int(r["selected_npu_tiles"]) for r in selected];row["selected_k_mean"]=float(np.mean(actions));row["action_0_count"]=actions.count(0);row["action_4_count"]=actions.count(4);row["action_5_count"]=actions.count(5)
                row["first10_k_mean"]=float(np.mean(actions[:10]));row["last10_k_mean"]=float(np.mean(actions[-10:]));output.append(row)
    return output,raw_cache


def policy_pairs(grouped:dict[int,dict[str,dict[str,Any]]])->list[dict[str,Any]]:
    out=[]
    for block,group in grouped.items():
        fixed=[group[f"fixed-{k}"] for k in (0,2,4,5)]
        for policy in POLICIES:
            for metric in METRICS:
                value=float(group[policy][metric]);base=float(group["fixed-4"][metric]);best=min(fixed,key=lambda r:float(r[metric]))
                out.append({"block":block,"family":group[policy]["family"],"seed":int(group[policy]["seed"]),"policy":policy,"metric":metric,"policy_value":value,"fixed4_value":base,
                    "best_fixed_method":best["method"],"best_fixed_value":float(best[metric]),"pct_vs_fixed4":100*(value/base-1),"pct_vs_best_fixed":100*(value/float(best[metric])-1)})
    return out


def recovery_rows(phases:list[dict[str,Any]],raw:dict[tuple[int,str],list[dict[str,str]]])->list[dict[str,Any]]:
    idx={(int(r["block"]),r["method"],int(r["phase"])):r for r in phases};out=[]
    for block,method in sorted({(int(r["block"]),r["method"]) for r in phases}):
        first=idx[(block,method,1)];final=idx[(block,method,3)];requests=raw[(block,method)];boundary=requests[120]
        row={"block":block,"family":first["family"],"seed":first["seed"],"method":method,
            "boundary_gpu_tiles_outstanding":int(boundary["policy_gpu_tiles_outstanding"]),"boundary_npu_tiles_outstanding":int(boundary["policy_npu_tiles_outstanding"]),"boundary_decoder_requests_outstanding":int(boundary["policy_decoder_requests_outstanding"])}
        for metric in METRICS+(("decoder_queue_area_request_s",)):
            a=float(first[metric]);b=float(final[metric]);row[f"phase1_{metric}"]=a;row[f"phase3_{metric}"]=b;row[f"phase3_minus_phase1_{metric}"]=b-a;row[f"phase3_pct_phase1_{metric}"]=100*(b/a-1) if a else 0
        out.append(row)
    return out


def aggregate(pairs:list[dict[str,Any]])->list[dict[str,Any]]:
    out=[]
    for policy in POLICIES:
        for metric in METRICS:
            rows=[r for r in pairs if r["policy"]==policy and r["metric"]==metric];v=np.asarray([r["pct_vs_fixed4"] for r in rows])
            out.append({"policy":policy,"metric":metric,"traces":len(rows),"wins_vs_fixed4":sum(x<0 for x in v),"pct_vs_fixed4_median":float(np.median(v)),"pct_vs_fixed4_mean":float(np.mean(v)),"pct_vs_fixed4_min":float(v.min()),"pct_vs_fixed4_max":float(v.max())})
    return out


def output_agreement(grouped:dict[int,dict[str,dict[str,Any]]],raw:dict[tuple[int,str],list[dict[str,str]]])->list[dict[str,Any]]:
    out=[]
    for block,group in grouped.items():
        ref=raw[(block,"fixed-4")]
        for policy in POLICIES:
            rows=raw[(block,policy)];out.append({"block":block,"family":group[policy]["family"],"seed":int(group[policy]["seed"]),"policy":policy,"request_count":180,
                "caption_exact_count":sum(a["caption"]==b["caption"] for a,b in zip(rows,ref)),"token_exact_count":sum(a["output_tokens"]==b["output_tokens"] for a,b in zip(rows,ref)),
                "mean_token_delta":float(np.mean([int(a["output_tokens"])-int(b["output_tokens"]) for a,b in zip(rows,ref)]))})
    return out


def plot(phases:list[dict[str,Any]],pairs:list[dict[str,Any]],recovery:list[dict[str,Any]],figure_dir:Path)->None:
    fig,axes=plt.subplots(2,2,figsize=(12,8.5));colors={"arrival":"#0072b2","queue":"#d55e00"}
    for j,metric in enumerate(("e2e_ms_p50","e2e_ms_p95")):
        ax=axes[0,j]
        for policy,offset in (("arrival",-.12),("queue",.12)):
            r=sorted([x for x in pairs if x["policy"]==policy and x["metric"]==metric],key=lambda x:(x["family"],x["seed"]));ax.scatter(np.arange(9)+offset,[x["pct_vs_fixed4"] for x in r],label=policy,color=colors[policy],s=38)
        ax.axhline(0,color="#555",lw=.9);ax.set_title(metric.replace("_ms_"," ").upper()+" vs fixed k=4");ax.set_ylabel("whole-run paired difference (%)");ax.set_xlabel("changing trace");ax.grid(alpha=.25);ax.legend(frameon=False)
    ax=axes[1,0];x=np.arange(3);width=.35
    for policy,offset in (("arrival",-width/2),("queue",width/2)):
        vals=[]
        for phase in (1,2,3):
            selected=[r for r in phases if r["method"]==policy and r["phase"]==phase];base={(r["block"],r["phase"]):r for r in phases if r["method"]=="fixed-4"};vals.append(float(np.median([100*(r["e2e_ms_p50"]/base[(r["block"],phase)]["e2e_ms_p50"]-1) for r in selected])))
        ax.bar(x+offset,vals,width,label=policy,color=colors[policy])
    ax.axhline(0,color="#555",lw=.9);ax.set_xticks(x,["quiet 1","busy","quiet 2"]);ax.set_ylabel("median E2E p50 difference (%)");ax.set_title("Per-phase adaptation");ax.legend(frameon=False);ax.grid(axis="y",alpha=.25)
    ax=axes[1,1]
    for method,color in (("fixed-4","#666666"),("arrival",colors["arrival"]),("queue",colors["queue"])):
        rows=[r for r in recovery if r["method"]==method];ax.scatter([r["boundary_decoder_requests_outstanding"]+r["boundary_npu_tiles_outstanding"] for r in rows],[r["phase3_pct_phase1_external_ttft_ms_p95"] for r in rows],label=method,color=color,s=42)
    ax.axhline(0,color="#555",lw=.9);ax.set_xlabel("decoder requests + NPU tiles outstanding at phase 3 boundary");ax.set_ylabel("repeated quiet-phase TTFT p95 change (%)");ax.set_title("Inherited backlog and recovery");ax.set_yscale("symlog",linthresh=5);ax.grid(alpha=.25);ax.legend(frameon=False)
    fig.suptitle("P7-C held-out changing-workload evaluation");fig.tight_layout(rect=(0,0,1,.97));figure_dir.mkdir(parents=True,exist_ok=True)
    for suffix in ("png","pdf"):fig.savefig(figure_dir/f"p7_changing_policy_summary.{suffix}",dpi=220,bbox_inches="tight")
    plt.close(fig)


def main()->None:
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--output-dir",type=Path,required=True);p.add_argument("--figure-dir",type=Path,required=True);a=p.parse_args()
    summary=[numeric(r) for r in read_rows(a.root/"summary.csv")];grouped=groups(summary);phases,raw=phase_metrics(a.root,grouped);pairs=policy_pairs(grouped);recovery=recovery_rows(phases,raw);agreement=output_agreement(grouped,raw)
    write_rows(a.output_dir/"p7_changing_phase_metrics.csv",phases);write_rows(a.output_dir/"p7_changing_policy_pairs.csv",pairs);write_rows(a.output_dir/"p7_changing_recovery.csv",recovery);write_rows(a.output_dir/"p7_changing_aggregate.csv",aggregate(pairs));write_rows(a.output_dir/"p7_changing_output_agreement.csv",agreement);plot(phases,pairs,recovery,a.figure_dir)
    print(f"analyzed {len(summary)} runs, {len(phases)} phase rows, and {len(recovery)} recovery comparisons")


if __name__=="__main__":main()
