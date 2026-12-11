"""Plan and validate the 54-run P7-C changing-workload matrix."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.p7_stationary_matrix import METHODS, POLICY_PATH, P7Spec, validate_single as validate_stationary_single


PROJECT_ROOT=Path(__file__).resolve().parents[2]
TRACE_ROOT=PROJECT_ROOT/"configs/phase2/p7_changing_traces"
PLAN_FIELDS=("sequence","block","position","config_id","family","seed","method","routing_policy","fixed_k","target_scv","trace_path","trace_hash","realized_scv","idc_2s","idc_10s")


@dataclass(frozen=True)
class ChangingSpec:
    sequence:int; block:int; position:int; config_id:str; family:str; seed:int
    method:str; routing_policy:str; fixed_k:int; target_scv:float
    trace_path:str; trace_hash:str; realized_scv:float; idc_2s:float; idc_10s:float


def matrix_specs(trace_root: str|Path=TRACE_ROOT) -> list[ChangingSpec]:
    root=Path(trace_root); manifest=json.loads((root/"manifest.json").read_text()); records={(r["family"],int(r["seed"])):r for r in manifest["records"]}
    specs=[]; sequence=1; block=0
    for family in ("SCV1_PERSISTENCE","SCV4_PERSISTENCE","JOINT_PRESSURE"):
        seeds=(707,808,909); shift=(list(records).index((family,707))//3)%3; seeds=seeds[shift:]+seeds[:shift]
        for seed in seeds:
            row=records[(family,seed)]; order=METHODS[block%6:]+METHODS[:block%6]
            for position,method in enumerate(order):
                policy="fixed" if method.startswith("fixed-") else method; fixed_k=int(method.split("-")[1]) if method.startswith("fixed-") else 4
                specs.append(ChangingSpec(sequence,block,position,f"{sequence:03d}-{family.lower().replace('_','-')}-seed-{seed}-{method}",family,seed,method,policy,fixed_k,float(row["nominal_scv"]),str(root/row["trace_path"]),row["trace_hash"],float(row["realized_scv"]),float(row["idc_2s"]),float(row["idc_10s"]))); sequence+=1
            block+=1
    return specs


def write_plan(path:str|Path,specs:list[ChangingSpec])->None:
    destination=Path(path); destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("w",newline="") as handle: writer=csv.DictWriter(handle,fieldnames=PLAN_FIELDS,delimiter="\t",lineterminator="\n"); writer.writeheader(); writer.writerows(asdict(s) for s in specs)


def read_plan(path:str|Path)->list[ChangingSpec]:
    with Path(path).open(newline="") as handle: rows=list(csv.DictReader(handle,delimiter="\t"))
    return [ChangingSpec(int(r["sequence"]),int(r["block"]),int(r["position"]),r["config_id"],r["family"],int(r["seed"]),r["method"],r["routing_policy"],int(r["fixed_k"]),float(r["target_scv"]),r["trace_path"],r["trace_hash"],float(r["realized_scv"]),float(r["idc_2s"]),float(r["idc_10s"])) for r in rows]


def p7_spec(spec:ChangingSpec)->P7Spec:
    return P7Spec(spec.sequence,spec.block,spec.position,spec.config_id,spec.seed,spec.target_scv,spec.family,0.0,spec.method,spec.routing_policy,spec.fixed_k,spec.trace_path,spec.trace_hash,spec.realized_scv,spec.idc_2s,spec.idc_10s)


def validate_single(run_dir:str|Path,spec:ChangingSpec,policy_path:str|Path=POLICY_PATH)->dict[str,Any]:
    result=validate_stationary_single(run_dir,p7_spec(spec),policy_path,requests_expected=180,max_tokens=32)
    result["summary"].update({"family":spec.family,"phase_requests":60})
    return result


def _read(path:Path)->list[dict[str,str]]:
    with path.open(newline="") as handle:return list(csv.DictReader(handle))


def validate_matrix(root:str|Path,plan_path:str|Path,policy_path:str|Path=POLICY_PATH)->dict[str,Any]:
    run_root=Path(root); specs=read_plan(plan_path); errors=[]; summaries=[]; selected={}
    if len(specs)!=54 or len({s.config_id for s in specs})!=54: errors.append("plan is not 54 unique configurations")
    positions={m:[s.position for s in specs if s.method==m] for m in METHODS}
    if any(max(Counter(v).values())-min(Counter(v).values())>1 for v in positions.values()): errors.append("method positions are unbalanced")
    for spec in specs:
        valid=[]
        for attempt in sorted((run_root/"configs"/spec.config_id).glob("attempt-*")):
            result=validate_single(attempt,spec,policy_path)
            if result["valid"]:valid.append((attempt,result))
        if not valid:errors.append(f"{spec.config_id}: no valid attempt");continue
        attempt,result=valid[-1];selected[spec.config_id]=(attempt,result);summary=dict(result["summary"]);summary["attempt_path"]=str(attempt.relative_to(run_root));summaries.append(summary)
    complete=0
    for block in range(9):
        group=[s for s in specs if s.block==block]
        if len(group)!=6 or {s.method for s in group}!=set(METHODS):errors.append(f"block {block}: invalid membership");continue
        if any(s.config_id not in selected for s in group):continue
        paired=None
        for spec in group:
            rows=_read(selected[spec.config_id][0]/"results.csv"); current=([r["frame_id"] for r in rows],[r["planned_arrival_s"] for r in rows])
            if paired is None:paired=current
            elif current!=paired:errors.append(f"block {block}: frames/arrivals differ")
        complete+=1
    return {"valid":not errors and len(summaries)==54 and complete==9,"errors":errors,"valid_configurations":len(summaries),"valid_blocks":complete,"summaries":summaries}


def _json(path:Path,value:Any)->None:path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")
def _rows(path:Path,rows:list[dict[str,Any]])->None:
    fields=sorted({k for r in rows for k in r});path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as handle:writer=csv.DictWriter(handle,fieldnames=fields,lineterminator="\n");writer.writeheader();writer.writerows(rows)


def main()->None:
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest="command",required=True)
    plan=sub.add_parser("plan");plan.add_argument("--trace-root",default=str(TRACE_ROOT));plan.add_argument("--out",required=True)
    single=sub.add_parser("validate-single");single.add_argument("--run-dir",required=True);single.add_argument("--plan",required=True);single.add_argument("--config-id",required=True);single.add_argument("--policy",default=str(POLICY_PATH));single.add_argument("--out",required=True)
    matrix=sub.add_parser("validate-matrix");matrix.add_argument("--root",required=True);matrix.add_argument("--plan",required=True);matrix.add_argument("--policy",default=str(POLICY_PATH));matrix.add_argument("--validation-out",required=True);matrix.add_argument("--summary-out",required=True)
    args=parser.parse_args()
    if args.command=="plan":specs=matrix_specs(args.trace_root);write_plan(args.out,specs);print(f"wrote {len(specs)} configurations");return
    if args.command=="validate-single":
        matches=[s for s in read_plan(args.plan) if s.config_id==args.config_id]
        if len(matches)!=1:raise SystemExit(f"expected one spec, found {len(matches)}")
        result=validate_single(args.run_dir,matches[0],args.policy);_json(Path(args.out),result);print(json.dumps(result,indent=2,sort_keys=True));
        if not result["valid"]:raise SystemExit(1)
        return
    result=validate_matrix(args.root,args.plan,args.policy);public={k:v for k,v in result.items() if k!="summaries"};_json(Path(args.validation_out),public);_rows(Path(args.summary_out),result["summaries"]);print(json.dumps(public,indent=2,sort_keys=True))
    if not result["valid"]:raise SystemExit(1)


if __name__=="__main__":main()
