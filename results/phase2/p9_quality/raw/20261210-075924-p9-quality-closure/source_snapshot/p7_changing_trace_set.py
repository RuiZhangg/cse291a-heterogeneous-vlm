"""Generate and audit the P7-C quiet-busy-quiet changing traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import ArrivalTrace, generate_arrival_trace, read_trace_csv, trace_diagnostics, write_trace_csv
from phase2.p6b_trace_set import extended_diagnostics, reorder_trace


FORMAT_VERSION = "phase2-p7-changing-traces-v1"
SEEDS = (707, 808, 909)
FAMILIES = {
    "SCV1_PERSISTENCE": ((1.0, 0.20), (1.0, 0.85), (1.0, 0.20)),
    "SCV4_PERSISTENCE": ((4.0, 0.20), (4.0, 0.85), (4.0, 0.20)),
    "JOINT_PRESSURE": ((1.0, 0.20), (4.0, 0.85), (1.0, 0.20)),
}
NOMINAL_SCV = {"SCV1_PERSISTENCE": 1.0, "SCV4_PERSISTENCE": 4.0, "JOINT_PRESSURE": 2.0}
PHASE_REQUESTS = 60
BOUNDARY_GAP_S = 1.0


def _source(scv: float, seed: int) -> ArrivalTrace:
    return generate_arrival_trace(requests=PHASE_REQUESTS, rate=1.0, target_scv=scv, seed=seed, match_duration=True)


def phase_trace(scv: float, rho: float, seed: int) -> ArrivalTrace:
    return reorder_trace(_source(scv, seed), rho)


def changing_trace(family: str, seed: int) -> tuple[ArrivalTrace, list[ArrivalTrace]]:
    phases = FAMILIES[family]
    low = phase_trace(phases[0][0], phases[0][1], seed)
    middle_seed = seed if phases[1][0] == phases[0][0] else seed + 10_000
    middle = phase_trace(phases[1][0], phases[1][1], middle_seed)
    final = ArrivalTrace(**{**low.__dict__, "gaps_s": low.gaps_s.copy()})
    gaps = np.concatenate((low.gaps_s, np.array([BOUNDARY_GAP_S]), middle.gaps_s[1:], np.array([BOUNDARY_GAP_S]), final.gaps_s[1:]))
    trace = ArrivalTrace(requests=3 * PHASE_REQUESTS, rate=1.0, target_scv=NOMINAL_SCV[family], seed=seed, matched_duration=True, gaps_s=gaps)
    return trace, [low, middle, final]


def sha256(path: Path) -> str:
    digest=hashlib.sha256(); digest.update(path.read_bytes()); return digest.hexdigest()


def create_trace_set(destination: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()): raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True); records=[]
    for family in FAMILIES:
        for seed in SEEDS:
            trace, phases = changing_trace(family, seed)
            relative=Path(family.lower())/f"seed-{seed}"; trace_path=destination/relative/"trace.csv"; diagnostics_path=destination/relative/"diagnostics.json"
            write_trace_csv(trace,trace_path); diagnostics=extended_diagnostics(trace); diagnostics_path.write_text(json.dumps(diagnostics,indent=2,sort_keys=True)+"\n")
            phase_rows=[]
            for index, (definition, phase) in enumerate(zip(FAMILIES[family],phases)):
                phase_rows.append({"phase":index+1,"request_start":index*PHASE_REQUESTS,"request_end":(index+1)*PHASE_REQUESTS-1,
                    "scv":definition[0],"rho":definition[1],"trace_hash":phase.trace_hash,"gaps_sha256":hashlib.sha256(phase.gaps_s.tobytes()).hexdigest()})
            records.append({"family":family,"seed":seed,"nominal_scv":NOMINAL_SCV[family],"trace_path":str(relative/"trace.csv"),
                "diagnostics_path":str(relative/"diagnostics.json"),"trace_hash":trace.trace_hash,"trace_file_sha256":sha256(trace_path),
                "diagnostics_file_sha256":sha256(diagnostics_path),"phase_records":phase_rows,**{k:v for k,v in diagnostics.items() if k!="trace_hash"}})
    identity=[{k:r[k] for k in ("family","seed","trace_hash","trace_file_sha256","diagnostics_file_sha256")} for r in records]
    manifest={"format_version":FORMAT_VERSION,"seeds":SEEDS,"families":FAMILIES,"phase_requests":PHASE_REQUESTS,"boundary_gap_s":BOUNDARY_GAP_S,
        "trace_count":len(records),"trace_set_hash":hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest(),"records":records}
    (destination/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    flat=[]
    for row in records: flat.append({k:v for k,v in row.items() if k!="phase_records"})
    with (destination/"manifest.csv").open("w",newline="") as handle: writer=csv.DictWriter(handle,fieldnames=list(flat[0]),lineterminator="\n"); writer.writeheader(); writer.writerows(flat)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest=json.loads((root/"manifest.json").read_text()); errors=[]; records=manifest.get("records",[])
    if manifest.get("format_version")!=FORMAT_VERSION: errors.append("format version mismatch")
    if len(records)!=9 or manifest.get("trace_count")!=9: errors.append("expected nine traces")
    if set(manifest.get("seeds",[]))!={707,808,909}: errors.append("held-out seed mismatch")
    seen=set(); coverage=[]
    for row in records:
        key=(row["family"],int(row["seed"])); seen.add(key); path=root/row["trace_path"]
        if sha256(path)!=row["trace_file_sha256"] or sha256(root/row["diagnostics_path"])!=row["diagnostics_file_sha256"]: errors.append(f"file hash mismatch {key}")
        trace=read_trace_csv(path); regenerated,phases=changing_trace(*key)
        exact_mismatches = int(np.count_nonzero(trace.gaps_s.view(np.uint64) != regenerated.gaps_s.view(np.uint64)))
        max_regeneration_error = float(np.max(np.abs(trace.gaps_s - regenerated.gaps_s)))
        if max_regeneration_error > 1e-12 or trace.trace_hash!=row["trace_hash"]: errors.append(f"regeneration mismatch {key}")
        if trace.requests!=180 or abs(trace.planned_duration_s-179.0)>1e-9: errors.append(f"duration/count mismatch {key}")
        if not np.array_equal(trace.gaps_s[1:60],trace.gaps_s[121:180]): errors.append(f"phase 1/3 repeat mismatch {key}")
        if trace.gaps_s[60]!=BOUNDARY_GAP_S or trace.gaps_s[120]!=BOUNDARY_GAP_S: errors.append(f"boundary mismatch {key}")
        if phases[0].gaps_s.tobytes()!=phases[2].gaps_s.tobytes(): errors.append(f"phase object repeat mismatch {key}")
        coverage.append({"family":key[0],"seed":key[1],"realized_scv":trace_diagnostics(trace)["realized_scv"],"idc_2s":row["idc_2s"],"idc_10s":row["idc_10s"],
            "regeneration_exact_mismatches":exact_mismatches,"regeneration_max_abs_error_s":max_regeneration_error})
    if len(seen)!=9: errors.append("duplicate or missing family/seed")
    return {"valid":not errors,"errors":errors,"trace_count":len(records),"coverage":coverage}


def main() -> None:
    parser=argparse.ArgumentParser(); sub=parser.add_subparsers(dest="command",required=True)
    create=sub.add_parser("create"); create.add_argument("--out",type=Path,required=True)
    audit=sub.add_parser("audit"); audit.add_argument("--root",type=Path,required=True); audit.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.command=="create": result=create_trace_set(args.out); print(json.dumps({"trace_count":result["trace_count"],"trace_set_hash":result["trace_set_hash"]},indent=2)); return
    result=audit_trace_set(args.root)
    if args.out: args.out.write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    print(json.dumps(result,indent=2,sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__=="__main__": main()
