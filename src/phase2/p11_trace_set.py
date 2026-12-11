"""Create and audit fresh held-out P11 rate/shape traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import ArrivalTrace, generate_arrival_trace, read_trace_csv, write_trace_csv
from phase2.p6b_trace_set import extended_diagnostics, reorder_trace


FORMAT_VERSION = "phase2-p11-heldout-traces-v1"
RATES = (0.7, 1.3)
TARGETS = (1.0, 4.0)
SEEDS = (1313, 1414)
PATTERNS = {"RHO_020": 0.20, "RHO_085": 0.85}
REQUESTS = 120


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def base_trace(target: float, seed: int) -> ArrivalTrace:
    return generate_arrival_trace(requests=REQUESTS, rate=1.0, target_scv=target, seed=seed, match_duration=True)


def make_trace(target: float, seed: int, rho: float, rate: float) -> tuple[ArrivalTrace, ArrivalTrace]:
    source = reorder_trace(base_trace(target, seed), rho)
    trace = ArrivalTrace(
        requests=source.requests, rate=rate, target_scv=source.target_scv,
        seed=source.seed, matched_duration=True, gaps_s=source.gaps_s / rate,
    )
    return trace, source


def create_trace_set(destination: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for rate in RATES:
        for target in TARGETS:
            for seed in SEEDS:
                for pattern, rho in PATTERNS.items():
                    trace, source = make_trace(target, seed, rho, rate)
                    relative = Path(f"rate-{str(rate).replace('.', 'p')}") / f"scv-{format(target, 'g')}" / f"seed-{seed}" / pattern.lower()
                    path = destination / relative / "trace.csv"
                    diagnostics_path = destination / relative / "diagnostics.json"
                    write_trace_csv(trace, path)
                    diagnostics = extended_diagnostics(trace)
                    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
                    records.append({
                        "rate": rate, "target_scv": target, "seed": seed,
                        "pattern": pattern, "rho": rho,
                        "source_trace_hash": source.trace_hash,
                        "trace_path": str(relative / "trace.csv"),
                        "diagnostics_path": str(relative / "diagnostics.json"),
                        "trace_hash": trace.trace_hash,
                        "trace_file_sha256": sha256(path),
                        "diagnostics_file_sha256": sha256(diagnostics_path),
                        **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                    })
    identity = [{key: row[key] for key in (
        "rate", "target_scv", "seed", "pattern", "rho", "source_trace_hash",
        "trace_hash", "trace_file_sha256", "diagnostics_file_sha256",
    )} for row in records]
    manifest = {
        "format_version": FORMAT_VERSION, "rates": RATES, "target_scvs": TARGETS,
        "seeds": SEEDS, "patterns": PATTERNS, "requests": REQUESTS,
        "trace_count": len(records), "development_status": "fresh-held-out",
        "trace_set_hash": hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with (destination / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text()); errors = []
    records = manifest.get("records", [])
    if manifest.get("format_version") != FORMAT_VERSION: errors.append("format version mismatch")
    if len(records) != 16 or manifest.get("trace_count") != 16: errors.append("expected 16 traces")
    if set(manifest.get("seeds", [])) != set(SEEDS): errors.append("fresh seed mismatch")
    seen = set()
    for row in records:
        identity = (float(row["rate"]), float(row["target_scv"]), int(row["seed"]), row["pattern"])
        if identity in seen: errors.append(f"duplicate {identity}")
        seen.add(identity)
        path = root / row["trace_path"]; diagnostics_path = root / row["diagnostics_path"]
        if sha256(path) != row["trace_file_sha256"] or sha256(diagnostics_path) != row["diagnostics_file_sha256"]:
            errors.append(f"file hash mismatch {identity}")
        trace = read_trace_csv(path)
        regenerated, source = make_trace(float(row["target_scv"]), int(row["seed"]), float(row["rho"]), float(row["rate"]))
        if trace.gaps_s.tobytes() != regenerated.gaps_s.tobytes() or trace.trace_hash != row["trace_hash"]:
            errors.append(f"regeneration mismatch {identity}")
        if not np.isclose(trace.realized_rate, float(row["rate"]), atol=1e-12): errors.append(f"rate mismatch {identity}")
        if not np.allclose(trace.gaps_s * float(row["rate"]), source.gaps_s, rtol=0, atol=1e-12): errors.append(f"shape mismatch {identity}")
    return {"valid": not errors, "errors": errors, "trace_count": len(records), "trace_set_hash": manifest.get("trace_set_hash")}


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create"); create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit"); audit.add_argument("--root", type=Path, required=True); audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        result = create_trace_set(args.out); print(json.dumps({"trace_count": result["trace_count"], "trace_set_hash": result["trace_set_hash"]}, indent=2)); return
    result = audit_trace_set(args.root)
    if args.out: args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__":
    main()
