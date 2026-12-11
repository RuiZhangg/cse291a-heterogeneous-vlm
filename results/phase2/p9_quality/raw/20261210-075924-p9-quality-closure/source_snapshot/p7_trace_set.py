"""Create and audit the held-out stationary traces for P7 policy evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import generate_arrival_trace, read_trace_csv, trace_diagnostics, write_trace_csv
from phase2.p6b_trace_set import extended_diagnostics, reorder_trace


FORMAT_VERSION = "phase2-p7-stationary-traces-v1"
TARGETS = (1.0, 4.0)
SEEDS = (404, 505, 606)
RHO_LEVELS = {"RHO_020": 0.20, "RHO_078": 0.78, "RHO_085": 0.85}
DEVELOPMENT_SEEDS = {101, 202, 303}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_trace(target: float, seed: int):
    return generate_arrival_trace(
        requests=120, rate=1.0, target_scv=target, seed=seed,
        match_duration=True,
    )


def create_trace_set(destination: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in SEEDS:
            source = source_trace(target, seed)
            for pattern, rho in RHO_LEVELS.items():
                trace = reorder_trace(source, rho)
                relative = Path(f"scv-{format(target, 'g')}") / f"seed-{seed}" / pattern.lower()
                trace_path = destination / relative / "trace.csv"
                diagnostics_path = destination / relative / "diagnostics.json"
                write_trace_csv(trace, trace_path)
                diagnostics = extended_diagnostics(trace)
                diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
                records.append({
                    "target_scv": target, "seed": seed, "pattern": pattern,
                    "rho": rho, "source_trace_hash": source.trace_hash,
                    "trace_path": str(relative / "trace.csv"),
                    "diagnostics_path": str(relative / "diagnostics.json"),
                    "trace_hash": trace.trace_hash,
                    "trace_file_sha256": sha256(trace_path),
                    "diagnostics_file_sha256": sha256(diagnostics_path),
                    **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                })
    identity = [{key: row[key] for key in (
        "target_scv", "seed", "pattern", "rho", "source_trace_hash",
        "trace_hash", "trace_file_sha256", "diagnostics_file_sha256",
    )} for row in records]
    set_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION, "requests": 120, "rate": 1.0,
        "target_scvs": TARGETS, "seeds": SEEDS, "rho_levels": RHO_LEVELS,
        "trace_count": len(records), "trace_set_hash": set_hash,
        "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with (destination / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    records = manifest.get("records", [])
    errors: list[str] = []
    if manifest.get("format_version") != FORMAT_VERSION:
        errors.append("format version mismatch")
    if len(records) != 18 or manifest.get("trace_count") != 18:
        errors.append("expected 18 traces")
    if set(manifest.get("seeds", [])) & DEVELOPMENT_SEEDS:
        errors.append("evaluation seeds overlap policy-development seeds")
    identities: set[tuple[float, int, str]] = set()
    coverage: list[dict[str, Any]] = []
    groups: dict[tuple[float, int], list[dict[str, Any]]] = {}
    for row in records:
        identity = (float(row["target_scv"]), int(row["seed"]), row["pattern"])
        if identity in identities:
            errors.append(f"duplicate trace identity {identity}")
        identities.add(identity)
        path = root / row["trace_path"]
        diagnostics_path = root / row["diagnostics_path"]
        if sha256(path) != row["trace_file_sha256"] or sha256(diagnostics_path) != row["diagnostics_file_sha256"]:
            errors.append(f"file hash mismatch for {row['trace_path']}")
        trace = read_trace_csv(path)
        source = source_trace(identity[0], identity[1])
        if trace.trace_hash != row["trace_hash"]:
            errors.append(f"trace hash mismatch for {identity}")
        if not np.array_equal(np.sort(trace.gaps_s[1:]), np.sort(source.gaps_s[1:])):
            errors.append(f"gap multiset mismatch for {identity}")
        regenerated = reorder_trace(source, float(row["rho"]))
        if trace.gaps_s.tobytes() != regenerated.gaps_s.tobytes():
            errors.append(f"nondeterministic regeneration for {identity}")
        basic = trace_diagnostics(trace)
        if abs(float(basic["realized_scv"]) - float(row["realized_scv"])) > 1e-12:
            errors.append(f"diagnostics mismatch for {identity}")
        groups.setdefault(identity[:2], []).append(row)
    for key, group in sorted(groups.items()):
        if {row["pattern"] for row in group} != set(RHO_LEVELS):
            errors.append(f"incomplete persistence group {key}")
            continue
        coverage.append({
            "target_scv": key[0], "seed": key[1],
            "idc_2s_min": min(float(row["idc_2s"]) for row in group),
            "idc_2s_max": max(float(row["idc_2s"]) for row in group),
            "idc_10s_min": min(float(row["idc_10s"]) for row in group),
            "idc_10s_max": max(float(row["idc_10s"]) for row in group),
        })
    return {"valid": not errors, "errors": errors, "trace_count": len(records), "coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create"); create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit"); audit.add_argument("--root", type=Path, required=True); audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        result = create_trace_set(args.out)
        print(json.dumps({"trace_count": result["trace_count"], "trace_set_hash": result["trace_set_hash"]}, indent=2)); return
    result = audit_trace_set(args.root)
    if args.out: args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__": main()
