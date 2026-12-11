"""Create block-state exact-gap traces matched on IDC2 but separated on IDC10."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import ArrivalTrace, read_trace_csv, write_trace_csv
from phase2.p6b_trace_set import _idc, extended_diagnostics


FORMAT_VERSION = "phase2-p6b-m2-block-match-v1"
TARGETS = (1.0, 4.0)
SEEDS = (101, 202, 303)
PERSISTENCE_TARGETS = ("MEDIUM", "LONG")
IDC2_TOLERANCE = 0.08
IDC10_MIN_SEPARATION = 0.15


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def block_reorder(source: ArrivalTrace, *, stay: float, noise: float, candidate_seed: int) -> ArrivalTrace:
    rng = np.random.default_rng(candidate_seed)
    count = source.requests - 1
    state = np.empty(count, dtype=int)
    state[0] = int(rng.integers(0, 2))
    for index in range(1, count):
        state[index] = state[index - 1] if rng.random() < stay else 1 - state[index - 1]
    scores = state.astype(float) + noise * rng.normal(size=count)
    ranks = np.empty(count, dtype=int)
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(count)
    gaps = np.sort(source.gaps_s[1:])[ranks]
    return ArrivalTrace(
        requests=source.requests, rate=source.rate, target_scv=source.target_scv,
        seed=source.seed, matched_duration=source.matched_duration,
        gaps_s=np.concatenate(([0.0], gaps)),
    )


def target_records(m1_root: Path, p6_root: Path) -> dict[tuple[float, int, str], dict[str, Any]]:
    m1 = json.loads((m1_root / "manifest.json").read_text())
    p6 = json.loads((p6_root / "manifest.json").read_text())
    output: dict[tuple[float, int, str], dict[str, Any]] = {}
    for row in m1["records"]:
        if row["pattern"] == "RHO_078":
            output[(float(row["target_scv"]), int(row["seed"]), "MEDIUM")] = dict(row, root=str(m1_root))
    for row in p6["records"]:
        if row["pattern"] == "LONG_CORR":
            output[(float(row["target_scv"]), int(row["seed"]), "LONG")] = dict(row, root=str(p6_root))
    return output


def candidate_seed(target: float, seed: int, label: str, index: int) -> int:
    offset = 10_000_000 if label == "MEDIUM" else 20_000_000
    return offset + int(target * 100_000) + seed * 100 + index


def candidates(source: ArrivalTrace, label: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    index = 0
    for stay in np.linspace(0.50, 0.98, 25):
        for noise in (0.05, 0.15, 0.30, 0.60):
            for repetition in range(10):
                seed_value = candidate_seed(source.target_scv, source.seed, label, index)
                trace = block_reorder(source, stay=float(stay), noise=noise, candidate_seed=seed_value)
                output.append({
                    "candidate_index": index, "stay": float(stay), "noise": noise,
                    "candidate_seed": seed_value, "idc_2s": _idc(trace.arrivals_s, 2.0),
                    "idc_10s": _idc(trace.arrivals_s, 10.0), "trace": trace,
                })
                index += 1
    return output


def choose_candidate(rows: list[dict[str, Any]], target_idc2: float, target_idc10: float) -> dict[str, Any]:
    for row in rows:
        row["idc2_relative_error"] = abs(float(row["idc_2s"]) / target_idc2 - 1)
        row["idc10_relative_separation"] = abs(float(row["idc_10s"]) / target_idc10 - 1)
    eligible = [row for row in rows if row["idc2_relative_error"] <= IDC2_TOLERANCE and row["idc10_relative_separation"] >= IDC10_MIN_SEPARATION]
    if not eligible:
        raise RuntimeError("no candidate satisfies frozen IDC2 match and IDC10 separation")
    return min(eligible, key=lambda row: (row["idc2_relative_error"], -row["idc10_relative_separation"], row["candidate_index"]))


def create_trace_set(destination: Path, source_root: Path, m1_root: Path, p6_root: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    source_manifest = json.loads((source_root / "manifest.json").read_text())
    sources = {(float(row["target_scv"]), int(row["seed"])): row for row in source_manifest["records"]}
    targets = target_records(m1_root, p6_root)
    records: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in SEEDS:
            source_path = source_root / sources[(target, seed)]["trace_path"]
            source = read_trace_csv(source_path)
            for label in PERSISTENCE_TARGETS:
                reference = targets[(target, seed, label)]
                reference_trace = read_trace_csv(Path(reference["root"]) / reference["trace_path"])
                target_idc2 = _idc(reference_trace.arrivals_s, 2.0)
                target_idc10 = _idc(reference_trace.arrivals_s, 10.0)
                pool = candidates(source, label)
                selected = choose_candidate(pool, target_idc2, target_idc10)
                trace = selected.pop("trace")
                relative = Path(f"scv-{format(target, 'g')}") / f"seed-{seed}" / label.lower()
                trace_path = destination / relative / "trace.csv"
                diagnostics_path = destination / relative / "diagnostics.json"
                write_trace_csv(trace, trace_path)
                diagnostics = extended_diagnostics(trace)
                diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
                record = {
                    "target_scv": target, "seed": seed, "pattern": f"BLOCK_{label}",
                    "persistence_target": label, "source_trace_path": str(source_path),
                    "source_trace_hash": source.trace_hash,
                    "reference_trace_path": str(Path(reference["root"]) / reference["trace_path"]),
                    "reference_trace_hash": reference_trace.trace_hash,
                    "target_idc_2s": target_idc2, "target_idc_10s": target_idc10,
                    "trace_path": str(relative / "trace.csv"), "diagnostics_path": str(relative / "diagnostics.json"),
                    "trace_hash": trace.trace_hash, "trace_file_sha256": _sha256(trace_path),
                    "diagnostics_file_sha256": _sha256(diagnostics_path),
                    "stay": selected["stay"], "noise": selected["noise"],
                    "candidate_seed": selected["candidate_seed"],
                    "idc2_relative_error": selected["idc2_relative_error"],
                    "idc10_relative_separation": selected["idc10_relative_separation"],
                    **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                }
                records.append(record)
                audit_rows.append({key: value for key, value in selected.items() if key != "trace"} | {
                    "target_scv": target, "seed": seed, "persistence_target": label, "selected": 1,
                    "target_idc_2s": target_idc2, "target_idc_10s": target_idc10,
                })
    identity = [{key: row[key] for key in (
        "target_scv", "seed", "pattern", "source_trace_hash", "reference_trace_hash",
        "trace_hash", "trace_file_sha256", "diagnostics_file_sha256", "candidate_seed",
    )} for row in records]
    set_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION, "trace_count": len(records), "target_scvs": TARGETS,
        "seeds": SEEDS, "persistence_targets": PERSISTENCE_TARGETS,
        "idc2_tolerance": IDC2_TOLERANCE, "idc10_min_separation": IDC10_MIN_SEPARATION,
        "trace_set_hash": set_hash, "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with (destination / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(records)
    with (destination / "selected_candidates.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]), lineterminator="\n"); writer.writeheader(); writer.writerows(audit_rows)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    errors: list[str] = []; comparisons: list[dict[str, Any]] = []
    records = manifest.get("records", [])
    if manifest.get("format_version") != FORMAT_VERSION or len(records) != 12:
        errors.append("manifest version or trace count mismatch")
    for row in records:
        trace_path = root / row["trace_path"]; diagnostics_path = root / row["diagnostics_path"]
        trace = read_trace_csv(trace_path); source = read_trace_csv(row["source_trace_path"])
        if _sha256(trace_path) != row["trace_file_sha256"] or _sha256(diagnostics_path) != row["diagnostics_file_sha256"]:
            errors.append(f"file hash mismatch: {row['trace_path']}")
        if not np.array_equal(np.sort(trace.gaps_s[1:]), np.sort(source.gaps_s[1:])):
            errors.append(f"gap multiset mismatch: {row['trace_path']}")
        regenerated = block_reorder(source, stay=float(row["stay"]), noise=float(row["noise"]), candidate_seed=int(row["candidate_seed"]))
        if trace.gaps_s.tobytes() != regenerated.gaps_s.tobytes():
            errors.append(f"regeneration mismatch: {row['trace_path']}")
        idc2 = _idc(trace.arrivals_s, 2.0); idc10 = _idc(trace.arrivals_s, 10.0)
        error = abs(idc2 / float(row["target_idc_2s"]) - 1)
        separation = abs(idc10 / float(row["target_idc_10s"]) - 1)
        if error > IDC2_TOLERANCE or separation < IDC10_MIN_SEPARATION:
            errors.append(f"descriptor match failure: {row['trace_path']}")
        comparisons.append({
            "target_scv": row["target_scv"], "seed": row["seed"], "persistence_target": row["persistence_target"],
            "target_idc_2s": row["target_idc_2s"], "block_idc_2s": idc2, "idc2_relative_error": error,
            "target_idc_10s": row["target_idc_10s"], "block_idc_10s": idc10, "idc10_relative_separation": separation,
        })
    return {"valid": not errors, "errors": errors, "trace_count": len(records), "comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create"); create.add_argument("--source-root", type=Path, required=True); create.add_argument("--m1-root", type=Path, required=True); create.add_argument("--p6-root", type=Path, required=True); create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit"); audit.add_argument("--root", type=Path, required=True); audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        result = create_trace_set(args.out, args.source_root, args.m1_root, args.p6_root); print(json.dumps({"trace_count": result["trace_count"], "trace_set_hash": result["trace_set_hash"]}, indent=2)); return
    result = audit_trace_set(args.root)
    if args.out: args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__": main()
