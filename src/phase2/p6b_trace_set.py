"""Generate and audit the four new exact-gap P6B-M1 persistence levels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import ArrivalTrace, read_trace_csv, trace_diagnostics, write_trace_csv


FORMAT_VERSION = "phase2-p6b-m1-traces-v1"
RHO_LEVELS = {"RHO_020": 0.20, "RHO_065": 0.65, "RHO_078": 0.78, "RHO_085": 0.85}
TARGETS = (1.0, 4.0)
SEEDS = (101, 202, 303)
IDC_WINDOWS = (2.0, 10.0)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _latent_seed(source: ArrivalTrace) -> int:
    """Use one innovation stream per source so rho is the only intervention."""

    return 2_000_000 + source.seed * 1000 + int(round(source.target_scv * 100))


def reorder_trace(source: ArrivalTrace, rho: float) -> ArrivalTrace:
    if not 0 < rho < 1:
        raise ValueError("rho must be strictly between zero and one")
    rng = np.random.default_rng(_latent_seed(source))
    count = source.requests - 1
    innovations = rng.normal(size=count)
    scores = np.empty(count, dtype=float)
    scores[0] = innovations[0]
    scale = np.sqrt(1 - rho * rho)
    for index in range(1, count):
        scores[index] = rho * scores[index - 1] + scale * innovations[index]
    ranks = np.empty(count, dtype=int)
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(count)
    gaps = np.sort(source.gaps_s[1:])[ranks]
    return ArrivalTrace(
        requests=source.requests, rate=source.rate,
        target_scv=source.target_scv, seed=source.seed,
        matched_duration=source.matched_duration,
        gaps_s=np.concatenate(([0.0], gaps)),
    )


def _idc(arrivals: np.ndarray, window: float) -> float:
    estimates: list[float] = []
    duration = float(arrivals[-1])
    for fraction in (0.0, 0.25, 0.5, 0.75):
        edges = np.arange(fraction * window, duration + window, window)
        if len(edges) < 3:
            continue
        counts, _ = np.histogram(arrivals, bins=edges)
        if counts.mean() > 0:
            estimates.append(float(counts.var(ddof=0) / counts.mean()))
    return float(np.mean(estimates))


def extended_diagnostics(trace: ArrivalTrace) -> dict[str, Any]:
    result = trace_diagnostics(trace, windows_s=(0.5, 1.0, 2.0, 5.0, 10.0))
    for window in IDC_WINDOWS:
        result[f"idc_{int(window)}s"] = _idc(trace.arrivals_s, window)
    return result


def source_records(root: Path) -> dict[tuple[float, int], dict[str, Any]]:
    manifest = json.loads((root / "manifest.json").read_text())
    return {(float(row["target_scv"]), int(row["seed"])): row for row in manifest["records"]}


def create_trace_set(destination: Path, source_root: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    sources = source_records(source_root)
    records: list[dict[str, Any]] = []
    for target in TARGETS:
        for seed in SEEDS:
            source_record = sources[(target, seed)]
            source_path = source_root / source_record["trace_path"]
            source = read_trace_csv(source_path)
            for pattern, rho in RHO_LEVELS.items():
                trace = reorder_trace(source, rho)
                relative = Path(f"scv-{format(target, 'g')}") / f"seed-{seed}" / pattern.lower()
                trace_path = destination / relative / "trace.csv"
                diagnostics_path = destination / relative / "diagnostics.json"
                write_trace_csv(trace, trace_path)
                diagnostics = extended_diagnostics(trace)
                diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
                records.append({
                    "target_scv": target, "seed": seed, "pattern": pattern, "rho": rho,
                    "source_trace_path": str(source_path), "source_trace_hash": source.trace_hash,
                    "trace_path": str(relative / "trace.csv"),
                    "diagnostics_path": str(relative / "diagnostics.json"),
                    "trace_hash": trace.trace_hash,
                    "trace_file_sha256": _sha256(trace_path),
                    "diagnostics_file_sha256": _sha256(diagnostics_path),
                    **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                })
    identity = [{key: row[key] for key in (
        "target_scv", "seed", "pattern", "rho", "source_trace_hash",
        "trace_hash", "trace_file_sha256", "diagnostics_file_sha256",
    )} for row in records]
    set_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION, "rho_levels": RHO_LEVELS,
        "target_scvs": TARGETS, "seeds": SEEDS, "trace_count": len(records),
        "source_root": str(source_root), "trace_set_hash": set_hash,
        "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    with (destination / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(records)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    errors: list[str] = []
    records = manifest.get("records", [])
    if manifest.get("format_version") != FORMAT_VERSION:
        errors.append("format version mismatch")
    if len(records) != 24 or manifest.get("trace_count") != 24:
        errors.append("expected 24 traces")
    groups: dict[tuple[float, int], list[dict[str, Any]]] = {}
    for row in records:
        path = root / row["trace_path"]
        diagnostics_path = root / row["diagnostics_path"]
        if _sha256(path) != row["trace_file_sha256"] or _sha256(diagnostics_path) != row["diagnostics_file_sha256"]:
            errors.append(f"file hash mismatch for {row['trace_path']}")
        trace = read_trace_csv(path)
        source = read_trace_csv(row["source_trace_path"])
        if not np.array_equal(np.sort(trace.gaps_s[1:]), np.sort(source.gaps_s[1:])):
            errors.append(f"gap multiset mismatch for {row['trace_path']}")
        regenerated = reorder_trace(source, float(row["rho"]))
        if trace.gaps_s.tobytes() != regenerated.gaps_s.tobytes():
            errors.append(f"nondeterministic regeneration for {row['trace_path']}")
        diagnostics = extended_diagnostics(trace)
        if not all(np.isfinite(diagnostics[f"idc_{int(window)}s"]) for window in IDC_WINDOWS):
            errors.append(f"nonfinite IDC for {row['trace_path']}")
        groups.setdefault((float(row["target_scv"]), int(row["seed"])), []).append(row)
    coverage: list[dict[str, Any]] = []
    for key, group in sorted(groups.items()):
        if {row["pattern"] for row in group} != set(RHO_LEVELS):
            errors.append(f"incomplete group {key}")
            continue
        idc2 = [float(row["idc_2s"]) for row in group]
        idc10 = [float(row["idc_10s"]) for row in group]
        ordered = sorted(group, key=lambda row: float(row["rho"]))
        if any(float(left["idc_2s"]) >= float(right["idc_2s"]) for left, right in zip(ordered, ordered[1:])):
            errors.append(f"IDC2 is not strictly ordered by rho for {key}")
        if any(float(left["idc_10s"]) >= float(right["idc_10s"]) for left, right in zip(ordered, ordered[1:])):
            errors.append(f"IDC10 is not strictly ordered by rho for {key}")
        if max(idc10) - min(idc10) < 0.25:
            errors.append(f"insufficient IDC10 coverage for {key}")
        coverage.append({
            "target_scv": key[0], "seed": key[1],
            "idc_2s_min": min(idc2), "idc_2s_max": max(idc2),
            "idc_10s_min": min(idc10), "idc_10s_max": max(idc10),
        })
    return {"valid": not errors, "errors": errors, "trace_count": len(records), "coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--source-root", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--root", type=Path, required=True)
    audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        result = create_trace_set(args.out, args.source_root)
        print(json.dumps({"trace_count": result["trace_count"], "trace_set_hash": result["trace_set_hash"]}, indent=2))
        return
    result = audit_trace_set(args.root)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
