"""Create and audit the P10 rate-scaled development traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import ArrivalTrace, read_trace_csv, write_trace_csv
from phase2.p6b_trace_set import extended_diagnostics


FORMAT_VERSION = "phase2-p10-rate-traces-v1"
RATES = (0.7, 1.3)
TARGETS = (1.0, 4.0)
SEEDS = (101, 202)
PATTERNS = {"RHO_020": 0.20, "RHO_085": 0.85}
SOURCE_ROOT = Path("configs/phase2/p6b_m1_traces")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scale_trace(source: ArrivalTrace, rate: float) -> ArrivalTrace:
    """Change only the mean rate by uniformly scaling every positive gap."""
    factor = source.rate / rate
    return ArrivalTrace(
        requests=source.requests,
        rate=float(rate),
        target_scv=source.target_scv,
        seed=source.seed,
        matched_duration=True,
        gaps_s=source.gaps_s * factor,
    )


def _source_records(root: Path) -> dict[tuple[float, int, str], dict[str, Any]]:
    manifest = json.loads((root / "manifest.json").read_text())
    return {
        (float(row["target_scv"]), int(row["seed"]), row["pattern"]): row
        for row in manifest["records"]
    }


def create_trace_set(destination: Path, source_root: Path = SOURCE_ROOT) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    sources = _source_records(source_root)
    records: list[dict[str, Any]] = []
    for rate in RATES:
        for target in TARGETS:
            for seed in SEEDS:
                for pattern, rho in PATTERNS.items():
                    source_row = sources[(target, seed, pattern)]
                    source_path = source_root / source_row["trace_path"]
                    source = read_trace_csv(source_path)
                    trace = scale_trace(source, rate)
                    relative = (
                        Path(f"rate-{format(rate, 'g').replace('.', 'p')}")
                        / f"scv-{format(target, 'g')}" / f"seed-{seed}"
                        / pattern.lower()
                    )
                    trace_path = destination / relative / "trace.csv"
                    diagnostics_path = destination / relative / "diagnostics.json"
                    write_trace_csv(trace, trace_path)
                    diagnostics = extended_diagnostics(trace)
                    diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
                    records.append({
                        "rate": rate, "target_scv": target, "seed": seed,
                        "pattern": pattern, "rho": rho,
                        "source_trace_path": str(source_path),
                        "source_trace_hash": source.trace_hash,
                        "trace_path": str(relative / "trace.csv"),
                        "diagnostics_path": str(relative / "diagnostics.json"),
                        "trace_hash": trace.trace_hash,
                        "trace_file_sha256": _sha256(trace_path),
                        "diagnostics_file_sha256": _sha256(diagnostics_path),
                        **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                    })
    identity = [{key: row[key] for key in (
        "rate", "target_scv", "seed", "pattern", "rho",
        "source_trace_hash", "trace_hash", "trace_file_sha256",
        "diagnostics_file_sha256",
    )} for row in records]
    set_hash = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION, "rates": RATES,
        "target_scvs": TARGETS, "seeds": SEEDS, "patterns": PATTERNS,
        "requests": 120, "trace_count": len(records),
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
    if len(records) != 16 or manifest.get("trace_count") != 16:
        errors.append("expected 16 traces")
    identities: set[tuple[float, float, int, str]] = set()
    for row in records:
        identity = (float(row["rate"]), float(row["target_scv"]), int(row["seed"]), row["pattern"])
        if identity in identities:
            errors.append(f"duplicate identity {identity}")
        identities.add(identity)
        trace_path = root / row["trace_path"]
        diagnostics_path = root / row["diagnostics_path"]
        if _sha256(trace_path) != row["trace_file_sha256"]:
            errors.append(f"trace SHA mismatch {identity}")
        if _sha256(diagnostics_path) != row["diagnostics_file_sha256"]:
            errors.append(f"diagnostics SHA mismatch {identity}")
        trace = read_trace_csv(trace_path)
        source = read_trace_csv(row["source_trace_path"])
        regenerated = scale_trace(source, float(row["rate"]))
        if trace.gaps_s.tobytes() != regenerated.gaps_s.tobytes():
            errors.append(f"nondeterministic scaling {identity}")
        if not np.isclose(trace.realized_rate, float(row["rate"]), atol=1e-12):
            errors.append(f"rate mismatch {identity}")
        normalized = trace.gaps_s * (float(row["rate"]) / source.rate)
        if not np.allclose(normalized, source.gaps_s, rtol=0, atol=1e-12):
            errors.append(f"shape changed {identity}")
        if not np.isclose(float(row["realized_scv"]), float(json.loads(diagnostics_path.read_text())["realized_scv"]), atol=1e-12):
            errors.append(f"diagnostics mismatch {identity}")
    return {
        "valid": not errors, "errors": errors, "trace_count": len(records),
        "trace_set_hash": manifest.get("trace_set_hash"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(); sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create"); create.add_argument("--source-root", type=Path, default=SOURCE_ROOT); create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit"); audit.add_argument("--root", type=Path, required=True); audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        value = create_trace_set(args.out, args.source_root)
        print(json.dumps({"trace_count": value["trace_count"], "trace_set_hash": value["trace_set_hash"]}, indent=2)); return
    value = audit_trace_set(args.root)
    if args.out: args.out.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps(value, indent=2, sort_keys=True))
    if not value["valid"]: raise SystemExit(1)


if __name__ == "__main__": main()
