"""Generate and audit P8 quiet-busy-repeated-quiet recovery-gap traces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import ArrivalTrace, read_trace_csv, trace_diagnostics, write_trace_csv
from phase2.p6b_trace_set import extended_diagnostics
from phase2.p7_changing_trace_set import PHASE_REQUESTS, phase_trace


FORMAT_VERSION = "phase2-p8-recovery-traces-v1"
SEEDS = (1001, 1102, 1203)
RECOVERY_GAPS_S = (0.0, 10.0, 30.0, 60.0)
BASE_BOUNDARY_GAP_S = 1.0
NOMINAL_SCV = 2.0


def recovery_trace(seed: int, recovery_gap_s: float) -> tuple[ArrivalTrace, list[ArrivalTrace]]:
    if seed not in SEEDS:
        raise ValueError(f"unexpected P8 seed {seed}")
    if recovery_gap_s not in RECOVERY_GAPS_S:
        raise ValueError(f"unexpected P8 recovery gap {recovery_gap_s}")
    quiet = phase_trace(1.0, 0.20, seed)
    busy = phase_trace(4.0, 0.85, seed + 10_000)
    repeated = ArrivalTrace(**{**quiet.__dict__, "gaps_s": quiet.gaps_s.copy()})
    gaps = np.concatenate(
        (
            quiet.gaps_s,
            np.array([BASE_BOUNDARY_GAP_S]),
            busy.gaps_s[1:],
            np.array([BASE_BOUNDARY_GAP_S + recovery_gap_s]),
            repeated.gaps_s[1:],
        )
    )
    trace = ArrivalTrace(
        requests=3 * PHASE_REQUESTS,
        rate=1.0,
        target_scv=NOMINAL_SCV,
        seed=seed,
        matched_duration=True,
        gaps_s=gaps,
    )
    return trace, [quiet, busy, repeated]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _gap_slug(value: float) -> str:
    return f"gap-{int(value):02d}s"


def create_trace_set(destination: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for seed in SEEDS:
        for recovery_gap_s in RECOVERY_GAPS_S:
            trace, phases = recovery_trace(seed, recovery_gap_s)
            relative = Path(f"seed-{seed}") / _gap_slug(recovery_gap_s)
            trace_path = destination / relative / "trace.csv"
            diagnostics_path = destination / relative / "diagnostics.json"
            write_trace_csv(trace, trace_path)
            # csv.writer defaults to CRLF. Canonical committed traces use LF so
            # git whitespace checks and cross-platform file hashes are stable.
            trace_path.write_bytes(trace_path.read_bytes().replace(b"\r\n", b"\n"))
            diagnostics = extended_diagnostics(trace)
            diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
            phase_records = []
            definitions = ((1.0, 0.20), (4.0, 0.85), (1.0, 0.20))
            for index, (definition, phase) in enumerate(zip(definitions, phases)):
                phase_records.append(
                    {
                        "phase": index + 1,
                        "request_start": index * PHASE_REQUESTS,
                        "request_end": (index + 1) * PHASE_REQUESTS - 1,
                        "scv": definition[0],
                        "rho": definition[1],
                        "trace_hash": phase.trace_hash,
                        "gaps_sha256": hashlib.sha256(phase.gaps_s.tobytes()).hexdigest(),
                    }
                )
            records.append(
                {
                    "seed": seed,
                    "recovery_gap_s": recovery_gap_s,
                    "phase3_boundary_gap_s": BASE_BOUNDARY_GAP_S + recovery_gap_s,
                    "trace_path": str(relative / "trace.csv"),
                    "diagnostics_path": str(relative / "diagnostics.json"),
                    "trace_hash": trace.trace_hash,
                    "trace_file_sha256": sha256(trace_path),
                    "diagnostics_file_sha256": sha256(diagnostics_path),
                    "phase_records": phase_records,
                    **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                }
            )
    identity = [
        {
            key: row[key]
            for key in (
                "seed",
                "recovery_gap_s",
                "trace_hash",
                "trace_file_sha256",
                "diagnostics_file_sha256",
            )
        }
        for row in records
    ]
    manifest = {
        "format_version": FORMAT_VERSION,
        "seeds": SEEDS,
        "recovery_gaps_s": RECOVERY_GAPS_S,
        "base_boundary_gap_s": BASE_BOUNDARY_GAP_S,
        "phase_requests": PHASE_REQUESTS,
        "trace_count": len(records),
        "trace_set_hash": hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    flat = [{key: value for key, value in row.items() if key != "phase_records"} for row in records]
    with (destination / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    records = manifest.get("records", [])
    errors: list[str] = []
    coverage: list[dict[str, Any]] = []
    if manifest.get("format_version") != FORMAT_VERSION:
        errors.append("format version mismatch")
    if len(records) != 12 or manifest.get("trace_count") != 12:
        errors.append("expected 12 traces")
    if set(manifest.get("seeds", [])) != set(SEEDS):
        errors.append("seed mismatch")
    if set(manifest.get("recovery_gaps_s", [])) != set(RECOVERY_GAPS_S):
        errors.append("recovery-gap mismatch")
    seen: set[tuple[int, float]] = set()
    trace_by_seed: dict[int, dict[float, ArrivalTrace]] = {}
    for row in records:
        key = (int(row["seed"]), float(row["recovery_gap_s"]))
        seen.add(key)
        trace_path = root / row["trace_path"]
        diagnostics_path = root / row["diagnostics_path"]
        if sha256(trace_path) != row["trace_file_sha256"]:
            errors.append(f"trace file hash mismatch {key}")
        if sha256(diagnostics_path) != row["diagnostics_file_sha256"]:
            errors.append(f"diagnostics file hash mismatch {key}")
        trace = read_trace_csv(trace_path)
        regenerated, phases = recovery_trace(*key)
        maximum_error = float(np.max(np.abs(trace.gaps_s - regenerated.gaps_s)))
        exact_mismatches = int(
            np.count_nonzero(trace.gaps_s.view(np.uint64) != regenerated.gaps_s.view(np.uint64))
        )
        if maximum_error > 1e-12 or trace.trace_hash != row["trace_hash"]:
            errors.append(f"regeneration mismatch {key}")
        expected_duration = 179.0 + key[1]
        if trace.requests != 180 or abs(trace.planned_duration_s - expected_duration) > 1e-9:
            errors.append(f"duration/count mismatch {key}")
        if not np.array_equal(trace.gaps_s[1:60], trace.gaps_s[121:180]):
            errors.append(f"phase 1/3 repeat mismatch {key}")
        if trace.gaps_s[60] != BASE_BOUNDARY_GAP_S:
            errors.append(f"phase 1/2 boundary mismatch {key}")
        if trace.gaps_s[120] != BASE_BOUNDARY_GAP_S + key[1]:
            errors.append(f"phase 2/3 boundary mismatch {key}")
        if phases[0].gaps_s.tobytes() != phases[2].gaps_s.tobytes():
            errors.append(f"phase object repeat mismatch {key}")
        trace_by_seed.setdefault(key[0], {})[key[1]] = trace
        coverage.append(
            {
                "seed": key[0],
                "recovery_gap_s": key[1],
                "planned_duration_s": trace.planned_duration_s,
                "realized_scv": trace_diagnostics(trace)["realized_scv"],
                "regeneration_exact_mismatches": exact_mismatches,
                "regeneration_max_abs_error_s": maximum_error,
            }
        )
    if len(seen) != 12:
        errors.append("duplicate or missing seed/gap cell")
    for seed, traces in trace_by_seed.items():
        if set(traces) != set(RECOVERY_GAPS_S):
            errors.append(f"incomplete recovery levels for seed {seed}")
            continue
        reference = traces[0.0].gaps_s.copy()
        for gap, trace in traces.items():
            candidate = trace.gaps_s.copy()
            candidate[120] = reference[120]
            if not np.array_equal(candidate, reference):
                errors.append(f"non-boundary gap drift for seed {seed}, gap {gap}")
    return {"valid": not errors, "errors": errors, "trace_count": len(records), "coverage": coverage}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--root", type=Path, required=True)
    audit.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "create":
        result = create_trace_set(args.out)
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
