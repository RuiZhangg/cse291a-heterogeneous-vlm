"""Generate, freeze, and audit the predeclared P1 arrival-trace set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from phase2.arrival_traces import (
    generate_arrival_trace,
    read_trace_csv,
    trace_diagnostics,
    write_trace_csv,
)


FORMAT_VERSION = "phase2-p1-trace-set-v1"
DEFAULT_SCVS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
DEFAULT_SEEDS = (101, 202, 303)
MANIFEST_FIELDS = (
    "target_scv",
    "seed",
    "requests",
    "target_rate",
    "realized_rate",
    "planned_duration_s",
    "realized_scv",
    "realized_cv",
    "min_gap_s",
    "p05_gap_s",
    "p50_gap_s",
    "p95_gap_s",
    "max_gap_s",
    "lag1_gap_autocorrelation",
    "max_arrivals_100ms",
    "max_arrivals_250ms",
    "max_arrivals_500ms",
    "max_arrivals_1000ms",
    "fraction_gaps_below_gpu_warm",
    "fraction_gaps_below_npu_warm",
    "trace_hash",
    "trace_path",
    "diagnostics_path",
    "trace_file_sha256",
    "diagnostics_file_sha256",
)


def _scv_slug(value: float) -> str:
    text = format(float(value), "g")
    return "scv-" + text.replace(".", "p")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(records: list[dict[str, Any]]) -> str:
    identity = [
        {
            "target_scv": record["target_scv"],
            "seed": record["seed"],
            "trace_hash": record["trace_hash"],
            "trace_file_sha256": record["trace_file_sha256"],
            "diagnostics_file_sha256": record["diagnostics_file_sha256"],
        }
        for record in records
    ]
    payload = json.dumps(
        {"format_version": FORMAT_VERSION, "records": identity},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _ensure_empty_destination(root: Path) -> None:
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty trace root {root}")
    root.mkdir(parents=True, exist_ok=True)


def create_trace_set(
    root: str | Path,
    *,
    requests: int = 120,
    rate: float = 1.0,
    target_scvs: Iterable[float] = DEFAULT_SCVS,
    seeds: Iterable[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Create a complete deterministic trace set and its manifests."""

    destination = Path(root)
    _ensure_empty_destination(destination)
    scvs = tuple(float(value) for value in target_scvs)
    seed_values = tuple(int(seed) for seed in seeds)
    if len(set(scvs)) != len(scvs) or len(set(seed_values)) != len(seed_values):
        raise ValueError("target SCVs and seeds must be unique")
    if tuple(sorted(scvs)) != scvs:
        raise ValueError("target SCVs must be sorted")

    records: list[dict[str, Any]] = []
    for target_scv in scvs:
        for seed in seed_values:
            relative_dir = Path(_scv_slug(target_scv)) / f"seed-{seed}"
            trace_path = destination / relative_dir / "trace.csv"
            diagnostics_path = destination / relative_dir / "diagnostics.json"
            trace = generate_arrival_trace(
                requests=requests,
                rate=rate,
                target_scv=target_scv,
                seed=seed,
                match_duration=True,
            )
            write_trace_csv(trace, trace_path)
            diagnostics = trace_diagnostics(
                trace,
                service_thresholds_s={"gpu_warm": 0.068, "npu_warm": 0.094},
            )
            diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
            diagnostics_path.write_text(
                json.dumps(diagnostics, indent=2, sort_keys=True) + "\n"
            )
            record = {
                key: diagnostics[key]
                for key in MANIFEST_FIELDS
                if key in diagnostics
            }
            record.update(
                {
                    "seed": seed,
                    "trace_path": str(relative_dir / "trace.csv"),
                    "diagnostics_path": str(relative_dir / "diagnostics.json"),
                    "trace_file_sha256": _sha256(trace_path),
                    "diagnostics_file_sha256": _sha256(diagnostics_path),
                }
            )
            records.append(record)

    manifest_csv = destination / "manifest.csv"
    with manifest_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(records)

    manifest = {
        "format_version": FORMAT_VERSION,
        "requests": requests,
        "target_rate": rate,
        "target_scvs": list(scvs),
        "seeds": list(seed_values),
        "match_duration": True,
        "trace_count": len(records),
        "trace_set_hash": _canonical_hash(records),
        "records": records,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    return manifest


def _average_ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(np.asarray(values), kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def _spearman(first: list[float], second: list[float]) -> float:
    left = _average_ranks(first)
    right = _average_ranks(second)
    return float(np.corrcoef(left, right)[0, 1])


def validate_trace_set(root: str | Path) -> dict[str, Any]:
    """Validate a frozen trace set and return an audit summary."""

    source = Path(root)
    manifest = json.loads((source / "manifest.json").read_text())
    errors: list[str] = []
    records = manifest.get("records", [])
    expected_count = len(manifest["target_scvs"]) * len(manifest["seeds"])
    if manifest.get("format_version") != FORMAT_VERSION:
        errors.append("manifest format version mismatch")
    if manifest.get("trace_count") != expected_count or len(records) != expected_count:
        errors.append("trace count does not match declared matrix")
    if _canonical_hash(records) != manifest.get("trace_set_hash"):
        errors.append("trace-set hash mismatch")

    seen_pairs: set[tuple[float, int]] = set()
    seen_hashes: set[str] = set()
    periodic_sequences: list[np.ndarray] = []
    for record in records:
        target_scv = float(record["target_scv"])
        seed = int(record["seed"])
        pair = (target_scv, seed)
        if pair in seen_pairs:
            errors.append(f"duplicate target/seed pair {pair}")
        seen_pairs.add(pair)
        trace_path = source / record["trace_path"]
        diagnostics_path = source / record["diagnostics_path"]
        if _sha256(trace_path) != record["trace_file_sha256"]:
            errors.append(f"trace file hash mismatch for {pair}")
        if _sha256(diagnostics_path) != record["diagnostics_file_sha256"]:
            errors.append(f"diagnostics file hash mismatch for {pair}")
        diagnostics = json.loads(diagnostics_path.read_text())
        try:
            trace = read_trace_csv(trace_path)
        except (OSError, KeyError, TypeError, ValueError) as error:
            errors.append(f"invalid trace for {pair}: {error}")
            continue
        if (trace.target_scv, trace.seed) != pair:
            errors.append(f"trace metadata mismatch for {pair}")
        if trace.requests != int(manifest["requests"]):
            errors.append(f"request count mismatch for {pair}")
        if not math.isclose(trace.realized_rate, manifest["target_rate"], rel_tol=0, abs_tol=1e-12):
            errors.append(f"realized rate mismatch for {pair}")
        expected_duration = (trace.requests - 1) / trace.rate
        if not math.isclose(trace.planned_duration_s, expected_duration, rel_tol=0, abs_tol=1e-10):
            errors.append(f"duration mismatch for {pair}")
        if diagnostics["trace_hash"] != trace.trace_hash or record["trace_hash"] != trace.trace_hash:
            errors.append(f"semantic trace hash mismatch for {pair}")
        if trace.trace_hash in seen_hashes:
            errors.append(f"duplicate semantic trace hash for {pair}")
        seen_hashes.add(trace.trace_hash)
        if target_scv == 0:
            if not np.all(trace.gaps_s[1:] == 1.0 / trace.rate):
                errors.append(f"periodic gaps are not exact for {pair}")
            if float(diagnostics["realized_scv"]) != 0.0:
                errors.append(f"periodic realized SCV is not zero for {pair}")
            periodic_sequences.append(trace.arrivals_s)

    if len(periodic_sequences) > 1 and any(
        not np.array_equal(periodic_sequences[0], sequence)
        for sequence in periodic_sequences[1:]
    ):
        errors.append("periodic arrival sequences differ across seeds")

    nonperiodic = [record for record in records if float(record["target_scv"]) > 0]
    realized = [float(record["realized_scv"]) for record in nonperiodic]
    if not realized or min(realized) > 0.4 or max(realized) < 2.0:
        errors.append("realized SCV set does not provide predeclared broad coverage")
    pooled_spearman = _spearman(
        [float(record["target_scv"]) for record in records],
        [float(record["realized_scv"]) for record in records],
    )
    per_seed_ordering: dict[str, bool] = {}
    for seed in manifest["seeds"]:
        selected = sorted(
            (record for record in records if int(record["seed"]) == int(seed)),
            key=lambda record: float(record["target_scv"]),
        )
        values = [float(record["realized_scv"]) for record in selected]
        per_seed_ordering[str(seed)] = all(
            later > earlier for earlier, later in zip(values, values[1:])
        )

    manifest_rows: list[dict[str, str]]
    with (source / "manifest.csv").open(newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    if len(manifest_rows) != len(records):
        errors.append("CSV manifest row count mismatch")

    return {
        "valid": not errors,
        "errors": errors,
        "trace_count": len(records),
        "trace_set_hash": manifest.get("trace_set_hash"),
        "realized_scv_min_nonzero": min(realized) if realized else None,
        "realized_scv_max": max(realized) if realized else None,
        "pooled_spearman_target_realized": pooled_spearman,
        "strictly_increasing_realized_scv_by_seed": per_seed_ordering,
    }


def compare_trace_sets(first: str | Path, second: str | Path) -> list[str]:
    """Return relative files whose bytes differ between two trace roots."""

    left = Path(first)
    right = Path(second)
    left_files = {path.relative_to(left) for path in left.rglob("*") if path.is_file()}
    right_files = {path.relative_to(right) for path in right.rglob("*") if path.is_file()}
    differences = [str(path) for path in sorted(left_files ^ right_files)]
    for relative in sorted(left_files & right_files):
        if (left / relative).read_bytes() != (right / relative).read_bytes():
            differences.append(str(relative))
    return differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--reproduction-root", required=True)
    parser.add_argument("--audit-out", required=True)
    args = parser.parse_args()
    primary = create_trace_set(args.output_root)
    reproduction = create_trace_set(args.reproduction_root)
    audit = validate_trace_set(args.output_root)
    reproduction_audit = validate_trace_set(args.reproduction_root)
    differences = compare_trace_sets(args.output_root, args.reproduction_root)
    audit.update(
        {
            "reproduction_valid": reproduction_audit["valid"],
            "reproduction_trace_set_hash": reproduction["trace_set_hash"],
            "byte_differences": differences,
            "byte_identical_reproduction": not differences,
        }
    )
    audit_path = Path(args.audit_out)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps(audit, indent=2, sort_keys=True))
    if not audit["valid"] or not reproduction_audit["valid"] or differences:
        raise SystemExit(1)
    if primary["trace_set_hash"] != reproduction["trace_set_hash"]:
        raise SystemExit("reproduction trace-set hash differs")


if __name__ == "__main__":
    main()
