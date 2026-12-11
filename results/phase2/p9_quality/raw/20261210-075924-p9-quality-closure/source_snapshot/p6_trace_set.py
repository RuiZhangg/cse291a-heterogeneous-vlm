"""Build and audit P6 traces that vary gap persistence but not gap values."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from phase2.arrival_traces import (
    ArrivalTrace,
    read_trace_csv,
    trace_diagnostics,
    write_trace_csv,
)


FORMAT_VERSION = "phase2-p6-matched-marginal-v1"
PATTERNS = {"SHORT_CORR": 0.45, "LONG_CORR": 0.90}
TARGET_SCVS = (1.0, 4.0)
SEEDS = (101, 202, 303)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_records(source_root: Path) -> dict[tuple[float, int], dict[str, Any]]:
    manifest = json.loads((source_root / "manifest.json").read_text())
    return {
        (float(record["target_scv"]), int(record["seed"])): record
        for record in manifest["records"]
    }


def _latent_seed(seed: int, target_scv: float, pattern: str) -> int:
    offset = {"SHORT_CORR": 450_000, "LONG_CORR": 900_000}[pattern]
    return offset + seed * 100 + int(round(target_scv * 10))


def reorder_trace(source: ArrivalTrace, *, pattern: str) -> ArrivalTrace:
    """Rank-map the source gap multiset onto deterministic AR(1) scores."""

    if pattern not in PATTERNS:
        raise ValueError(f"unknown P6 pattern: {pattern}")
    rho = PATTERNS[pattern]
    rng = np.random.default_rng(_latent_seed(source.seed, source.target_scv, pattern))
    count = source.requests - 1
    scores = np.empty(count, dtype=np.float64)
    scores[0] = rng.normal()
    innovations = rng.normal(size=count - 1)
    scale = np.sqrt(1.0 - rho * rho)
    for index in range(1, count):
        scores[index] = rho * scores[index - 1] + scale * innovations[index - 1]
    ranks = np.empty(count, dtype=int)
    ranks[np.argsort(scores, kind="mergesort")] = np.arange(count)
    ordered = np.sort(source.gaps_s[1:])[ranks]
    return ArrivalTrace(
        requests=source.requests,
        rate=source.rate,
        target_scv=source.target_scv,
        seed=source.seed,
        matched_duration=source.matched_duration,
        gaps_s=np.concatenate(([0.0], ordered)),
    )


def prefix_trace(source: ArrivalTrace, requests: int) -> ArrivalTrace:
    """Return a short prefix trace for hardware correctness smoke tests."""

    if requests < 2 or requests > source.requests:
        raise ValueError("prefix requests must be between 2 and source length")
    return ArrivalTrace(
        requests=requests,
        rate=source.rate,
        target_scv=source.target_scv,
        seed=source.seed,
        matched_duration=False,
        gaps_s=source.gaps_s[:requests],
    )


def _short_gap_runs(gaps: np.ndarray) -> tuple[float, int]:
    threshold = float(np.median(gaps))
    lengths: list[int] = []
    current = 0
    for short in gaps <= threshold:
        if short:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return float(np.mean(lengths)), max(lengths)


def _window_counts(arrivals: np.ndarray, window: float) -> np.ndarray:
    counts = np.empty(len(arrivals), dtype=int)
    left = 0
    for right, now in enumerate(arrivals):
        while left < right and now - arrivals[left] > window:
            left += 1
        counts[right] = right - left
    return counts


def extended_diagnostics(trace: ArrivalTrace) -> dict[str, Any]:
    result = trace_diagnostics(trace, windows_s=(1.0, 2.0, 5.0))
    mean_run, max_run = _short_gap_runs(trace.gaps_s[1:])
    result["short_gap_run_mean"] = mean_run
    result["short_gap_run_max"] = max_run
    for window in (1.0, 2.0, 5.0):
        counts = _window_counts(trace.arrivals_s, window)
        result[f"prior_arrivals_{int(window)}s_p95"] = float(np.percentile(counts, 95))
        result[f"prior_arrivals_{int(window)}s_mean"] = float(np.mean(counts))
    return result


def create_trace_set(destination: Path, source_root: Path) -> dict[str, Any]:
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    source = _source_records(source_root)
    records: list[dict[str, Any]] = []
    for target_scv in TARGET_SCVS:
        for seed in SEEDS:
            source_record = source[(target_scv, seed)]
            base_path = source_root / source_record["trace_path"]
            base = read_trace_csv(base_path)
            for pattern, rho in PATTERNS.items():
                trace = reorder_trace(base, pattern=pattern)
                relative = Path(f"scv-{format(target_scv, 'g')}") / f"seed-{seed}" / pattern.lower()
                trace_path = destination / relative / "trace.csv"
                diagnostics_path = destination / relative / "diagnostics.json"
                write_trace_csv(trace, trace_path)
                diagnostics = extended_diagnostics(trace)
                diagnostics_path.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
                records.append({
                    "target_scv": target_scv,
                    "seed": seed,
                    "pattern": pattern,
                    "rho": rho,
                    "source_trace_path": str(base_path),
                    "source_trace_hash": base.trace_hash,
                    "trace_path": str(relative / "trace.csv"),
                    "diagnostics_path": str(relative / "diagnostics.json"),
                    "trace_hash": trace.trace_hash,
                    "trace_file_sha256": _sha256(trace_path),
                    "diagnostics_file_sha256": _sha256(diagnostics_path),
                    **{key: value for key, value in diagnostics.items() if key != "trace_hash"},
                })
    identity = [{key: record[key] for key in (
        "target_scv", "seed", "pattern", "rho", "source_trace_hash",
        "trace_hash", "trace_file_sha256", "diagnostics_file_sha256",
    )} for record in records]
    set_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "format_version": FORMAT_VERSION,
        "patterns": PATTERNS,
        "target_scvs": TARGET_SCVS,
        "seeds": SEEDS,
        "source_root": str(source_root),
        "trace_count": len(records),
        "trace_set_hash": set_hash,
        "records": records,
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    fields = list(records[0])
    with (destination / "manifest.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    return manifest


def audit_trace_set(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / "manifest.json").read_text())
    errors: list[str] = []
    records = manifest.get("records", [])
    if manifest.get("format_version") != FORMAT_VERSION:
        errors.append("format version mismatch")
    if len(records) != 12 or manifest.get("trace_count") != 12:
        errors.append("expected 12 correlated traces")
    by_group: dict[tuple[float, int], dict[str, tuple[ArrivalTrace, dict[str, Any]]]] = {}
    for record in records:
        path = root / record["trace_path"]
        diagnostics_path = root / record["diagnostics_path"]
        if _sha256(path) != record["trace_file_sha256"]:
            errors.append(f"trace SHA mismatch: {record['trace_path']}")
        if _sha256(diagnostics_path) != record["diagnostics_file_sha256"]:
            errors.append(f"diagnostics SHA mismatch: {record['diagnostics_path']}")
        trace = read_trace_csv(path)
        source = read_trace_csv(record["source_trace_path"])
        if not np.array_equal(np.sort(trace.gaps_s[1:]), np.sort(source.gaps_s[1:])):
            errors.append(f"gap multiset mismatch: {record['trace_path']}")
        regenerated = reorder_trace(source, pattern=record["pattern"])
        if trace.gaps_s.tobytes() != regenerated.gaps_s.tobytes():
            errors.append(f"nondeterministic trace: {record['trace_path']}")
        diagnostics = extended_diagnostics(trace)
        by_group.setdefault((float(record["target_scv"]), int(record["seed"])), {})[record["pattern"]] = (trace, diagnostics)

    separations: list[dict[str, Any]] = []
    for key, patterns in sorted(by_group.items()):
        if set(patterns) != set(PATTERNS):
            errors.append(f"missing pattern for {key}")
            continue
        short_trace, short = patterns["SHORT_CORR"]
        long_trace, long = patterns["LONG_CORR"]
        lag_delta = float(long["lag1_gap_autocorrelation"]) - float(short["lag1_gap_autocorrelation"])
        run_delta = float(long["short_gap_run_mean"]) - float(short["short_gap_run_mean"])
        if lag_delta <= 0.15:
            errors.append(f"insufficient lag-correlation separation for {key}: {lag_delta:.3f}")
        if run_delta <= 0:
            errors.append(f"long pattern lacks longer short-gap runs for {key}")
        if short_trace.trace_hash == long_trace.trace_hash:
            errors.append(f"patterns have identical trace hash for {key}")
        separations.append({
            "target_scv": key[0], "seed": key[1],
            "short_lag1": short["lag1_gap_autocorrelation"],
            "long_lag1": long["lag1_gap_autocorrelation"],
            "lag1_delta": lag_delta,
            "short_run_mean": short["short_gap_run_mean"],
            "long_run_mean": long["short_gap_run_mean"],
            "run_mean_delta": run_delta,
            "short_prior_2s_p95": short["prior_arrivals_2s_p95"],
            "long_prior_2s_p95": long["prior_arrivals_2s_p95"],
        })
    return {"valid": not errors, "errors": errors, "trace_count": len(records), "separations": separations}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--source-root", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--root", type=Path, required=True)
    audit.add_argument("--out", type=Path)
    prefix = sub.add_parser("prefix")
    prefix.add_argument("--trace", type=Path, required=True)
    prefix.add_argument("--requests", type=int, required=True)
    prefix.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "create":
        value = create_trace_set(args.out, args.source_root)
        print(json.dumps({"trace_count": value["trace_count"], "trace_set_hash": value["trace_set_hash"]}, indent=2))
        return
    if args.command == "prefix":
        write_trace_csv(prefix_trace(read_trace_csv(args.trace), args.requests), args.out)
        print(args.out)
        return
    value = audit_trace_set(args.root)
    if args.out:
        args.out.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(json.dumps(value, indent=2, sort_keys=True))
    if not value["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
