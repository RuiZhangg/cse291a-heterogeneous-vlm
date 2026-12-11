"""Plan and validate the 48 P6B-M2 matched-short-IDC block traces."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.p2_offload_matrix import validate_single as validate_p2_single


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p6b_m2_traces"
K_VALUES = (0, 2, 4, 5)
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "target_scv",
    "scv_slug", "pattern", "persistence_target", "npu_tiles", "offload_fraction",
    "trace_path", "trace_hash", "realized_scv", "idc_2s", "idc_10s",
    "reference_trace_hash", "target_idc_2s", "target_idc_10s",
)


@dataclass(frozen=True)
class M2Spec:
    sequence: int; block: int; position: int; config_id: str; seed: int
    target_scv: float; scv_slug: str; pattern: str; persistence_target: str
    npu_tiles: int; offload_fraction: float; trace_path: str; trace_hash: str
    realized_scv: float; idc_2s: float; idc_10s: float
    reference_trace_hash: str; target_idc_2s: float; target_idc_10s: float


def _slug(value: float) -> str: return format(value, "g").replace(".", "p")


def _k_order(block: int) -> tuple[int, ...]:
    shift = block % 4; return K_VALUES[shift:] + K_VALUES[:shift]


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[M2Spec]:
    root = Path(trace_root); manifest = json.loads((root / "manifest.json").read_text())
    records = {(float(row["target_scv"]), int(row["seed"]), row["persistence_target"]): row for row in manifest["records"]}
    specs: list[M2Spec] = []; sequence = 1; block = 0
    for target in (1.0, 4.0):
        for seed_index, seed in enumerate((101, 202, 303)):
            labels = ("MEDIUM", "LONG") if (seed_index + int(target)) % 2 else ("LONG", "MEDIUM")
            for label in labels:
                row = records[(target, seed, label)]
                for position, k in enumerate(_k_order(block)):
                    specs.append(M2Spec(
                        sequence, block, position,
                        f"{sequence:03d}-scv-{_slug(target)}-seed-{seed}-block-{label.lower()}-knpu-{k}",
                        seed, target, _slug(target), row["pattern"], label, k, k / 5,
                        str(root / row["trace_path"]), row["trace_hash"], float(row["realized_scv"]),
                        float(row["idc_2s"]), float(row["idc_10s"]), row["reference_trace_hash"],
                        float(row["target_idc_2s"]), float(row["target_idc_10s"]),
                    )); sequence += 1
                block += 1
    return specs


def write_plan(path: str | Path, specs: list[M2Spec]) -> None:
    destination = Path(path); destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n"); writer.writeheader(); writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[M2Spec]:
    with Path(path).open(newline="") as handle: rows = list(csv.DictReader(handle, delimiter="\t"))
    return [M2Spec(
        int(r["sequence"]), int(r["block"]), int(r["position"]), r["config_id"], int(r["seed"]),
        float(r["target_scv"]), r["scv_slug"], r["pattern"], r["persistence_target"], int(r["npu_tiles"]),
        float(r["offload_fraction"]), r["trace_path"], r["trace_hash"], float(r["realized_scv"]),
        float(r["idc_2s"]), float(r["idc_10s"]), r["reference_trace_hash"],
        float(r["target_idc_2s"]), float(r["target_idc_10s"]),
    ) for r in rows]


def validate_single(run_dir: str | Path, spec: M2Spec) -> dict[str, Any]:
    result = validate_p2_single(run_dir, spec)
    result["summary"].update({
        "pattern": spec.pattern, "persistence_target": spec.persistence_target,
        "idc_2s": spec.idc_2s, "idc_10s": spec.idc_10s,
        "reference_trace_hash": spec.reference_trace_hash,
        "target_idc_2s": spec.target_idc_2s, "target_idc_10s": spec.target_idc_10s,
    }); return result


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle: return list(csv.DictReader(handle))


def validate_matrix(root: str | Path, plan_path: str | Path) -> dict[str, Any]:
    run_root = Path(root); specs = read_plan(plan_path); errors: list[str] = []; summaries = []; selected = {}
    if len(specs) != 48 or len({s.config_id for s in specs}) != 48: errors.append("plan is not 48 unique configurations")
    for spec in specs:
        valid = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(attempt, spec)
            if result["valid"]: valid.append((attempt, result))
        if not valid: errors.append(f"{spec.config_id}: no valid attempt"); continue
        attempt, result = valid[-1]; selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"]); summary["attempt_path"] = str(attempt.relative_to(run_root)); summaries.append(summary)
    complete_blocks = 0
    for block in range(12):
        group = [s for s in specs if s.block == block]
        if len(group) != 4 or {s.npu_tiles for s in group} != set(K_VALUES): errors.append(f"block {block}: invalid actions"); continue
        if any(s.config_id not in selected for s in group): continue
        rows = {s.npu_tiles: _read_csv(selected[s.config_id][0] / "results.csv") for s in group}
        frames = [r["frame_id"] for r in rows[0]]; arrivals = [r["planned_arrival_s"] for r in rows[0]]
        for k in K_VALUES[1:]:
            if [r["frame_id"] for r in rows[k]] != frames: errors.append(f"block {block}: frames differ at k={k}")
            if [r["planned_arrival_s"] for r in rows[k]] != arrivals: errors.append(f"block {block}: arrivals differ at k={k}")
        complete_blocks += 1
    return {"valid": not errors and len(summaries) == 48 and complete_blocks == 12, "errors": errors,
            "valid_configurations": len(summaries), "valid_blocks": complete_blocks, "summaries": summaries}


def _json(path: Path, value: Any) -> None: path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
def _rows(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({k for r in rows for k in r}); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as h: w = csv.DictWriter(h, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan"); plan.add_argument("--trace-root", default=str(TRACE_ROOT)); plan.add_argument("--out", required=True)
    single = sub.add_parser("validate-single"); single.add_argument("--run-dir", required=True); single.add_argument("--plan", required=True); single.add_argument("--config-id", required=True); single.add_argument("--out", required=True)
    matrix = sub.add_parser("validate-matrix"); matrix.add_argument("--root", required=True); matrix.add_argument("--plan", required=True); matrix.add_argument("--validation-out", required=True); matrix.add_argument("--summary-out", required=True)
    a = p.parse_args()
    if a.command == "plan": specs = matrix_specs(a.trace_root); write_plan(a.out, specs); print(f"wrote {len(specs)} configurations"); return
    if a.command == "validate-single":
        matches = [s for s in read_plan(a.plan) if s.config_id == a.config_id]
        if len(matches) != 1: raise SystemExit(f"expected one spec, found {len(matches)}")
        result = validate_single(a.run_dir, matches[0]); _json(Path(a.out), result); print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]: raise SystemExit(1)
        return
    result = validate_matrix(a.root, a.plan); public = {k: v for k, v in result.items() if k != "summaries"}
    _json(Path(a.validation_out), public); _rows(Path(a.summary_out), result["summaries"]); print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]: raise SystemExit(1)


if __name__ == "__main__": main()
