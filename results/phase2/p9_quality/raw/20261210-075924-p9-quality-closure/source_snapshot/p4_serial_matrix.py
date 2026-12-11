"""Plan, validate, and summarize the P4 serial-partition mechanism control."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase2.arrival_traces import read_trace_csv
from phase2.p1_endpoint_matrix import PRIMARY_METRICS, TRACE_ORDERS
from phase2.p2_offload_matrix import OffloadSpec, validate_single as validate_p2_single


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = PROJECT_ROOT / "configs/phase2/p1_traces"
TARGETS = {0.0, 1.0, 4.0}
ORDERS = ("GPU_FIRST", "NPU_FIRST")
PLAN_FIELDS = (
    "sequence", "block", "position", "config_id", "seed", "target_scv",
    "scv_slug", "npu_tiles", "offload_fraction", "execution_mode",
    "serial_order", "trace_path", "trace_hash", "realized_scv",
)


@dataclass(frozen=True)
class SerialSpec:
    sequence: int
    block: int
    position: int
    config_id: str
    seed: int
    target_scv: float
    scv_slug: str
    npu_tiles: int
    offload_fraction: float
    execution_mode: str
    serial_order: str
    trace_path: str
    trace_hash: str
    realized_scv: float


def scv_slug(value: float) -> str:
    return format(float(value), "g").replace(".", "p")


def conditions(target_scv: float, block: int) -> tuple[tuple[int, str], ...]:
    fractions = (2, 3, 4) if target_scv == 1.0 else (2, 4)
    base = tuple((npu_tiles, order) for npu_tiles in fractions for order in ORDERS)
    if block % 2:
        base = tuple(reversed(base))
    shift = block % len(base)
    return base[shift:] + base[:shift]


def matrix_specs(trace_root: str | Path = TRACE_ROOT) -> list[SerialSpec]:
    root = Path(trace_root)
    manifest = json.loads((root / "manifest.json").read_text())
    by_pair = {
        (int(record["seed"]), float(record["target_scv"])): record
        for record in manifest["records"]
    }
    specs: list[SerialSpec] = []
    sequence = 1
    block = 0
    for seed, target_order in TRACE_ORDERS.items():
        for target_scv in target_order:
            if target_scv not in TARGETS:
                continue
            record = by_pair[(seed, target_scv)]
            for position, (npu_tiles, serial_order) in enumerate(
                conditions(target_scv, block)
            ):
                slug = scv_slug(target_scv)
                order_slug = serial_order.lower().replace("_", "-")
                specs.append(SerialSpec(
                    sequence=sequence,
                    block=block,
                    position=position,
                    config_id=(
                        f"{sequence:03d}-seed-{seed}-scv-{slug}-knpu-{npu_tiles}-"
                        f"{order_slug}"
                    ),
                    seed=seed,
                    target_scv=target_scv,
                    scv_slug=slug,
                    npu_tiles=npu_tiles,
                    offload_fraction=npu_tiles / 5.0,
                    execution_mode="serial",
                    serial_order=serial_order,
                    trace_path=str(root / record["trace_path"]),
                    trace_hash=str(record["trace_hash"]),
                    realized_scv=float(record["realized_scv"]),
                ))
                sequence += 1
            block += 1
    return specs


def write_plan(path: str | Path, specs: list[SerialSpec]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=PLAN_FIELDS, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(asdict(spec) for spec in specs)


def read_plan(path: str | Path) -> list[SerialSpec]:
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [SerialSpec(
        sequence=int(row["sequence"]), block=int(row["block"]),
        position=int(row["position"]), config_id=row["config_id"],
        seed=int(row["seed"]), target_scv=float(row["target_scv"]),
        scv_slug=row["scv_slug"], npu_tiles=int(row["npu_tiles"]),
        offload_fraction=float(row["offload_fraction"]),
        execution_mode=row["execution_mode"], serial_order=row["serial_order"],
        trace_path=row["trace_path"], trace_hash=row["trace_hash"],
        realized_scv=float(row["realized_scv"]),
    ) for row in rows]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _p2_spec(spec: SerialSpec) -> OffloadSpec:
    return OffloadSpec(
        sequence=spec.sequence, block=spec.block, position=spec.position,
        config_id=spec.config_id, seed=spec.seed, target_scv=spec.target_scv,
        scv_slug=spec.scv_slug, npu_tiles=spec.npu_tiles,
        offload_fraction=spec.offload_fraction, trace_path=spec.trace_path,
        trace_hash=spec.trace_hash, realized_scv=spec.realized_scv,
    )


def validate_single(
    run_dir: str | Path,
    spec: SerialSpec,
    *,
    requests_expected: int = 120,
    max_tokens: int = 32,
) -> dict[str, Any]:
    path = Path(run_dir)
    base = validate_p2_single(
        path, _p2_spec(spec), requests_expected=requests_expected,
        max_tokens=max_tokens,
    )
    errors = list(base["errors"])
    try:
        config = json.loads((path / "config.json").read_text())
        requests = _read_csv(path / "results.csv")
        tiles = _read_csv(path / "tiles.csv")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        errors.append(f"P4 artifact read failure: {error}")
        return {"valid": False, "errors": errors, "summary": base["summary"]}

    if config.get("execution_mode") != "serial":
        errors.append("config execution mode is not serial")
    if config.get("serial_order") != spec.serial_order:
        errors.append("config serial order mismatch")

    tiles_by_request: dict[int, list[dict[str, str]]] = {}
    for row in tiles:
        tiles_by_request.setdefault(int(row["request_id"]), []).append(row)
    first_device = spec.serial_order.split("_", 1)[0]
    second_device = "NPU" if first_device == "GPU" else "GPU"
    maximum_overlap = 0.0
    for row in requests:
        request_id = int(row["request_id"])
        if row.get("execution_mode") != "serial":
            errors.append(f"request {request_id} execution-mode mismatch")
        if row.get("serial_order") != spec.serial_order:
            errors.append(f"request {request_id} serial-order mismatch")
        overlap = float(row["gpu_npu_overlap_ms"])
        maximum_overlap = max(maximum_overlap, overlap)
        if overlap > 1e-6:
            errors.append(f"request {request_id} has {overlap} ms device overlap")
        request_tiles = tiles_by_request.get(request_id, [])
        first = [item for item in request_tiles if item["actual_device"] == first_device]
        second = [item for item in request_tiles if item["actual_device"] == second_device]
        if not first or not second:
            errors.append(f"request {request_id} lacks one serial device group")
            continue
        first_end = max(float(item["end_s"]) for item in first)
        second_enqueue = min(float(item["enqueue_s"]) for item in second)
        if second_enqueue + 1e-9 < first_end:
            errors.append(f"request {request_id} second group enqueued too early")

    summary = dict(base["summary"])
    summary.update({
        "execution_mode": "serial",
        "serial_order": spec.serial_order,
        "within_request_overlap_max_ms": maximum_overlap,
    })
    return {"valid": not errors, "errors": errors, "summary": summary}


def validate_matrix(
    root: str | Path,
    plan_path: str | Path,
    *,
    requests_expected: int = 120,
    max_tokens: int = 32,
    configurations_expected: int = 42,
    blocks_expected: int = 9,
) -> dict[str, Any]:
    run_root = Path(root)
    specs = read_plan(plan_path)
    errors: list[str] = []
    summaries: list[dict[str, Any]] = []
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    for spec in specs:
        valid_attempts: list[tuple[Path, dict[str, Any]]] = []
        for attempt in sorted((run_root / "configs" / spec.config_id).glob("attempt-*")):
            result = validate_single(
                attempt, spec, requests_expected=requests_expected,
                max_tokens=max_tokens,
            )
            if result["valid"]:
                valid_attempts.append((attempt, result))
        if not valid_attempts:
            errors.append(f"{spec.config_id}: no valid attempt")
            continue
        attempt, result = valid_attempts[-1]
        selected[spec.config_id] = (attempt, result)
        summary = dict(result["summary"])
        summary["attempt_path"] = str(attempt.relative_to(run_root))
        summaries.append(summary)

    comparisons: list[dict[str, Any]] = []
    complete_blocks = 0
    for block in sorted({spec.block for spec in specs}):
        block_specs = [spec for spec in specs if spec.block == block]
        if not block_specs:
            continue
        expected_k = {2, 3, 4} if block_specs[0].target_scv == 1.0 else {2, 4}
        expected_pairs = {(k, order) for k in expected_k for order in ORDERS}
        actual_pairs = {(spec.npu_tiles, spec.serial_order) for spec in block_specs}
        if actual_pairs != expected_pairs or len(block_specs) != len(expected_pairs):
            errors.append(f"block {block}: invalid fraction/order plan")
            continue
        if any(spec.config_id not in selected for spec in block_specs):
            continue
        reference_frames: list[str] | None = None
        reference_arrivals: list[str] | None = None
        summaries_by_pair: dict[tuple[int, str], dict[str, Any]] = {}
        for spec in block_specs:
            attempt, result = selected[spec.config_id]
            rows = _read_csv(attempt / "results.csv")
            frames = [row["frame_id"] for row in rows]
            arrivals = [row["planned_arrival_s"] for row in rows]
            if reference_frames is None:
                reference_frames, reference_arrivals = frames, arrivals
            elif frames != reference_frames or arrivals != reference_arrivals:
                errors.append(f"block {block}: paired frame/arrival order differs")
            summaries_by_pair[(spec.npu_tiles, spec.serial_order)] = result["summary"]
        complete_blocks += 1
        for npu_tiles in sorted(expected_k):
            gpu_first = summaries_by_pair[(npu_tiles, "GPU_FIRST")]
            npu_first = summaries_by_pair[(npu_tiles, "NPU_FIRST")]
            spec = next(item for item in block_specs if item.npu_tiles == npu_tiles)
            row: dict[str, Any] = {
                "block": block, "seed": spec.seed,
                "target_scv": spec.target_scv,
                "realized_scv": spec.realized_scv,
                "trace_hash": spec.trace_hash, "npu_tiles": npu_tiles,
            }
            for metric in PRIMARY_METRICS:
                for statistic in ("p50", "p95"):
                    key = f"{metric}_{statistic}"
                    row[f"gpu_first_{key}"] = gpu_first[key]
                    row[f"npu_first_{key}"] = npu_first[key]
                    row[f"npu_minus_gpu_first_{key}"] = npu_first[key] - gpu_first[key]
            comparisons.append(row)

    return {
        "valid": (
            not errors and len(specs) == configurations_expected
            and len(summaries) == configurations_expected
            and complete_blocks == blocks_expected
        ),
        "errors": errors,
        "valid_configurations": len(summaries),
        "valid_blocks": complete_blocks,
        "summaries": summaries,
        "comparisons": comparisons,
    }


def validate_smoke_pair(
    gpu_first_dir: str | Path,
    npu_first_dir: str | Path,
    *,
    requests_expected: int = 6,
    max_tokens: int = 2,
) -> dict[str, Any]:
    directories = {
        "GPU_FIRST": Path(gpu_first_dir),
        "NPU_FIRST": Path(npu_first_dir),
    }
    errors: list[str] = []
    results: dict[str, dict[str, Any]] = {}
    configs: dict[str, dict[str, Any]] = {}
    reference_trace = read_trace_csv(directories["GPU_FIRST"] / "trace.csv")
    for position, (serial_order, path) in enumerate(directories.items()):
        try:
            config = json.loads((path / "config.json").read_text())
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"{serial_order} config read failure: {error}")
            continue
        configs[serial_order] = config
        spec = SerialSpec(
            sequence=position + 1, block=0, position=position,
            config_id=f"smoke-{serial_order.lower()}",
            seed=int(config["seed"]), target_scv=float(config["target_scv"]),
            scv_slug=scv_slug(float(config["target_scv"])),
            npu_tiles=int(config["npu_tiles"]),
            offload_fraction=int(config["npu_tiles"]) / int(config["tiles_total"]),
            execution_mode="serial", serial_order=serial_order,
            trace_path=str(directories["GPU_FIRST"] / "trace.csv"),
            trace_hash=reference_trace.trace_hash,
            realized_scv=float(config["realized_scv"]),
        )
        result = validate_single(
            path, spec, requests_expected=requests_expected,
            max_tokens=max_tokens,
        )
        results[serial_order] = result
        errors.extend(f"{serial_order}: {error}" for error in result["errors"])

    if len(configs) == 2:
        comparable = (
            "seed", "target_scv", "realized_scv", "npu_tiles", "requests",
            "max_tokens", "tiles_total", "trace_hash",
        )
        for key in comparable:
            if configs["GPU_FIRST"].get(key) != configs["NPU_FIRST"].get(key):
                errors.append(f"smoke config mismatch for {key}")
        gpu_rows = _read_csv(directories["GPU_FIRST"] / "results.csv")
        npu_rows = _read_csv(directories["NPU_FIRST"] / "results.csv")
        for key in ("request_id", "frame_id", "planned_arrival_s", "trace_hash"):
            if [row[key] for row in gpu_rows] != [row[key] for row in npu_rows]:
                errors.append(f"smoke paired request mismatch for {key}")
    return {
        "valid": not errors and len(results) == 2,
        "errors": errors,
        "orders": {
            order: {
                "valid": result["valid"],
                "summary": result["summary"],
            }
            for order, result in results.items()
        },
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    plan_parser = subparsers.add_parser("plan")
    plan_parser.add_argument("--trace-root", default=str(TRACE_ROOT))
    plan_parser.add_argument("--out", required=True)
    single = subparsers.add_parser("validate-single")
    single.add_argument("--run-dir", required=True)
    single.add_argument("--plan", required=True)
    single.add_argument("--config-id", required=True)
    single.add_argument("--out", required=True)
    matrix = subparsers.add_parser("validate-matrix")
    matrix.add_argument("--root", required=True)
    matrix.add_argument("--plan", required=True)
    matrix.add_argument("--validation-out", required=True)
    matrix.add_argument("--summary-out", required=True)
    matrix.add_argument("--comparisons-out", required=True)
    smoke = subparsers.add_parser("validate-smoke-pair")
    smoke.add_argument("--gpu-first-dir", required=True)
    smoke.add_argument("--npu-first-dir", required=True)
    smoke.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.command == "plan":
        specs = matrix_specs(args.trace_root)
        write_plan(args.out, specs)
        print(f"wrote {len(specs)} configurations to {args.out}")
        return
    if args.command == "validate-single":
        matches = [spec for spec in read_plan(args.plan) if spec.config_id == args.config_id]
        if len(matches) != 1:
            raise SystemExit(
                f"expected one plan row for {args.config_id}, found {len(matches)}"
            )
        result = validate_single(args.run_dir, matches[0])
        _write_json(Path(args.out), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(1)
        return
    if args.command == "validate-smoke-pair":
        result = validate_smoke_pair(args.gpu_first_dir, args.npu_first_dir)
        _write_json(Path(args.out), result)
        print(json.dumps(result, indent=2, sort_keys=True))
        if not result["valid"]:
            raise SystemExit(1)
        return
    result = validate_matrix(args.root, args.plan)
    public = {
        key: value for key, value in result.items()
        if key not in ("summaries", "comparisons")
    }
    _write_json(Path(args.validation_out), public)
    _write_rows(Path(args.summary_out), result["summaries"])
    _write_rows(Path(args.comparisons_out), result["comparisons"])
    print(json.dumps(public, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
