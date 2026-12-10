"""Prepare, validate, and export the P9 automatic quality-closure matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from phase2.arrival_traces import generate_arrival_trace, read_trace_csv, write_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature


PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUALITY_ACTIONS = tuple(range(6))
ACTION_ORDER = (0, 5, 2, 4, 1, 3)
T64_ACTIONS = (0, 2, 3, 4)
SAMPLE_SIZE = 100
SAMPLE_SEED = 2919001
REQUESTS = 100
MAX_TOKENS = 32
PLAN_FIELDS = (
    "sequence", "config_id", "npu_tiles", "offload_fraction", "trace_path",
    "trace_hash", "sample_manifest", "sample_manifest_sha256",
)
CAPTION_FIELDS = (
    "branch", "image_id", "frame_id", "image_path", "npu_tiles",
    "offload_fraction", "output_tokens", "caption", "observations",
    "source_path",
)


@dataclass(frozen=True)
class QualitySpec:
    sequence: int
    config_id: str
    npu_tiles: int
    offload_fraction: float
    trace_path: str
    trace_hash: str
    sample_manifest: str
    sample_manifest_sha256: str


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: str | Path, rows: list[dict[str, Any]], fields: tuple[str, ...], *, delimiter: str = ",") -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: str | Path, *, delimiter: str = ",") -> list[dict[str, str]]:
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def sample_coco_manifest(
    captions_json: str | Path,
    output: str | Path,
    *,
    sample_size: int = SAMPLE_SIZE,
    seed: int = SAMPLE_SEED,
) -> list[dict[str, Any]]:
    source = Path(captions_json)
    payload = json.loads(source.read_text())
    images = {int(row["id"]): row for row in payload["images"]}
    references: dict[int, list[str]] = {image_id: [] for image_id in images}
    for annotation in payload["annotations"]:
        references[int(annotation["image_id"])].append(str(annotation["caption"]))
    eligible = sorted(image_id for image_id, refs in references.items() if refs)
    if sample_size <= 0 or sample_size > len(eligible):
        raise ValueError(f"sample_size {sample_size} invalid for {len(eligible)} eligible images")
    chosen = sorted(random.Random(seed).sample(eligible, sample_size))
    rows: list[dict[str, Any]] = []
    for index, image_id in enumerate(chosen):
        image = images[image_id]
        file_name = str(image["file_name"])
        url = str(image.get("coco_url") or f"http://images.cocodataset.org/val2017/{file_name}")
        refs = references[image_id]
        rows.append({
            "selection_index": index,
            "image_id": image_id,
            "file_name": file_name,
            "coco_url": url,
            "width": int(image["width"]),
            "height": int(image["height"]),
            "reference_count": len(refs),
            "references_json": json.dumps(refs, ensure_ascii=False, separators=(",", ":")),
            "selection_seed": seed,
            "captions_json_sha256": sha256_file(source),
        })
    fields = tuple(rows[0])
    _write_csv(output, rows, fields, delimiter="\t")
    return rows


def audit_sample_images(manifest: str | Path, image_dir: str | Path, output: str | Path) -> dict[str, Any]:
    rows = _read_csv(manifest, delimiter="\t")
    root = Path(image_dir)
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for row in rows:
        path = root / row["file_name"]
        if not path.is_file():
            errors.append(f"missing image {row['file_name']}")
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
        except (OSError, ValueError) as error:
            errors.append(f"invalid image {row['file_name']}: {error}")
            continue
        if (width, height) != (int(row["width"]), int(row["height"])):
            errors.append(f"dimension mismatch {row['file_name']}: {(width, height)}")
        records.append({
            "image_id": int(row["image_id"]),
            "file_name": row["file_name"],
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "width": width,
            "height": height,
        })
    result = {
        "valid": not errors and len(records) == len(rows),
        "errors": errors,
        "manifest": str(manifest),
        "manifest_sha256": sha256_file(manifest),
        "image_count": len(records),
        "images": records,
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def matrix_specs(manifest: str | Path, trace_path: str | Path) -> list[QualitySpec]:
    return matrix_specs_for_actions(manifest, trace_path, ACTION_ORDER, "p9-coco")


def matrix_specs_for_actions(
    manifest: str | Path,
    trace_path: str | Path,
    action_order: tuple[int, ...],
    config_prefix: str,
) -> list[QualitySpec]:
    manifest_path = Path(manifest)
    trace = read_trace_csv(trace_path)
    if trace.requests != REQUESTS or trace.target_scv != 0 or trace.rate != 1.0:
        raise ValueError("P9 trace must be 100-request, 1 request/s, target-SCV-0")
    digest = sha256_file(manifest_path)
    return [
        QualitySpec(
            sequence=index,
            config_id=f"{index:03d}-{config_prefix}-knpu-{k}",
            npu_tiles=k,
            offload_fraction=k / 5.0,
            trace_path=str(trace_path),
            trace_hash=trace.trace_hash,
            sample_manifest=str(manifest_path),
            sample_manifest_sha256=digest,
        )
        for index, k in enumerate(action_order, start=1)
    ]


def write_plan(path: str | Path, specs: list[QualitySpec]) -> None:
    _write_csv(path, [asdict(spec) for spec in specs], PLAN_FIELDS, delimiter="\t")


def read_plan(path: str | Path) -> list[QualitySpec]:
    return [QualitySpec(
        sequence=int(row["sequence"]), config_id=row["config_id"],
        npu_tiles=int(row["npu_tiles"]), offload_fraction=float(row["offload_fraction"]),
        trace_path=row["trace_path"], trace_hash=row["trace_hash"],
        sample_manifest=row["sample_manifest"],
        sample_manifest_sha256=row["sample_manifest_sha256"],
    ) for row in _read_csv(path, delimiter="\t")]


def extract_existing_captions(
    p2_root: str | Path,
    output: str | Path,
    *,
    expected_frames: int = 40,
    expected_actions: tuple[int, ...] = QUALITY_ACTIONS,
) -> list[dict[str, Any]]:
    root = Path(p2_root)
    observed: dict[tuple[int, str], list[tuple[int, str, str]]] = {}
    for result_path in sorted(root.glob("configs/*/attempt-*/results.csv")):
        config_path = result_path.parent / "config.json"
        config = json.loads(config_path.read_text())
        if int(config["max_tokens"]) != MAX_TOKENS or config.get("errors"):
            raise ValueError(f"invalid source configuration {config_path}")
        k = int(config["npu_tiles"])
        if k not in expected_actions:
            continue
        for row in _read_csv(result_path):
            key = (k, row["frame_id"])
            observed.setdefault(key, []).append((int(row["output_tokens"]), row["caption"], str(result_path)))
    expected_keys = {(k, frame) for k in expected_actions for frame in {f for _, f in observed}}
    if len({frame for _, frame in observed}) != expected_frames or set(observed) != expected_keys:
        raise ValueError(f"expected {len(expected_actions)} x {expected_frames} keys, found {len(observed)}")
    rows: list[dict[str, Any]] = []
    for (k, frame_id), values in sorted(observed.items()):
        unique = {(tokens, caption) for tokens, caption, _ in values}
        if len(unique) != 1:
            raise ValueError(f"unstable caption for k={k}, frame={frame_id}: {len(unique)} variants")
        tokens, caption = next(iter(unique))
        rows.append({
            "branch": "existing",
            "image_id": frame_id,
            "frame_id": frame_id,
            "image_path": f"data/frames/{frame_id}",
            "npu_tiles": k,
            "offload_fraction": k / 5.0,
            "output_tokens": tokens,
            "caption": caption,
            "observations": len(values),
            "source_path": str(root),
        })
    _write_csv(output, rows, CAPTION_FIELDS)
    return rows


def validate_single(run_dir: str | Path, spec: QualitySpec, *, max_tokens: int = MAX_TOKENS) -> dict[str, Any]:
    path = Path(run_dir)
    errors: list[str] = []
    try:
        if (path / "exit_code.txt").read_text().strip() != "0":
            errors.append("process exit code is not zero")
        config = json.loads((path / "config.json").read_text())
        requests = _read_csv(path / "results.csv")
        tiles = _read_csv(path / "tiles.csv")
        trace = read_trace_csv(path / "trace.csv")
        frozen_trace = read_trace_csv(spec.trace_path)
        sample = _read_csv(spec.sample_manifest, delimiter="\t")
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return {"valid": False, "errors": [f"artifact read failure: {error}"], "summary": {}}
    expected_config = {
        "completed_requests": REQUESTS, "tile_records": REQUESTS * 5,
        "npu_tiles": spec.npu_tiles, "requests": REQUESTS,
        "max_tokens": max_tokens, "tiles_total": 5, "spatial_tiles": 4,
        "thumbnail": True, "frame_count": SAMPLE_SIZE, "target_scv": 0.0,
        "rate": 1.0, "routing_policy": "fixed", "execution_mode": "parallel",
    }
    for key, expected in expected_config.items():
        if config.get(key) != expected:
            errors.append(f"config {key}={config.get(key)!r}, expected {expected!r}")
    if config.get("errors"):
        errors.append(f"harness errors: {config['errors']}")
    if sha256_file(spec.sample_manifest) != spec.sample_manifest_sha256:
        errors.append("sample manifest digest mismatch")
    if trace.trace_hash != spec.trace_hash or frozen_trace.trace_hash != spec.trace_hash:
        errors.append("trace hash mismatch")
    if trace.gaps_s.tobytes() != frozen_trace.gaps_s.tobytes():
        errors.append("saved trace differs from frozen trace")
    if len(requests) != REQUESTS or len(tiles) != REQUESTS * 5:
        errors.append(f"row-count mismatch: {len(requests)} requests, {len(tiles)} tiles")
    expected_frames = sorted(row["file_name"] for row in sample)
    actual_frames = [row["frame_id"] for row in sorted(requests, key=lambda row: int(row["request_id"]))]
    if actual_frames != expected_frames:
        errors.append("request/image order does not match sorted sample manifest")
    if sorted(int(row["request_id"]) for row in requests) != list(range(REQUESTS)):
        errors.append("request IDs are incomplete or duplicated")
    expected_plan = {request_id: make_tile_plan(total_tiles=5, npu_tiles=spec.npu_tiles, request_id=request_id) for request_id in range(REQUESTS)}
    for row in requests:
        request_id = int(row["request_id"])
        if row["error"] or row["fallback_reason"]:
            errors.append(f"request {request_id} has error/fallback")
            break
        if row["trace_hash"] != spec.trace_hash:
            errors.append(f"request {request_id} trace mismatch")
            break
        if row["tile_assignment"] != plan_signature(expected_plan[request_id]):
            errors.append(f"request {request_id} assignment mismatch")
            break
        tokens = int(row["output_tokens"])
        if not 0 <= tokens <= max_tokens or not row["caption"].strip():
            errors.append(f"request {request_id} invalid output")
            break
    expected_tile_ids = {(request_id, tile_index) for request_id in range(REQUESTS) for tile_index in range(5)}
    actual_tile_ids = {(int(row["request_id"]), int(row["tile_index"])) for row in tiles}
    if actual_tile_ids != expected_tile_ids or len(actual_tile_ids) != len(tiles):
        errors.append("tile identities are incomplete or duplicated")
    for row in tiles:
        request_id, tile_index = int(row["request_id"]), int(row["tile_index"])
        device = expected_plan[request_id][tile_index]
        if row["planned_device"] != device or row["actual_device"] != device:
            errors.append(f"tile {request_id}/{tile_index} device mismatch")
            break
    summary = {
        "config_id": spec.config_id,
        "npu_tiles": spec.npu_tiles,
        "requests": len(requests),
        "tiles": len(tiles),
        "trace_hash": spec.trace_hash,
        "captions_unique": len({row["caption"] for row in requests}),
        "tokens_min": min((int(row["output_tokens"]) for row in requests), default=-1),
        "tokens_max": max((int(row["output_tokens"]) for row in requests), default=-1),
    }
    return {"valid": not errors, "errors": errors, "summary": summary}


def validate_matrix(
    root: str | Path,
    plan: str | Path,
    validation_out: str | Path,
    captions_out: str | Path,
    *,
    expected_actions: tuple[int, ...] = QUALITY_ACTIONS,
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    run_root = Path(root)
    specs = read_plan(plan)
    errors: list[str] = []
    summaries: list[dict[str, Any]] = []
    captions: list[dict[str, Any]] = []
    if {spec.npu_tiles for spec in specs} != set(expected_actions) or len(specs) != len(expected_actions):
        errors.append(f"plan does not match expected actions {expected_actions}")
    for spec in specs:
        attempts = sorted((run_root / "configs" / spec.config_id).glob("attempt-*"))
        valid_attempts: list[Path] = []
        for attempt in attempts:
            result = validate_single(attempt, spec, max_tokens=max_tokens)
            if result["valid"]:
                valid_attempts.append(attempt)
        if len(valid_attempts) != 1:
            errors.append(f"{spec.config_id} has {len(valid_attempts)} valid attempts")
            continue
        attempt = valid_attempts[0]
        result = validate_single(attempt, spec, max_tokens=max_tokens)
        summaries.append(result["summary"])
        sample_by_name = {row["file_name"]: row for row in _read_csv(spec.sample_manifest, delimiter="\t")}
        for row in _read_csv(attempt / "results.csv"):
            sample = sample_by_name[row["frame_id"]]
            captions.append({
                "branch": "coco",
                "image_id": sample["image_id"],
                "frame_id": row["frame_id"],
                "image_path": f"data/quality/coco/val2017_sample/{row['frame_id']}",
                "npu_tiles": spec.npu_tiles,
                "offload_fraction": spec.offload_fraction,
                "output_tokens": int(row["output_tokens"]),
                "caption": row["caption"],
                "observations": 1,
                "source_path": str(attempt),
            })
    expected_captions = REQUESTS * len(expected_actions)
    if len(captions) != expected_captions:
        errors.append(f"expected {expected_captions} captions, found {len(captions)}")
    result = {"valid": not errors, "errors": errors, "valid_configurations": len(summaries), "summaries": summaries}
    destination = Path(validation_out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not errors:
        _write_csv(captions_out, sorted(captions, key=lambda row: (int(row["npu_tiles"]), int(row["image_id"]))), CAPTION_FIELDS)
    return result


def validate_smoke(
    root: str | Path,
    manifest: str | Path,
    output: str | Path,
    *,
    actions: tuple[int, ...] = (0, 5),
    max_tokens: int = MAX_TOKENS,
) -> dict[str, Any]:
    smoke_root = Path(root)
    sample = _read_csv(manifest, delimiter="\t")
    expected_frames = sorted(row["file_name"] for row in sample)[:6]
    errors: list[str] = []
    hashes: set[str] = set()
    summaries: list[dict[str, Any]] = []
    for k in actions:
        path = smoke_root / f"k{k}"
        try:
            if (path / "exit_code.txt").read_text().strip() != "0": errors.append(f"k{k} exit nonzero")
            config = json.loads((path / "config.json").read_text())
            requests = _read_csv(path / "results.csv")
            tiles = _read_csv(path / "tiles.csv")
            trace = read_trace_csv(path / "trace.csv")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            errors.append(f"k{k} artifact failure: {error}")
            continue
        hashes.add(trace.trace_hash)
        if config.get("npu_tiles") != k or config.get("requests") != 6 or config.get("frame_count") != SAMPLE_SIZE or config.get("max_tokens") != max_tokens:
            errors.append(f"k{k} config mismatch")
        if config.get("errors") or len(requests) != 6 or len(tiles) != 30:
            errors.append(f"k{k} completion mismatch")
        frames = [row["frame_id"] for row in sorted(requests, key=lambda row: int(row["request_id"]))]
        if frames != expected_frames: errors.append(f"k{k} frame order mismatch")
        for row in requests:
            if row["error"] or row["fallback_reason"] or not row["caption"].strip(): errors.append(f"k{k} invalid request output"); break
        for row in tiles:
            expected = make_tile_plan(total_tiles=5, npu_tiles=k, request_id=int(row["request_id"]))[int(row["tile_index"])]
            if row["planned_device"] != expected or row["actual_device"] != expected: errors.append(f"k{k} device mismatch"); break
        summaries.append({"npu_tiles": k, "requests": len(requests), "tiles": len(tiles), "trace_hash": trace.trace_hash})
    if len(hashes) != 1: errors.append(f"smoke trace hashes differ: {sorted(hashes)}")
    result = {"valid": not errors, "errors": errors, "summaries": summaries}
    _json_result(output, result)
    return result


def _json_result(path: str | Path, result: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


def parse_actions(value: str) -> tuple[int, ...]:
    actions = tuple(int(item) for item in value.split(","))
    if not actions or len(set(actions)) != len(actions) or any(action not in QUALITY_ACTIONS for action in actions):
        raise argparse.ArgumentTypeError("actions must be unique comma-separated integers from 0 through 5")
    return actions


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample-coco")
    sample.add_argument("--captions-json", required=True); sample.add_argument("--out", required=True)
    sample.add_argument("--sample-size", type=int, default=SAMPLE_SIZE); sample.add_argument("--seed", type=int, default=SAMPLE_SEED)
    audit = sub.add_parser("audit-images")
    audit.add_argument("--manifest", required=True); audit.add_argument("--image-dir", required=True); audit.add_argument("--out", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--manifest", required=True); plan.add_argument("--trace", required=True); plan.add_argument("--out", required=True)
    plan.add_argument("--actions", type=parse_actions, default=ACTION_ORDER); plan.add_argument("--config-prefix", default="p9-coco")
    trace = sub.add_parser("make-trace")
    trace.add_argument("--out", required=True); trace.add_argument("--seed", type=int, default=SAMPLE_SEED)
    existing = sub.add_parser("extract-existing")
    existing.add_argument("--p2-root", required=True); existing.add_argument("--out", required=True)
    single = sub.add_parser("validate-single")
    single.add_argument("--run-dir", required=True); single.add_argument("--plan", required=True); single.add_argument("--config-id", required=True); single.add_argument("--out", required=True)
    single.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    matrix = sub.add_parser("validate-matrix")
    matrix.add_argument("--root", required=True); matrix.add_argument("--plan", required=True); matrix.add_argument("--validation-out", required=True); matrix.add_argument("--captions-out", required=True)
    matrix.add_argument("--max-tokens", type=int, default=MAX_TOKENS); matrix.add_argument("--expected-actions", type=parse_actions, default=QUALITY_ACTIONS)
    smoke = sub.add_parser("validate-smoke")
    smoke.add_argument("--root", required=True); smoke.add_argument("--manifest", required=True); smoke.add_argument("--out", required=True)
    smoke.add_argument("--max-tokens", type=int, default=MAX_TOKENS); smoke.add_argument("--actions", type=parse_actions, default=(0, 5))
    args = parser.parse_args()
    if args.command == "sample-coco":
        rows = sample_coco_manifest(args.captions_json, args.out, sample_size=args.sample_size, seed=args.seed); print(json.dumps({"images": len(rows), "seed": args.seed}))
    elif args.command == "audit-images":
        result = audit_sample_images(args.manifest, args.image_dir, args.out); print(json.dumps(result, indent=2, sort_keys=True)); raise SystemExit(0 if result["valid"] else 1)
    elif args.command == "plan":
        specs = matrix_specs_for_actions(args.manifest, args.trace, args.actions, args.config_prefix); write_plan(args.out, specs); print(f"wrote {len(specs)} configurations")
    elif args.command == "make-trace":
        frozen = generate_arrival_trace(requests=REQUESTS, rate=1.0, target_scv=0.0, seed=args.seed, match_duration=True)
        write_trace_csv(frozen, args.out); print(json.dumps({"requests": frozen.requests, "trace_hash": frozen.trace_hash}))
    elif args.command == "extract-existing":
        rows = extract_existing_captions(args.p2_root, args.out); print(json.dumps({"captions": len(rows), "actions": list(QUALITY_ACTIONS)}))
    elif args.command == "validate-single":
        specs = [spec for spec in read_plan(args.plan) if spec.config_id == args.config_id]
        if len(specs) != 1: raise SystemExit(f"config {args.config_id!r} not unique")
        result = validate_single(args.run_dir, specs[0], max_tokens=args.max_tokens); _json_result(args.out, result); print(json.dumps(result, indent=2, sort_keys=True)); raise SystemExit(0 if result["valid"] else 1)
    elif args.command == "validate-matrix":
        result = validate_matrix(args.root, args.plan, args.validation_out, args.captions_out, expected_actions=args.expected_actions, max_tokens=args.max_tokens); print(json.dumps(result, indent=2, sort_keys=True)); raise SystemExit(0 if result["valid"] else 1)
    elif args.command == "validate-smoke":
        result = validate_smoke(args.root, args.manifest, args.out, actions=args.actions, max_tokens=args.max_tokens); print(json.dumps(result, indent=2, sort_keys=True)); raise SystemExit(0 if result["valid"] else 1)


if __name__ == "__main__":
    main()
