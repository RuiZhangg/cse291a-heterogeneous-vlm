import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from phase2.arrival_traces import generate_arrival_trace, write_trace_csv
from phase2.offload_plan import make_tile_plan, plan_signature
from phase2.p9_quality_closure import (
    CAPTION_FIELDS,
    QUALITY_ACTIONS,
    SAMPLE_SEED,
    audit_sample_images,
    extract_existing_captions,
    matrix_specs,
    matrix_specs_for_actions,
    read_plan,
    sample_coco_manifest,
    sha256_file,
    validate_matrix,
    write_plan,
)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader(); writer.writerows(rows)


class P9QualityTests(unittest.TestCase):
    def test_coco_sample_is_deterministic_and_auditable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = {
                "images": [{"id": i, "file_name": f"{i:012d}.jpg", "width": 8, "height": 6, "coco_url": f"http://example/{i}.jpg"} for i in range(12)],
                "annotations": [{"id": i * 5 + j, "image_id": i, "caption": f"reference {i} {j}"} for i in range(12) for j in range(5)],
            }
            captions = root / "captions.json"; captions.write_text(json.dumps(payload))
            first = root / "first.tsv"; second = root / "second.tsv"
            rows = sample_coco_manifest(captions, first, sample_size=5, seed=17)
            sample_coco_manifest(captions, second, sample_size=5, seed=17)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(len(rows), 5); self.assertTrue(all(row["reference_count"] == 5 for row in rows))
            self.assertTrue(all(row["coco_url"].startswith("http://") for row in rows))
            images = root / "images"; images.mkdir()
            for row in rows: Image.new("RGB", (8, 6), "red").save(images / row["file_name"])
            audit = audit_sample_images(first, images, root / "audit.json")
            self.assertTrue(audit["valid"]); self.assertEqual(audit["image_count"], 5)

    def test_extract_existing_requires_stable_caption(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for k in QUALITY_ACTIONS:
                run = root / "configs" / f"k{k}" / "attempt-001"; run.mkdir(parents=True)
                (run / "config.json").write_text(json.dumps({"max_tokens": 32, "npu_tiles": k, "errors": []}))
                write_csv(run / "results.csv", [
                    {"frame_id": frame, "output_tokens": 4, "caption": f"caption {k} {frame}"}
                    for _ in range(3) for frame in ("a.jpg", "b.jpg")
                ])
            rows = extract_existing_captions(root, root / "out.csv", expected_frames=2)
            self.assertEqual(len(rows), 12); self.assertEqual(tuple(rows[0]), CAPTION_FIELDS)
            self.assertTrue(all(row["observations"] == 3 for row in rows))
            result_path = root / "configs" / "k3" / "attempt-001" / "results.csv"
            with result_path.open() as handle:
                changed = list(csv.DictReader(handle))
            changed[-1]["caption"] = "different"
            write_csv(result_path, changed)
            with self.assertRaisesRegex(ValueError, "unstable caption"):
                extract_existing_captions(root, root / "bad.csv", expected_frames=2)

    def test_complete_matrix_validation_and_caption_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "sample.tsv"
            manifest_rows = [{
                "selection_index": i, "image_id": 1000 + i, "file_name": f"{i:012d}.jpg",
                "coco_url": f"https://example/{i}.jpg", "width": 8, "height": 6,
                "reference_count": 5, "references_json": json.dumps([f"ref {j}" for j in range(5)]),
                "selection_seed": SAMPLE_SEED, "captions_json_sha256": "a" * 64,
            } for i in range(100)]
            with manifest.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=tuple(manifest_rows[0]), delimiter="\t"); writer.writeheader(); writer.writerows(manifest_rows)
            trace = generate_arrival_trace(requests=100, rate=1.0, target_scv=0.0, seed=SAMPLE_SEED, match_duration=True)
            trace_path = root / "trace.csv"; write_trace_csv(trace, trace_path)
            plan_path = root / "plan.tsv"; write_plan(plan_path, matrix_specs(manifest, trace_path))
            self.assertEqual({spec.npu_tiles for spec in read_plan(plan_path)}, set(QUALITY_ACTIONS))
            run_root = root / "run"
            for spec in read_plan(plan_path):
                attempt = run_root / "configs" / spec.config_id / "attempt-001"; attempt.mkdir(parents=True)
                (attempt / "exit_code.txt").write_text("0\n"); write_trace_csv(trace, attempt / "trace.csv")
                (attempt / "config.json").write_text(json.dumps({
                    "completed_requests": 100, "tile_records": 500, "npu_tiles": spec.npu_tiles,
                    "requests": 100, "max_tokens": 32, "tiles_total": 5, "spatial_tiles": 4,
                    "thumbnail": True, "frame_count": 100, "target_scv": 0.0, "rate": 1.0,
                    "routing_policy": "fixed", "execution_mode": "parallel", "errors": [],
                }))
                request_rows = []
                tile_rows = []
                for request_id, sample in enumerate(sorted(manifest_rows, key=lambda row: row["file_name"])):
                    tile_plan = make_tile_plan(total_tiles=5, npu_tiles=spec.npu_tiles, request_id=request_id)
                    request_rows.append({
                        "request_id": request_id, "frame_id": sample["file_name"], "error": "", "fallback_reason": "",
                        "trace_hash": trace.trace_hash, "tile_assignment": plan_signature(tile_plan),
                        "output_tokens": 5, "caption": f"caption k{spec.npu_tiles} image {request_id}",
                    })
                    for tile_index, device in enumerate(tile_plan):
                        tile_rows.append({"request_id": request_id, "tile_index": tile_index, "planned_device": device, "actual_device": device})
                write_csv(attempt / "results.csv", request_rows); write_csv(attempt / "tiles.csv", tile_rows)
            result = validate_matrix(run_root, plan_path, root / "validation.json", root / "captions.csv")
            self.assertTrue(result["valid"], result["errors"]); self.assertEqual(result["valid_configurations"], 6)
            with (root / "captions.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 600)

            control_plan = root / "control-plan.tsv"
            control_specs = matrix_specs_for_actions(manifest, trace_path, (0, 2, 3, 4), "p9-t64-coco")
            write_plan(control_plan, control_specs)
            self.assertEqual([spec.npu_tiles for spec in control_specs], [0, 2, 3, 4])
            self.assertEqual(control_specs[1].config_id, "002-p9-t64-coco-knpu-2")
            control_root = root / "control"
            for spec in control_specs:
                attempt = control_root / "configs" / spec.config_id / "attempt-001"; attempt.mkdir(parents=True)
                (attempt / "exit_code.txt").write_text("0\n"); write_trace_csv(trace, attempt / "trace.csv")
                (attempt / "config.json").write_text(json.dumps({
                    "completed_requests": 100, "tile_records": 500, "npu_tiles": spec.npu_tiles,
                    "requests": 100, "max_tokens": 64, "tiles_total": 5, "spatial_tiles": 4,
                    "thumbnail": True, "frame_count": 100, "target_scv": 0.0, "rate": 1.0,
                    "routing_policy": "fixed", "execution_mode": "parallel", "errors": [],
                }))
                request_rows = []
                tile_rows = []
                for request_id, sample in enumerate(sorted(manifest_rows, key=lambda row: row["file_name"])):
                    tile_plan = make_tile_plan(total_tiles=5, npu_tiles=spec.npu_tiles, request_id=request_id)
                    request_rows.append({
                        "request_id": request_id, "frame_id": sample["file_name"], "error": "", "fallback_reason": "",
                        "trace_hash": trace.trace_hash, "tile_assignment": plan_signature(tile_plan),
                        "output_tokens": 40, "caption": f"long caption k{spec.npu_tiles} image {request_id}",
                    })
                    for tile_index, device in enumerate(tile_plan):
                        tile_rows.append({"request_id": request_id, "tile_index": tile_index, "planned_device": device, "actual_device": device})
                write_csv(attempt / "results.csv", request_rows); write_csv(attempt / "tiles.csv", tile_rows)
            control_result = validate_matrix(
                control_root, control_plan, root / "control-validation.json", root / "control-captions.csv",
                expected_actions=(0, 2, 3, 4), max_tokens=64,
            )
            self.assertTrue(control_result["valid"], control_result["errors"])
            with (root / "control-captions.csv").open() as handle:
                self.assertEqual(len(list(csv.DictReader(handle))), 400)


if __name__ == "__main__":
    unittest.main()
