import argparse
import csv
import json
from pathlib import Path

from phase2.analyze_p9_quality import paired_bootstrap_interval, percentile, write_csv


CLIP_MODEL = "ViT-B/32"
CLIP_PREFIX = "A photo depicts "
CLIP_WEIGHT = 2.5
OPENAI_CLIP_REVISION = "d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"


def read_branch(path, branch, image_root, actions=tuple(range(6))):
    rows = []
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            action = int(row["npu_tiles"])
            image_path = Path(image_root) / Path(row["image_path"]).name if branch == "coco" else Path(row["image_path"])
            rows.append({
                "branch": branch,
                "image_id": row["image_id"],
                "group": row["frame_id"].split("/", 1)[0] if branch == "existing" else "coco",
                "image_path": str(image_path),
                "npu_tiles": action,
                "caption": row["caption"],
            })
    expected_images = 100 if branch == "coco" else 40
    if len(rows) != expected_images * len(actions):
        raise ValueError(f"{branch}: expected {expected_images * len(actions)} rows, got {len(rows)}")
    keys = {(row["image_id"], row["npu_tiles"]) for row in rows}
    if len(keys) != len(rows) or {row["npu_tiles"] for row in rows} != set(actions):
        raise ValueError(f"{branch}: incomplete or duplicate matrix")
    missing = sorted({row["image_path"] for row in rows if not Path(row["image_path"]).is_file()})
    if missing:
        raise ValueError(f"{branch}: missing images: {missing[:3]}")
    return rows


def encode_clip(rows, download_root, batch_size=64):
    import clip
    import numpy as np
    import torch
    from PIL import Image

    device = "cpu"
    model, preprocess = clip.load(CLIP_MODEL, device=device, jit=False, download_root=str(download_root))
    model.eval()
    paths = sorted({row["image_path"] for row in rows})
    image_features = {}
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            images = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in batch_paths]).to(device)
            features = model.encode_image(images).cpu().numpy()
            features /= np.sqrt(np.sum(features ** 2, axis=1, keepdims=True))
            image_features.update(zip(batch_paths, features))
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            tokens = clip.tokenize([CLIP_PREFIX + row["caption"] for row in batch], truncate=True).to(device)
            text = model.encode_text(tokens).cpu().numpy()
            text /= np.sqrt(np.sum(text ** 2, axis=1, keepdims=True))
            for row, feature in zip(batch, text):
                row["CLIPScore"] = float(CLIP_WEIGHT * max(float(np.dot(image_features[row["image_path"]], feature)), 0.0))
    return rows, {"torch": torch.__version__, "clip_model": CLIP_MODEL, "device": device}


def summarize(rows):
    output = []
    for branch in ("existing", "coco"):
        branch_rows = [row for row in rows if row["branch"] == branch]
        base = {row["image_id"]: row["CLIPScore"] for row in branch_rows if row["npu_tiles"] == 0}
        for action in sorted({row["npu_tiles"] for row in branch_rows}):
            action_rows = [row for row in branch_rows if row["npu_tiles"] == action]
            values = [row["CLIPScore"] for row in action_rows]
            deltas = [row["CLIPScore"] - base[row["image_id"]] for row in action_rows]
            if branch == "coco":
                low, high = paired_bootstrap_interval(deltas)
            else:
                low, high = "", ""
            group_delta = {}
            for group in sorted({row["group"] for row in action_rows}):
                selected = [row["CLIPScore"] - base[row["image_id"]] for row in action_rows if row["group"] == group]
                group_delta[group] = sum(selected) / len(selected)
            output.append({
                "branch": branch,
                "npu_tiles": action,
                "images": len(action_rows),
                "mean_CLIPScore": sum(values) / len(values),
                "median_CLIPScore": percentile(values, 0.5),
                "paired_mean_delta_vs_k0": sum(deltas) / len(deltas),
                "paired_delta_ci_low": low,
                "paired_delta_ci_high": high,
                "people_mean_delta_vs_k0": group_delta.get("people", ""),
                "traffic_mean_delta_vs_k0": group_delta.get("traffic", ""),
            })
    return output


def analyze(existing_captions, coco_captions, coco_images, download_root, output_dir, coco_actions=tuple(range(6))):
    rows = read_branch(existing_captions, "existing", ".") + read_branch(coco_captions, "coco", coco_images, coco_actions)
    rows, runtime = encode_clip(rows, download_root)
    summary = summarize(rows)
    output_dir = Path(output_dir)
    write_csv(output_dir / "clipscore_per_image.csv", rows)
    write_csv(output_dir / "clipscore_summary.csv", summary)
    metadata = {
        **runtime,
        "openai_clip_revision": OPENAI_CLIP_REVISION,
        "prefix": CLIP_PREFIX,
        "weight": CLIP_WEIGHT,
        "precision": "float32",
        "existing_frame_inference": "descriptive overall and per-sequence deltas; no naive 40-frame CI",
        "coco_inference": "paired 100-image bootstrap, seed 2919001, 10000 samples",
    }
    (output_dir / "clipscore_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing-captions", required=True)
    parser.add_argument("--coco-captions", required=True)
    parser.add_argument("--coco-images", required=True)
    parser.add_argument("--download-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--coco-actions", default="0,1,2,3,4,5")
    args = parser.parse_args()
    actions = tuple(int(value) for value in args.coco_actions.split(","))
    print(json.dumps(analyze(args.existing_captions, args.coco_captions, args.coco_images, args.download_root, args.output_dir, actions), indent=2))


if __name__ == "__main__":
    main()
