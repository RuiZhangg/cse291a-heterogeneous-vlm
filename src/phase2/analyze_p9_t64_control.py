"""Compare the frozen P9 32-token matrix with the focused 64-token control."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ACTIONS = (0, 2, 3, 4)


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0])); writer.writeheader(); writer.writerows(rows)


def caption_summary(old_rows, new_rows):
    old = {(int(row["image_id"]), int(row["npu_tiles"])): row for row in old_rows}
    new = {(int(row["image_id"]), int(row["npu_tiles"])): row for row in new_rows}
    output = []
    for action in ACTIONS:
        keys = sorted(key for key in new if key[1] == action)
        if len(keys) != 100 or any(key not in old for key in keys):
            raise ValueError(f"incomplete paired caption matrix for k={action}")
        output.append({
            "npu_tiles": action,
            "images": len(keys),
            "old_cap32": sum(int(old[key]["output_tokens"]) == 32 for key in keys),
            "new_cap64": sum(int(new[key]["output_tokens"]) == 64 for key in keys),
            "captions_changed": sum(old[key]["caption"] != new[key]["caption"] for key in keys),
            "changed_prior_uncapped": sum(old[key]["caption"] != new[key]["caption"] and int(old[key]["output_tokens"]) < 32 for key in keys),
            "old_token_total": sum(int(old[key]["output_tokens"]) for key in keys),
            "new_token_total": sum(int(new[key]["output_tokens"]) for key in keys),
        })
    return output


def metric_summary(reference32, reference64, clip32, clip64):
    def indexed(rows, branch=None):
        selected = [row for row in rows if branch is None or row.get("branch") == branch]
        return {(int(row["npu_tiles"]), row.get("metric", "CLIPScore")): row for row in selected}
    old_ref, new_ref = indexed(reference32), indexed(reference64)
    old_clip, new_clip = indexed(clip32, "coco"), indexed(clip64, "coco")
    output = []
    for action in ACTIONS:
        for metric in ("CIDEr", "ROUGE_L", "BLEU_4", "CLIPScore"):
            old = old_clip[action, metric] if metric == "CLIPScore" else old_ref[action, metric]
            new = new_clip[action, metric] if metric == "CLIPScore" else new_ref[action, metric]
            prefix = "paired_mean_delta" if metric == "CLIPScore" else "paired_mean_per_image_delta"
            output.append({
                "npu_tiles": action, "metric": metric,
                "delta_vs_k0_32": old[f"{prefix}_vs_k0"],
                "delta_vs_k0_64": new[f"{prefix}_vs_k0"],
                "ci64_low": new["paired_delta_ci_low" if metric == "CLIPScore" else "paired_mean_delta_ci_low"],
                "ci64_high": new["paired_delta_ci_high" if metric == "CLIPScore" else "paired_mean_delta_ci_high"],
            })
    return output


def plot(captions, metrics, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    x = np.arange(len(ACTIONS)); width = 0.25
    axes[0].bar(x-width, [int(r["old_cap32"]) for r in captions], width, label="hit 32-token cap")
    axes[0].bar(x, [int(r["captions_changed"]) for r in captions], width, label="changed at cap 64")
    axes[0].bar(x+width, [int(r["new_cap64"]) for r in captions], width, label="hit 64-token cap")
    axes[0].set(xticks=x, xticklabels=ACTIONS, xlabel="NPU vision tiles k", ylabel="images", title="Which captions changed?")
    axes[0].legend(fontsize=8)
    for metric, marker in (("CIDEr", "o"), ("CLIPScore", "s")):
        rows = [r for r in metrics if r["metric"] == metric and int(r["npu_tiles"]) != 0]
        actions = [int(r["npu_tiles"]) for r in rows]
        axes[1].plot(actions, [float(r["delta_vs_k0_32"]) for r in rows], marker=marker, linestyle="--", label=f"{metric}, 32")
        axes[1].plot(actions, [float(r["delta_vs_k0_64"]) for r in rows], marker=marker, label=f"{metric}, 64")
    axes[1].axhline(0, color="black", linewidth=.8)
    axes[1].set(xlabel="NPU vision tiles k", ylabel="paired mean delta from k=0", title="Placement effect persists at 64 tokens", xticks=(2,3,4))
    axes[1].legend(fontsize=8)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    for name in ("captions32", "captions64", "reference32", "reference64", "clip32", "clip64"):
        parser.add_argument(f"--{name.replace('_','-')}", required=True)
    parser.add_argument("--output-dir", required=True); parser.add_argument("--figure", required=True)
    args = parser.parse_args()
    captions = caption_summary(read_csv(args.captions32), read_csv(args.captions64))
    metrics = metric_summary(read_csv(args.reference32), read_csv(args.reference64), read_csv(args.clip32), read_csv(args.clip64))
    write_csv(Path(args.output_dir) / "caption_change_summary.csv", captions)
    write_csv(Path(args.output_dir) / "placement_delta_comparison.csv", metrics)
    plot(captions, metrics, args.figure)


if __name__ == "__main__":
    main()
