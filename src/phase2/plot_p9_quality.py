import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def float_or_nan(value):
    return float(value) if value != "" else float("nan")


def plot(reference_path, clipscore_path, output_stem):
    reference = read_rows(reference_path)
    clipscore = read_rows(clipscore_path)
    actions = list(range(6))
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)

    axis = axes[0, 0]
    for metric, color, marker in (("CIDEr", "#b2182b", "o"), ("ROUGE_L", "#2166ac", "s"), ("BLEU_4", "#4d9221", "^")):
        rows = [row for row in reference if row["metric"] == metric]
        values = [float(row["paired_mean_per_image_delta_vs_k0"]) for row in rows]
        low = [value - float(row["paired_mean_delta_ci_low"]) for value, row in zip(values, rows)]
        high = [float(row["paired_mean_delta_ci_high"]) - value for value, row in zip(values, rows)]
        axis.errorbar(actions, values, yerr=[low, high], color=color, marker=marker, capsize=3, label=metric)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title="A. COCO reference-metric paired deltas", xlabel="NPU vision tiles k (of 5)", ylabel="Mean per-image delta vs k=0")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[0, 1]
    rows = [row for row in clipscore if row["branch"] == "coco"]
    values = [float(row["paired_mean_delta_vs_k0"]) for row in rows]
    low = [value - float(row["paired_delta_ci_low"]) for value, row in zip(values, rows)]
    high = [float(row["paired_delta_ci_high"]) - value for value, row in zip(values, rows)]
    axis.errorbar(actions, values, yerr=[low, high], color="#762a83", marker="o", capsize=3)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title="B. COCO image-grounded CLIPScore", xlabel="NPU vision tiles k (of 5)", ylabel="Paired mean delta vs k=0")

    axis = axes[1, 0]
    rows = [row for row in clipscore if row["branch"] == "existing"]
    for field, label, color, marker in (
        ("paired_mean_delta_vs_k0", "all 40 frames", "#1b7837", "o"),
        ("people_mean_delta_vs_k0", "people video", "#5aae61", "s"),
        ("traffic_mean_delta_vs_k0", "traffic video", "#00441b", "^"),
    ):
        axis.plot(actions, [float(row[field]) for row in rows], marker=marker, color=color, label=label)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title="C. Existing-frame CLIPScore (descriptive)", xlabel="NPU vision tiles k (of 5)", ylabel="Mean delta vs k=0")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1, 1]
    cider = [row for row in reference if row["metric"] == "CIDEr"]
    agreement = [float(row["exact_agreement_vs_k0"]) for row in cider]
    edit = [float(row["mean_normalized_edit_distance_vs_k0"]) for row in cider]
    axis.plot(actions, agreement, marker="o", color="#0571b0", label="exact agreement")
    axis.plot(actions, edit, marker="s", color="#ca0020", label="normalized edit distance")
    axis.set_ylim(-0.03, 1.03)
    axis.set(title="D. Placement changes caption wording", xlabel="NPU vision tiles k (of 5)", ylabel="Fraction / normalized distance")
    axis.legend(frameon=False, fontsize=8)

    for axis in axes.flat:
        axis.set_xticks(actions)
        axis.grid(axis="y", alpha=0.25)

    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=220)
    figure.savefig(output_stem.with_suffix(".pdf"))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--clipscore", required=True)
    parser.add_argument("--output-stem", required=True)
    args = parser.parse_args()
    plot(args.reference, args.clipscore, args.output_stem)


if __name__ == "__main__":
    main()
