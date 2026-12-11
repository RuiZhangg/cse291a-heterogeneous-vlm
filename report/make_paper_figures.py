#!/usr/bin/env python3
"""Generate publication-facing figures for the final report.

All source measurements come from the frozen analysis CSVs in results/phase2.
The generated files deliberately omit internal experiment identifiers.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures" / "paper"
OUT.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "figure.dpi": 180,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

BLUE = "#3568A8"
ORANGE = "#D9822B"
GREEN = "#3F8F6B"
RED = "#B44C43"
GRAY = "#666666"


def read_csv(rel: str) -> list[dict[str, str]]:
    with (ROOT / rel).open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def system_figure() -> None:
    fig, ax = plt.subplots(figsize=(3.35, 1.55))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    ax.axis("off")

    def box(x, y, w, h, text, color, lw=0.9, fontsize=6.0):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
            facecolor=color, edgecolor="#333333", linewidth=lw
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=8, linewidth=0.8, color="#333333"))

    box(0.1, 1.75, 1.45, 1.45, "CPU\npreprocess\nroute", "#ECECEC")
    box(2.0, 3.15, 1.75, 1.15, "$5-k$ tiles\nGPU vision", "#DCE8F6", fontsize=6.4)
    box(2.0, 0.65, 1.75, 1.15, "$k$ tiles\nNPU vision", "#F8E3CF", fontsize=6.4)
    box(4.35, 1.75, 1.55, 1.45, "ordered\nfeature\nreassembly", "#E7EFEA")
    box(6.55, 1.35, 3.25, 2.25,
        "serialized GPU language\nembedding + insertion\nprefill + decoding",
        "#DCE8F6", fontsize=5.2)

    arrow(1.55, 2.75, 2.0, 3.55)
    arrow(1.55, 2.15, 2.0, 1.25)
    arrow(3.75, 3.55, 4.35, 2.75)
    arrow(3.75, 1.25, 4.35, 2.15)
    arrow(5.9, 2.48, 6.55, 2.48)

    ax.text(2.88, 4.63, "only vision tiles move", ha="center", va="center",
            color="#333333", fontsize=6.4, fontweight="bold")
    ax.plot([1.9, 3.85], [4.43, 4.43], color="#333333", linewidth=0.7)
    ax.text(8.17, 0.58, "language never moves to NPU", ha="center", va="center",
            color=BLUE, fontsize=6.1, fontweight="bold")
    save(fig, "system_pipeline")


def response_surface() -> None:
    rows = read_csv("results/phase2/p2_offload_spectrum/target_surface.csv")
    scvs = sorted({float(r["target_scv"]) for r in rows})
    ks = sorted({int(r["npu_tiles"]) for r in rows})
    mats = []
    for metric in ("e2e_ms_p50_mean", "e2e_ms_p95_mean"):
        mats.append(np.array([[next(float(r[metric]) for r in rows
                                    if float(r["target_scv"]) == s and int(r["npu_tiles"]) == k)
                               for k in ks] for s in scvs]) / 1000.0)

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.38), constrained_layout=True)
    titles = ["(a) Typical latency (p50)", "(b) Tail latency (p95)"]
    for ax, mat, title in zip(axes, mats, titles):
        im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", origin="upper")
        ax.set_title(title, fontweight="bold", pad=4)
        ax.set_xlabel("NPU vision tiles $k$ (out of 5)")
        ax.set_xticks(range(len(ks)), ks)
        ax.set_yticks(range(len(scvs)), [f"{s:g}" for s in scvs])
        ax.set_ylabel("interarrival SCV")
        for i in range(len(scvs)):
            best = int(np.argmin(mat[i]))
            for j in range(len(ks)):
                color = "white" if mat[i, j] > 0.65 * mat.max() else "black"
                weight = "bold" if j == best else "normal"
                marker = "*" if j == best else ""
                ax.text(j, i, f"{mat[i,j]:.2f}{marker}", ha="center", va="center",
                        fontsize=6.5, color=color, fontweight=weight)
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        cbar.set_label("E2E latency (s)")
    save(fig, "arrival_offload_surface")


def mechanism_figure() -> None:
    surface = read_csv("results/phase2/p2_offload_spectrum/target_surface.csv")
    serial = read_csv("results/phase2/p4_serial_control/target_means.csv")
    persistence = read_csv("results/phase2/p6b_m1/m1_surface.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.25), constrained_layout=True)

    # Panel a: remove only heterogeneous overlap for periodic traffic, k=2.
    periodic = [r for r in serial if r["target_scv"] == "0.0" and r["npu_tiles"] == "2"]
    gpu_first = next(r for r in periodic if r["serial_order"] == "GPU_FIRST")
    npu_first = next(r for r in periodic if r["serial_order"] == "NPU_FIRST")
    vals = [float(gpu_first["all_gpu_e2e_ms_p50_mean"]),
            float(gpu_first["parallel_e2e_ms_p50_mean"]),
            float(gpu_first["serial_e2e_ms_p50_mean"]),
            float(npu_first["serial_e2e_ms_p50_mean"])]
    labels = ["all\nGPU", "parallel\n$k=2$", "serial\nGPU first", "serial\nNPU first"]
    axes[0].bar(range(4), np.array(vals) / 1000, color=[GRAY, GREEN, ORANGE, ORANGE])
    axes[0].set_xticks(range(4), labels)
    axes[0].set_ylabel("E2E p50 (s)")
    axes[0].set_ylim(0.55, 0.98)
    axes[0].set_title("(a) Removing overlap removes\nthe regular-traffic gain", fontweight="bold")
    for i, v in enumerate(vals):
        axes[0].text(i, v / 1000 + 0.012, f"{v:.0f}", ha="center", fontsize=6.5)

    # Panel b: offload protects the shared decoder as traffic becomes irregular.
    for scv, color in [(0.0, GRAY), (1.0, BLUE), (4.0, RED)]:
        rr = sorted((r for r in surface if float(r["target_scv"]) == scv),
                    key=lambda r: int(r["npu_tiles"]))
        axes[1].plot([int(r["npu_tiles"]) for r in rr],
                     [float(r["decoder_wait_ms_p95_mean"]) / 1000 for r in rr],
                     marker="o", linewidth=1.3, markersize=3.4, label=f"SCV {scv:g}", color=color)
    axes[1].set_xlabel("NPU vision tiles $k$")
    axes[1].set_ylabel("decoder wait p95 (s)")
    axes[1].set_xticks(range(6))
    axes[1].set_title("(b) Offload protects the\nserialized GPU language path", fontweight="bold")
    axes[1].legend(frameon=False, loc="upper right")

    # Panel c: order still matters when rate, SCV, and gap values are fixed.
    for scv, color, marker in [(1.0, BLUE, "o"), (4.0, RED, "s")]:
        rhos = sorted({float(r["rho"]) for r in persistence if float(r["target_scv"]) == scv})
        best = []
        for rho in rhos:
            vals_r = [float(r["e2e_ms_p95_mean"]) for r in persistence
                      if float(r["target_scv"]) == scv and float(r["rho"]) == rho]
            best.append(min(vals_r) / 1000)
        axes[2].plot(rhos, best, marker=marker, color=color, linewidth=1.4,
                     markersize=3.5, label=f"SCV {scv:g}")
    axes[2].set_xlabel("gap-order persistence $\\rho$")
    axes[2].set_ylabel("best static E2E p95 (s)")
    axes[2].set_title("(c) Same gaps, different order:\nlonger bursts amplify tails", fontweight="bold")
    axes[2].legend(frameon=False, loc="upper left")
    save(fig, "mechanism_summary")


def policy_figure() -> None:
    pairs = read_csv("results/phase2/p11_policy/analysis/p11_policy_pairs.csv")
    arrival = [r for r in pairs if r["policy"] == "arrival" and
               r["metric"] in ("e2e_ms_p50", "e2e_ms_p95")]
    keys = sorted({(r["rate"], r["target_scv"], r["rho"], r["seed"], r["block"])
                   for r in arrival})
    # Keep one trace order for both metrics: increasing p50 improvement.
    p50 = {k: float(next(r["pct_vs_fixed4"] for r in arrival
                         if (r["rate"], r["target_scv"], r["rho"], r["seed"], r["block"]) == k
                         and r["metric"] == "e2e_ms_p50")) for k in keys}
    order = sorted(keys, key=lambda k: p50[k])

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.25),
                             gridspec_kw={"width_ratios": [1.35, 1.35, 0.9]},
                             constrained_layout=True)
    for ax, metric, title in zip(axes[:2], ("e2e_ms_p50", "e2e_ms_p95"),
                                 ("(a) Held-out p50", "(b) Held-out p95")):
        vals = [float(next(r["pct_vs_fixed4"] for r in arrival
                           if (r["rate"], r["target_scv"], r["rho"], r["seed"], r["block"]) == k
                           and r["metric"] == metric)) for k in order]
        colors = [GREEN if v < 0 else RED for v in vals]
        ax.bar(range(len(vals)), vals, color=colors, width=0.8)
        ax.axhline(0, color="#222222", linewidth=0.7)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("fresh trace (shared order)")
        ax.set_ylabel(r"change vs. fixed $k=4$ (\%)")
        ax.set_xticks([0, 3, 7, 11, 15], [1, 4, 8, 12, 16])

    # The negative-result panel makes the design lesson explicit.
    agg = read_csv("results/phase2/p7_stationary/p7_stationary_aggregate.csv")
    final_agg = read_csv("results/phase2/p11_policy/analysis/p11_aggregate.csv")
    labels = ["queue-aware\n(dev.)", "arrival\n(dev.)", "multi-scale\n(held-out)"]
    p50_vals = [10.035, -5.053, -4.750]
    p95_vals = [10.035, -0.048, -2.140]
    # Read values instead of relying on the rounded display constants above.
    p50_vals[0] = float(next(r["pct_vs_fixed4_median"] for r in agg
                             if r["policy"] == "queue" and r["metric"] == "e2e_ms_p50"))
    p50_vals[1] = float(next(r["pct_vs_fixed4_median"] for r in agg
                             if r["policy"] == "arrival" and r["metric"] == "e2e_ms_p50"))
    p50_vals[2] = float(next(r["pct_vs_fixed4_median"] for r in final_agg
                             if r["policy"] == "arrival" and r["metric"] == "e2e_ms_p50" and r["rate"] == "all"))
    p95_vals[0] = float(next(r["pct_vs_fixed4_median"] for r in agg
                             if r["policy"] == "queue" and r["metric"] == "e2e_ms_p95"))
    p95_vals[1] = float(next(r["pct_vs_fixed4_median"] for r in agg
                             if r["policy"] == "arrival" and r["metric"] == "e2e_ms_p95"))
    p95_vals[2] = float(next(r["pct_vs_fixed4_median"] for r in final_agg
                             if r["policy"] == "arrival" and r["metric"] == "e2e_ms_p95" and r["rate"] == "all"))
    x = np.arange(3)
    axes[2].bar(x - 0.18, p50_vals, width=0.36, label="p50", color=BLUE)
    axes[2].bar(x + 0.18, p95_vals, width=0.36, label="p95", color=ORANGE)
    axes[2].axhline(0, color="#222222", linewidth=0.7)
    axes[2].set_xticks(x, labels, rotation=0, ha="center")
    axes[2].tick_params(axis="x", labelsize=6.1)
    axes[2].set_ylabel(r"median change (\%)")
    axes[2].set_title("(c) More state can hurt", fontweight="bold")
    axes[2].legend(frameon=False, loc="upper right")
    save(fig, "policy_results")


if __name__ == "__main__":
    system_figure()
    response_surface()
    mechanism_figure()
    policy_figure()
