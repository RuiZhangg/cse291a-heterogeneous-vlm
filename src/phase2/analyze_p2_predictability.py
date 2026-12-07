"""Analyze whether arrival-history signals predict P2's useful offload region.

This is a diagnostic analysis, not a deployable-policy evaluation.  It aligns
the six P2 executions of each frozen arrival trace by request ID, constructs
features using only arrivals at or before the current request, and evaluates
simple lookup rules with leave-one-seed-out cross-validation.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


K_VALUES = tuple(range(6))
WINDOWS = (1.0, 2.0, 5.0)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values: Iterable[float], q: float) -> float:
    return float(np.percentile(np.asarray(list(values), dtype=float), q))


def arrival_features(arrivals: list[float], index: int) -> dict[str, float | int]:
    now = arrivals[index]
    gaps = np.diff(np.asarray(arrivals[: index + 1], dtype=float))
    recent = gaps[-10:]
    result: dict[str, float | int] = {
        "prior_gap_s": float(gaps[-1]) if gaps.size else float("nan"),
        "recent_gap_mean_s": float(recent.mean()) if recent.size else float("nan"),
        "recent_gap_min_s": float(recent.min()) if recent.size else float("nan"),
        "recent_gap_scv": (
            float(recent.var() / recent.mean() ** 2)
            if recent.size >= 2 and recent.mean() > 0 else float("nan")
        ),
    }
    previous = arrivals[:index]
    for window in WINDOWS:
        result[f"previous_arrivals_{window:g}s"] = sum(
            1 for value in previous if now - value <= window
        )
    return result


def load_counterfactuals(root: Path) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    summary = read_rows(root / "summary.csv")
    indexed: dict[tuple[int, float, int], dict[str, str]] = {}
    for row in summary:
        key = (int(row["seed"]), float(row["target_scv"]), int(row["npu_tiles"]))
        if key in indexed:
            raise ValueError(f"duplicate summary key: {key}")
        indexed[key] = row

    trace_keys = sorted({(seed, scv) for seed, scv, _ in indexed})
    output: list[dict[str, Any]] = []
    for seed, target_scv in trace_keys:
        by_k: dict[int, list[dict[str, str]]] = {}
        for k in K_VALUES:
            row = indexed[(seed, target_scv, k)]
            by_k[k] = read_rows(root / row["attempt_path"] / "results.csv")
        reference = by_k[0]
        ids = [row["request_id"] for row in reference]
        frames = [row["frame_id"] for row in reference]
        arrivals = [float(row["planned_arrival_s"]) for row in reference]
        for k in K_VALUES[1:]:
            if [row["request_id"] for row in by_k[k]] != ids:
                raise ValueError(f"request mismatch for seed={seed}, SCV={target_scv}, k={k}")
            if [row["frame_id"] for row in by_k[k]] != frames:
                raise ValueError(f"frame mismatch for seed={seed}, SCV={target_scv}, k={k}")
            other = [float(row["planned_arrival_s"]) for row in by_k[k]]
            if not np.allclose(arrivals, other, atol=1e-9, rtol=0):
                raise ValueError(f"arrival mismatch for seed={seed}, SCV={target_scv}, k={k}")

        for index, request_id in enumerate(ids):
            ttft = {k: float(by_k[k][index]["external_ttft_ms"]) for k in K_VALUES}
            minimum = min(ttft.values())
            best_k = min(k for k, value in ttft.items() if value == minimum)
            item: dict[str, Any] = {
                "seed": seed,
                "target_scv": target_scv,
                "realized_scv": float(reference[index]["realized_scv"]),
                "request_id": int(request_id),
                "frame_id": frames[index],
                "planned_arrival_s": arrivals[index],
                **arrival_features(arrivals, index),
                "best_k": best_k,
                "oracle_ttft_ms": minimum,
            }
            for k in K_VALUES:
                item[f"ttft_k{k}_ms"] = ttft[k]
            output.append(item)
    return output, summary


def choose_best_k(rows: list[dict[str, Any]]) -> int:
    return min(
        K_VALUES,
        key=lambda k: (np.mean([float(row[f"ttft_k{k}_ms"]) for row in rows]), k),
    )


def density_bin(row: dict[str, Any]) -> str:
    count = int(row["previous_arrivals_2s"])
    return str(count) if count <= 2 else "3+"


def cross_validated_policies(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    choices: list[dict[str, Any]] = []
    for held_seed in sorted({int(row["seed"]) for row in rows}):
        train = [row for row in rows if int(row["seed"]) != held_seed]
        test = [row for row in rows if int(row["seed"]) == held_seed]
        for target in sorted({float(row["target_scv"]) for row in test}):
            train_target = [row for row in train if float(row["target_scv"]) == target]
            static_k = choose_best_k(train_target)
            density_lookup: dict[str, int] = {}
            for bucket in ("0", "1", "2", "3+"):
                selected = [row for row in train_target if density_bin(row) == bucket]
                density_lookup[bucket] = choose_best_k(selected) if len(selected) >= 12 else static_k
            for row in [item for item in test if float(item["target_scv"]) == target]:
                for policy, selected_k in (
                    ("global_scv_lookup", static_k),
                    ("scv_plus_2s_density", density_lookup[density_bin(row)]),
                    ("per_request_oracle", int(row["best_k"])),
                ):
                    choices.append({
                        "held_seed": held_seed,
                        "target_scv": target,
                        "request_id": int(row["request_id"]),
                        "policy": policy,
                        "selected_k": selected_k,
                        "best_k": int(row["best_k"]),
                        "ttft_ms": float(row[f"ttft_k{selected_k}_ms"]),
                        "oracle_ttft_ms": float(row["oracle_ttft_ms"]),
                        "regret_ms": float(row[f"ttft_k{selected_k}_ms"]) - float(row["oracle_ttft_ms"]),
                    })

    summaries: list[dict[str, Any]] = []
    group_keys = sorted({(int(row["held_seed"]), float(row["target_scv"]), row["policy"]) for row in choices})
    for seed, target, policy in group_keys:
        group = [row for row in choices if int(row["held_seed"]) == seed and float(row["target_scv"]) == target and row["policy"] == policy]
        summaries.append({
            "held_seed": seed,
            "target_scv": target,
            "policy": policy,
            "request_count": len(group),
            "ttft_mean_ms": float(np.mean([row["ttft_ms"] for row in group])),
            "ttft_p50_ms": percentile((row["ttft_ms"] for row in group), 50),
            "ttft_p95_ms": percentile((row["ttft_ms"] for row in group), 95),
            "regret_mean_ms": float(np.mean([row["regret_ms"] for row in group])),
            "regret_p95_ms": percentile((row["regret_ms"] for row in group), 95),
            "exact_best_k_fraction": float(np.mean([row["selected_k"] == row["best_k"] for row in group])),
        })
    return choices, summaries


def trace_summaries(rows: list[dict[str, Any]], choices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for seed, target in sorted({(int(row["seed"]), float(row["target_scv"])) for row in rows}):
        group = [row for row in rows if int(row["seed"]) == seed and float(row["target_scv"]) == target]
        static_choice = next(
            int(row["selected_k"]) for row in choices
            if int(row["held_seed"]) == seed and float(row["target_scv"]) == target and row["policy"] == "global_scv_lookup"
        )
        best = [int(row["best_k"]) for row in group]
        transitions = sum(left != right for left, right in zip(best, best[1:]))
        item: dict[str, Any] = {
            "seed": seed,
            "target_scv": target,
            "realized_scv": float(group[0]["realized_scv"]),
            "request_count": len(group),
            "trace_static_k_loso": static_choice,
            "oracle_k_switch_fraction": transitions / max(1, len(best) - 1),
            "oracle_advantage_over_static_mean_ms": float(np.mean([
                float(row[f"ttft_k{static_choice}_ms"]) - float(row["oracle_ttft_ms"])
                for row in group
            ])),
        }
        for k in K_VALUES:
            item[f"best_k{k}_fraction"] = float(np.mean([value == k for value in best]))
        output.append(item)
    return output


def rankdata(values: list[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    order = np.argsort(array, kind="mergesort")
    ranks = np.empty(len(array), dtype=float)
    start = 0
    while start < len(array):
        end = start + 1
        while end < len(array) and array[order[end]] == array[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def spearman(left: list[float], right: list[float]) -> float:
    x, y = rankdata(left), rankdata(right)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def queue_correlations(root: Path, summary: list[dict[str, str]]) -> list[dict[str, Any]]:
    fields = (
        "gpu_tiles_outstanding_at_arrival",
        "npu_tiles_outstanding_at_arrival",
        "decoder_requests_outstanding_at_arrival",
    )
    grouped: dict[tuple[float, int], list[dict[str, str]]] = defaultdict(list)
    for item in summary:
        requests = read_rows(root / item["attempt_path"] / "results.csv")
        grouped[(float(item["target_scv"]), int(item["npu_tiles"]))].extend(requests)
    output: list[dict[str, Any]] = []
    for (target, k), group in sorted(grouped.items()):
        for field in fields:
            output.append({
                "target_scv": target,
                "npu_tiles": k,
                "signal": field,
                "request_count": len(group),
                "nonzero_fraction": float(np.mean([float(row[field]) > 0 for row in group])),
                "spearman_with_external_ttft": spearman(
                    [float(row[field]) for row in group],
                    [float(row["external_ttft_ms"]) for row in group],
                ),
            })
    return output


def plots(trace_rows: list[dict[str, Any]], cv_rows: list[dict[str, Any]], figure_dir: Path) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted({float(row["target_scv"]) for row in trace_rows})
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    bottom = np.zeros(len(targets))
    for k in K_VALUES:
        values = [
            float(np.mean([row[f"best_k{k}_fraction"] for row in trace_rows if float(row["target_scv"]) == target]))
            for target in targets
        ]
        axes[0].bar(targets, values, bottom=bottom, width=0.16, label=f"k={k}")
        bottom += np.asarray(values)
    axes[0].set(xlabel="Target SCV", ylabel="Fraction of requests", title="Hindsight TTFT-best k is unstable")
    axes[0].legend(ncol=2, fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    policies = ("global_scv_lookup", "scv_plus_2s_density")
    colors = ("#0072b2", "#d55e00")
    width = 0.065
    for index, (policy, color) in enumerate(zip(policies, colors)):
        means = [
            float(np.mean([row["regret_mean_ms"] for row in cv_rows if float(row["target_scv"]) == target and row["policy"] == policy]))
            for target in targets
        ]
        offset = (index - 0.5) * width
        axes[1].bar(np.asarray(targets) + offset, means, width=width, color=color, label=policy.replace("_", " "))
    axes[1].set(xlabel="Target SCV", ylabel="Mean TTFT regret vs hindsight oracle (ms)", title="Leave-one-seed-out diagnostic")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"p2_request_predictability.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p2-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    args = parser.parse_args()

    counterfactuals, summary = load_counterfactuals(args.p2_root)
    choices, cv = cross_validated_policies(counterfactuals)
    traces = trace_summaries(counterfactuals, choices)
    queues = queue_correlations(args.p2_root, summary)
    write_rows(args.output_dir / "request_counterfactuals.csv", counterfactuals)
    write_rows(args.output_dir / "policy_choices.csv", choices)
    write_rows(args.output_dir / "policy_loso_summary.csv", cv)
    write_rows(args.output_dir / "trace_predictability.csv", traces)
    write_rows(args.output_dir / "queue_signal_correlations.csv", queues)
    plots(traces, cv, args.figure_dir)
    print(f"wrote {len(counterfactuals)} aligned requests, {len(cv)} CV summaries")


if __name__ == "__main__":
    main()
