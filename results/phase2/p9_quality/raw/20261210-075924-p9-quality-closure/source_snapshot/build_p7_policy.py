"""Freeze the P7 policy configuration using only completed P6B-M1 logs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from phase2.p7_policy import ACTIONS, count_bin, config_hash


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def build_config(root: Path) -> dict[str, Any]:
    summary = read_rows(root / "summary.csv")
    index = {
        (float(row["target_scv"]), int(row["seed"]), row["pattern"], int(row["npu_tiles"])): row
        for row in summary
    }
    trace_keys = sorted({key[:3] for key in index})
    if len(trace_keys) != 24:
        raise ValueError(f"expected 24 M1 traces, found {len(trace_keys)}")
    cell_costs: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    gpu_services: list[float] = []
    npu_services: list[float] = []
    decoder_services: list[float] = []
    for trace_key in trace_keys:
        by_k: dict[int, list[dict[str, str]]] = {}
        for k in ACTIONS:
            row = index[trace_key + (k,)]
            attempt = root / row["attempt_path"]
            by_k[k] = read_rows(attempt / "results.csv")
            for tile in read_rows(attempt / "tiles.csv"):
                destination = gpu_services if tile["actual_device"] == "GPU" else npu_services
                destination.append(float(tile["service_ms"]) / 1000)
            decoder_services.extend(
                float(request["complete_s"]) - float(request["decode_start_s"])
                for request in by_k[k]
            )
        arrivals = [float(row["planned_arrival_s"]) for row in by_k[0]]
        for k in ACTIONS[1:]:
            if [row["frame_id"] for row in by_k[k]] != [row["frame_id"] for row in by_k[0]]:
                raise ValueError(f"frame mismatch for {trace_key}, k={k}")
            if [float(row["planned_arrival_s"]) for row in by_k[k]] != arrivals:
                raise ValueError(f"arrival mismatch for {trace_key}, k={k}")
        for request_index, now in enumerate(arrivals):
            previous = arrivals[:request_index]
            count_2s = sum(0 <= now - value <= 2 for value in previous)
            count_10s = sum(0 <= now - value <= 10 for value in previous)
            cell = f"{count_bin(count_2s, window_s=2)}|{count_bin(count_10s, window_s=10)}"
            for k in ACTIONS:
                cell_costs[cell][k].append(float(by_k[k][request_index]["external_ttft_ms"]))
    lookup: dict[str, int] = {}
    audit: dict[str, Any] = {}
    for cell, by_k in sorted(cell_costs.items()):
        p95 = {k: percentile(values, 95) for k, values in by_k.items()}
        lookup[cell] = min(ACTIONS, key=lambda k: (p95[k], ACTIONS.index(k)))
        audit[cell] = {
            "request_observations": len(next(iter(by_k.values()))),
            "external_ttft_p95_ms_by_k": {str(k): p95[k] for k in ACTIONS},
            "selected_k": lookup[cell],
        }
    config: dict[str, Any] = {
        "format_version": "phase2-p7-policy-v1",
        "actions": list(ACTIONS),
        "development_source": str(root),
        "development_execution_commit": "697eda7495db82d96627ee91bb2c437856464557",
        "development_trace_count": len(trace_keys),
        "lookup_objective": "pooled development external_ttft_ms p95 within causal arrival-count bins",
        "arrival_windows_s": [2, 10],
        "arrival_bins_2s": ["0-1", "2-3", "4+"],
        "arrival_bins_10s": ["0-8", "9-12", "13+"],
        "arrival_lookup": lookup,
        "arrival_lookup_audit": audit,
        "gpu_tile_service_s": float(np.median(gpu_services)),
        "npu_tile_service_s": float(np.median(npu_services)),
        "decoder_service_s": float(np.median(decoder_services)),
        "interference_weight": 1.0,
        "arrival_prior_penalty_s": 0.12,
        "switch_penalty_s": 0.05,
        "tie_break_order": list(ACTIONS),
        "notes": "Queue score is mechanistic and frozen without P7 evaluation data.",
    }
    config["policy_config_hash"] = config_hash(config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m1-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = build_config(args.m1_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"policy_config_hash": config["policy_config_hash"], "arrival_lookup": config["arrival_lookup"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
