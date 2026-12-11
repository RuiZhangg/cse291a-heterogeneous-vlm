"""Causal, deterministic P7 arrival-only and queue-aware routing policies."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


ACTIONS = (0, 2, 4, 5)
POLICY_NAMES = ("fixed", "arrival", "queue", "rate", "guard")


@dataclass(frozen=True)
class RoutingObservation:
    request_id: int
    planned_arrival_s: float
    previous_arrivals_s: tuple[float, ...]
    gpu_tiles_outstanding: int
    npu_tiles_outstanding: int
    decoder_requests_outstanding: int
    previous_k: int


@dataclass(frozen=True)
class RoutingDecision:
    selected_k: int
    previous_arrivals_2s: int
    previous_arrivals_10s: int
    arrival_bin_2s: str
    arrival_bin_10s: str
    arrival_lookup_k: int
    candidate_scores_s: tuple[tuple[int, float], ...]
    guard_reason: str = ""

    @property
    def score_signature(self) -> str:
        return ";".join(f"{k}:{score:.9f}" for k, score in self.candidate_scores_s)


def config_hash(config: Mapping[str, Any]) -> str:
    canonical = dict(config)
    canonical.pop("policy_config_hash", None)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def load_policy_config(path: str | Path) -> dict[str, Any]:
    config = json.loads(Path(path).read_text())
    version = config.get("format_version")
    if version not in ("phase2-p7-policy-v1", "phase2-p11-policy-v1"):
        raise ValueError("unsupported policy config format")
    if tuple(config.get("actions", ())) != ACTIONS:
        raise ValueError(f"policy actions must be {ACTIONS}")
    required = (
        "arrival_lookup", "gpu_tile_service_s", "npu_tile_service_s",
        "decoder_service_s", "interference_weight", "arrival_prior_penalty_s",
        "switch_penalty_s",
    )
    missing = [key for key in required if key not in config]
    if version == "phase2-p11-policy-v1":
        missing.extend(key for key in ("rate_lookup", "guard_thresholds") if key not in config)
    if missing:
        raise ValueError(f"policy config missing {missing}")
    recorded_hash = config.get("policy_config_hash")
    if recorded_hash and recorded_hash != config_hash(config):
        raise ValueError("P7 policy config hash does not match its contents")
    return config


def previous_arrival_count(previous: Sequence[float], now: float, window_s: float) -> int:
    if window_s <= 0:
        raise ValueError("window must be positive")
    return sum(0 <= now - value <= window_s for value in previous)


def count_bin(count: int, *, window_s: int) -> str:
    if count < 0:
        raise ValueError("arrival count cannot be negative")
    if window_s == 2:
        return "0-1" if count <= 1 else ("2-3" if count <= 3 else "4+")
    if window_s == 10:
        return "0-8" if count <= 8 else ("9-12" if count <= 12 else "13+")
    raise ValueError(f"unsupported window {window_s}")


def arrival_lookup(config: Mapping[str, Any], count_2s: int, count_10s: int) -> tuple[int, str, str]:
    bin_2s = count_bin(count_2s, window_s=2)
    bin_10s = count_bin(count_10s, window_s=10)
    key = f"{bin_2s}|{bin_10s}"
    try:
        selected = int(config["arrival_lookup"][key])
    except KeyError as error:
        raise ValueError(f"arrival lookup missing cell {key}") from error
    if selected not in ACTIONS:
        raise ValueError(f"arrival lookup selected invalid k={selected}")
    return selected, bin_2s, bin_10s


def rate_lookup(config: Mapping[str, Any], count_2s: int, count_10s: int) -> tuple[int, str, str]:
    bin_2s = count_bin(count_2s, window_s=2)
    bin_10s = count_bin(count_10s, window_s=10)
    key = f"{bin_2s}|{bin_10s}"
    try:
        selected = int(config["rate_lookup"][key])
    except KeyError as error:
        raise ValueError(f"rate lookup missing cell {key}") from error
    if selected not in (2, 4, 5):
        raise ValueError(f"rate lookup selected invalid k={selected}")
    return selected, bin_2s, bin_10s


def guarded_action(config: Mapping[str, Any], observation: RoutingObservation, base_k: int) -> tuple[int, str]:
    thresholds = config["guard_thresholds"]
    decoder_any = int(thresholds["decoder_any"])
    gpu_request_tiles = int(thresholds["gpu_request_tiles"])
    decoder_high = int(thresholds["decoder_high"])
    decoder_hold = int(thresholds["decoder_hold"])
    npu_ceiling = int(thresholds["npu_ceiling_tiles"])
    if observation.previous_k == 5 and (
        observation.decoder_requests_outstanding >= decoder_hold
        and observation.npu_tiles_outstanding <= npu_ceiling
    ):
        return 5, "hold-k5-hysteresis"
    if base_k == 2 and (
        observation.decoder_requests_outstanding >= decoder_any
        or observation.gpu_tiles_outstanding >= gpu_request_tiles
    ):
        return 4, "protect-gpu-from-k2"
    if base_k == 4 and (
        observation.decoder_requests_outstanding >= decoder_high
        and observation.gpu_tiles_outstanding >= gpu_request_tiles
        and observation.npu_tiles_outstanding <= npu_ceiling
    ):
        return 5, "high-decoder-gpu-pressure"
    if observation.previous_k == 5 and base_k == 2:
        return 4, "bounded-k5-stepdown"
    return base_k, "rate-base"


def queue_scores(config: Mapping[str, Any], observation: RoutingObservation, arrival_k: int) -> tuple[tuple[int, float], ...]:
    gpu_service = float(config["gpu_tile_service_s"])
    npu_service = float(config["npu_tile_service_s"])
    interference_weight = float(config["interference_weight"])
    arrival_penalty = float(config["arrival_prior_penalty_s"])
    switch_penalty = float(config["switch_penalty_s"])
    scores: list[tuple[int, float]] = []
    for k in ACTIONS:
        gpu_tiles = 5 - k
        gpu_finish = (
            (observation.gpu_tiles_outstanding + gpu_tiles) * gpu_service
            if gpu_tiles else 0.0
        )
        npu_finish = (
            (observation.npu_tiles_outstanding + k) * npu_service
            if k else 0.0
        )
        vision_finish = max(gpu_finish, npu_finish)
        gpu_language_pressure = (
            gpu_tiles * gpu_service
            * (1 + observation.decoder_requests_outstanding)
            * interference_weight
        )
        prior_cost = abs(k - arrival_k) * arrival_penalty
        switching_cost = abs(k - observation.previous_k) * switch_penalty
        scores.append((k, vision_finish + gpu_language_pressure + prior_cost + switching_cost))
    return tuple(scores)


def choose_routing(policy: str, config: Mapping[str, Any], observation: RoutingObservation, *, fixed_k: int) -> RoutingDecision:
    if policy not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy}")
    if fixed_k not in ACTIONS:
        raise ValueError(f"fixed k must be one of {ACTIONS}")
    count_2s = previous_arrival_count(observation.previous_arrivals_s, observation.planned_arrival_s, 2.0)
    count_10s = previous_arrival_count(observation.previous_arrivals_s, observation.planned_arrival_s, 10.0)
    lookup_k, bin_2s, bin_10s = arrival_lookup(config, count_2s, count_10s)
    guard_reason = ""
    if policy == "fixed":
        selected = fixed_k
        scores: tuple[tuple[int, float], ...] = ()
    elif policy == "arrival":
        selected = lookup_k
        scores = ()
    elif policy == "queue":
        scores = queue_scores(config, observation, lookup_k)
        selected = min(scores, key=lambda item: (item[1], ACTIONS.index(item[0])))[0]
    else:
        lookup_k, bin_2s, bin_10s = rate_lookup(config, count_2s, count_10s)
        scores = ()
        if policy == "rate":
            selected = lookup_k
        else:
            selected, guard_reason = guarded_action(config, observation, lookup_k)
    return RoutingDecision(
        selected_k=selected,
        previous_arrivals_2s=count_2s,
        previous_arrivals_10s=count_10s,
        arrival_bin_2s=bin_2s,
        arrival_bin_10s=bin_10s,
        arrival_lookup_k=lookup_k,
        candidate_scores_s=scores,
        guard_reason=guard_reason,
    )
