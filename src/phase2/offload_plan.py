"""Balanced tile-level GPU/NPU offload plans and feature reassembly."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


VALID_DEVICES = frozenset(("GPU", "NPU"))


def make_tile_plan(
    *, total_tiles: int, npu_tiles: int, request_id: int
) -> tuple[str, ...]:
    """Return a balanced rotating device assignment in original tile order.

    The NPU receives ``npu_tiles`` consecutive indices on a cyclic tile ring.
    Rotating the start by request ID makes every tile receive exactly
    ``npu_tiles`` NPU assignments over any aligned block of ``total_tiles``
    requests.
    """

    if total_tiles <= 0:
        raise ValueError("total_tiles must be positive")
    if not 0 <= npu_tiles <= total_tiles:
        raise ValueError("npu_tiles must be between zero and total_tiles")
    if request_id < 0:
        raise ValueError("request_id must be nonnegative")

    start = request_id % total_tiles
    npu_indices = {(start + offset) % total_tiles for offset in range(npu_tiles)}
    return tuple(
        "NPU" if tile_index in npu_indices else "GPU"
        for tile_index in range(total_tiles)
    )


def validate_tile_plan(plan: Sequence[str], *, total_tiles: int, npu_tiles: int) -> None:
    if len(plan) != total_tiles:
        raise ValueError(f"expected {total_tiles} assignments, received {len(plan)}")
    invalid = set(plan) - VALID_DEVICES
    if invalid:
        raise ValueError(f"invalid devices in tile plan: {sorted(invalid)}")
    if sum(device == "NPU" for device in plan) != npu_tiles:
        raise ValueError(f"tile plan does not contain exactly {npu_tiles} NPU tiles")


def partition_tile_plan(plan: Sequence[str]) -> dict[str, tuple[int, ...]]:
    invalid = set(plan) - VALID_DEVICES
    if invalid:
        raise ValueError(f"invalid devices in tile plan: {sorted(invalid)}")
    return {
        device: tuple(index for index, assigned in enumerate(plan) if assigned == device)
        for device in ("GPU", "NPU")
    }


def plan_signature(plan: Sequence[str]) -> str:
    invalid = set(plan) - VALID_DEVICES
    if invalid:
        raise ValueError(f"invalid devices in tile plan: {sorted(invalid)}")
    return ",".join(plan)


def reassemble_tile_features(
    records: Iterable[tuple[int, np.ndarray]], *, total_tiles: int
) -> np.ndarray:
    """Validate and concatenate tile features in original tile-index order."""

    if total_tiles <= 0:
        raise ValueError("total_tiles must be positive")
    by_index: dict[int, np.ndarray] = {}
    expected_shape: tuple[int, ...] | None = None
    for tile_index, feature in records:
        if not 0 <= tile_index < total_tiles:
            raise ValueError(f"tile index {tile_index} is out of range")
        if tile_index in by_index:
            raise ValueError(f"duplicate feature for tile {tile_index}")
        array = np.asarray(feature)
        if array.ndim < 1 or array.shape[0] != 1:
            raise ValueError(
                f"tile {tile_index} feature must have leading dimension 1; "
                f"received {array.shape}"
            )
        if expected_shape is None:
            expected_shape = array.shape
        elif array.shape != expected_shape:
            raise ValueError(
                f"tile {tile_index} shape {array.shape} does not match "
                f"expected {expected_shape}"
            )
        by_index[tile_index] = array

    missing = sorted(set(range(total_tiles)) - set(by_index))
    if missing:
        raise ValueError(f"missing features for tiles {missing}")
    return np.concatenate([by_index[index] for index in range(total_tiles)], axis=0)

