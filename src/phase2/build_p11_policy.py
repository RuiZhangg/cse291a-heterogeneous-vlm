"""Freeze P11 policies from the registered P7/P10 development decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from phase2.p7_policy import config_hash


RATE_LOOKUP = {
    "0-1|0-8": 2, "0-1|9-12": 4, "0-1|13+": 4,
    "2-3|0-8": 4, "2-3|9-12": 4, "2-3|13+": 4,
    "4+|0-8": 4, "4+|9-12": 4, "4+|13+": 4,
}
GUARD_THRESHOLDS = {
    "decoder_any": 1,
    "gpu_request_tiles": 5,
    "decoder_high": 4,
    "decoder_hold": 2,
    "npu_ceiling_tiles": 10,
}


def build(source: Path) -> dict:
    config = json.loads(source.read_text())
    config.pop("policy_config_hash", None)
    config.update({
        "format_version": "phase2-p11-policy-v1",
        "rate_lookup": RATE_LOOKUP,
        "guard_thresholds": GUARD_THRESHOLDS,
        "p11_development_sources": [
            "P6B/P7 arrival policy",
            "P8 recovery mechanism",
            "P10 rate-generalization response surface",
        ],
        "p11_objective": "tail-safe median improvement with bounded asymmetric backlog guard",
        "notes": "P7 arrival lookup is unchanged; P11 lookup and integer guards were registered before held-out trace generation.",
    })
    config["policy_config_hash"] = config_hash(config)
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--p7-policy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = build(args.p7_policy)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"policy_config_hash": config["policy_config_hash"], "rate_lookup": config["rate_lookup"], "guard_thresholds": config["guard_thresholds"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
