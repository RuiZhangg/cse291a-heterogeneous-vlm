import unittest
import json
import tempfile
from pathlib import Path

from phase2.p7_policy import RoutingObservation, choose_routing, config_hash, count_bin, load_policy_config, previous_arrival_count


CONFIG = {
    "arrival_lookup": {
        "0-1|0-8": 4, "0-1|9-12": 4, "0-1|13+": 4,
        "2-3|0-8": 5, "2-3|9-12": 4, "2-3|13+": 4,
        "4+|0-8": 5, "4+|9-12": 5, "4+|13+": 5,
    },
    "gpu_tile_service_s": 0.075,
    "npu_tile_service_s": 0.107,
    "decoder_service_s": 0.410,
    "interference_weight": 1.0,
    "arrival_prior_penalty_s": 0.12,
    "switch_penalty_s": 0.05,
}


class P7PolicyTests(unittest.TestCase):
    def observation(self, **changes):
        values = dict(
            request_id=3, planned_arrival_s=3.0,
            previous_arrivals_s=(0.0, 1.0, 2.0),
            gpu_tiles_outstanding=0, npu_tiles_outstanding=0,
            decoder_requests_outstanding=0, previous_k=4,
        )
        values.update(changes)
        return RoutingObservation(**values)

    def test_counts_use_only_previous_arrivals(self):
        self.assertEqual(previous_arrival_count((0.0, 1.5, 2.0), 2.0, 2.0), 3)
        self.assertEqual(count_bin(4, window_s=2), "4+")
        self.assertEqual(count_bin(13, window_s=10), "13+")

    def test_fixed_and_arrival_modes(self):
        fixed = choose_routing("fixed", CONFIG, self.observation(), fixed_k=2)
        arrival = choose_routing("arrival", CONFIG, self.observation(), fixed_k=2)
        self.assertEqual(fixed.selected_k, 2)
        self.assertEqual(arrival.selected_k, 5)
        self.assertEqual(arrival.previous_arrivals_2s, 2)

    def test_queue_pressure_changes_decision_deterministically(self):
        idle = choose_routing("queue", CONFIG, self.observation(previous_arrivals_s=(0.0,)), fixed_k=4)
        decoder_busy = choose_routing("queue", CONFIG, self.observation(previous_arrivals_s=(0.0,), decoder_requests_outstanding=4), fixed_k=4)
        npu_busy = choose_routing("queue", CONFIG, self.observation(previous_arrivals_s=(0.0,), npu_tiles_outstanding=20), fixed_k=4)
        self.assertEqual(idle.selected_k, 4)
        self.assertGreaterEqual(decoder_busy.selected_k, idle.selected_k)
        self.assertLess(npu_busy.selected_k, idle.selected_k)
        self.assertEqual(decoder_busy.score_signature, choose_routing("queue", CONFIG, self.observation(previous_arrivals_s=(0.0,), decoder_requests_outstanding=4), fixed_k=4).score_signature)

    def test_config_hash_excludes_only_recorded_hash(self):
        complete = {"format_version": "phase2-p7-policy-v1", "actions": [0, 2, 4, 5], **CONFIG}
        complete["policy_config_hash"] = config_hash(complete)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(json.dumps(complete))
            loaded = load_policy_config(path)
            self.assertEqual(loaded["policy_config_hash"], config_hash(loaded))
            complete["switch_penalty_s"] = 99
            path.write_text(json.dumps(complete))
            with self.assertRaisesRegex(ValueError, "hash"):
                load_policy_config(path)


if __name__ == "__main__":
    unittest.main()
