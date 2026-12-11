import json
import tempfile
import unittest
from pathlib import Path

from phase2.build_p11_policy import build
from phase2.p7_policy import RoutingObservation, choose_routing, load_policy_config


P7_POLICY = Path(__file__).resolve().parents[2] / "configs/phase2/p7_policy.json"


class P11PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = build(P7_POLICY)

    def observation(self, **changes):
        values = dict(
            request_id=10, planned_arrival_s=20.0,
            previous_arrivals_s=(2.0, 5.0, 10.5, 14.0, 19.0),
            gpu_tiles_outstanding=0, npu_tiles_outstanding=0,
            decoder_requests_outstanding=0, previous_k=4,
        )
        values.update(changes)
        return RoutingObservation(**values)

    def test_rate_lookup_has_only_registered_k2_cell(self):
        self.assertEqual(self.config["rate_lookup"]["0-1|0-8"], 2)
        self.assertEqual(set(self.config["rate_lookup"].values()), {2, 4})
        decision = choose_routing("rate", self.config, self.observation(), fixed_k=4)
        self.assertEqual(decision.selected_k, 2)

    def test_guard_protects_gpu_and_never_selects_zero(self):
        protected = choose_routing("guard", self.config, self.observation(decoder_requests_outstanding=1), fixed_k=4)
        self.assertEqual(protected.selected_k, 4)
        self.assertEqual(protected.guard_reason, "protect-gpu-from-k2")
        for decoder in (0, 1, 4, 20):
            for gpu in (0, 5, 30):
                for npu in (0, 10, 20):
                    decision = choose_routing("guard", self.config, self.observation(
                        decoder_requests_outstanding=decoder, gpu_tiles_outstanding=gpu,
                        npu_tiles_outstanding=npu,
                    ), fixed_k=4)
                    self.assertIn(decision.selected_k, (2, 4, 5))

    def test_guard_k5_requires_joint_pressure_and_npu_headroom(self):
        high = self.observation(
            previous_arrivals_s=tuple(range(8, 20)), gpu_tiles_outstanding=5,
            npu_tiles_outstanding=10, decoder_requests_outstanding=4,
        )
        self.assertEqual(choose_routing("guard", self.config, high, fixed_k=4).selected_k, 5)
        blocked = RoutingObservation(**{**high.__dict__, "npu_tiles_outstanding": 11})
        self.assertEqual(choose_routing("guard", self.config, blocked, fixed_k=4).selected_k, 4)

    def test_guard_hysteresis_and_bounded_stepdown(self):
        held = choose_routing("guard", self.config, self.observation(
            previous_k=5, decoder_requests_outstanding=2, npu_tiles_outstanding=10,
        ), fixed_k=4)
        self.assertEqual(held.selected_k, 5)
        stepped = choose_routing("guard", self.config, self.observation(
            previous_k=5, decoder_requests_outstanding=0, npu_tiles_outstanding=20,
        ), fixed_k=4)
        self.assertEqual(stepped.selected_k, 4)

    def test_p11_config_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(json.dumps(self.config))
            self.assertEqual(load_policy_config(path)["policy_config_hash"], self.config["policy_config_hash"])


if __name__ == "__main__":
    unittest.main()
