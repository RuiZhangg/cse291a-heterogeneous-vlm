import unittest

from phase2.analyze_p5_complete_surface import ACTIONS, PRIMARY, TARGETS, latency_summary


class P5CompleteSurfaceAnalysisTests(unittest.TestCase):
    def test_summary_covers_every_action_and_computes_regret(self):
        rows = []
        for target in TARGETS:
            for seed in (101, 202, 303):
                for action in ACTIONS:
                    row = {"target_scv": target, "seed": seed, "npu_tiles": action}
                    for metric in PRIMARY:
                        row[metric] = 100 + action * 10
                    row.update({
                        "decoder_wait_ms_p50": action,
                        "decoder_wait_ms_p95": action * 2,
                        "vision_total_ms_p50": 50 + action,
                        "vision_total_ms_p95": 60 + action,
                    })
                    rows.append(row)
        summary = latency_summary(rows)
        self.assertEqual(len(summary), 18)
        action_two = next(row for row in summary if row["target_scv"] == 1.0 and row["npu_tiles"] == 2)
        self.assertEqual(action_two["e2e_ms_p50_mean"], 120)
        self.assertEqual(action_two["e2e_ms_p50_regret_pct_mean"], 20)


if __name__ == "__main__":
    unittest.main()
