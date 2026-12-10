import unittest

from phase2.analyze_p10_rate import K_VALUES, action_changes, group_rows


class AnalyzeP10RateTests(unittest.TestCase):
    def test_group_rows_requires_complete_blocks(self) -> None:
        rows = [{"block": 0, "npu_tiles": k} for k in K_VALUES]
        with self.assertRaises(ValueError):
            group_rows(rows)

    def test_action_changes_pairs_rates(self) -> None:
        rows = []
        for rate, best in ((0.7, 2), (1.3, 4)):
            rows.append({"level": "two_seed_mean", "rate": rate, "target_scv": 1.0, "rho": 0.2,
                         "seed": "ALL", "metric": "e2e_ms_p50", "best_k": best, "best_value_ms": 1.0})
        # Fill the rest of the registered key space with stable actions.
        for level, seeds in (("two_seed_mean", ("ALL",)), ("single_seed", (101, 202))):
            for target in (1.0, 4.0):
                for rho in (0.2, 0.85):
                    for seed in seeds:
                        for metric in ("e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95"):
                            if level == "two_seed_mean" and target == 1.0 and rho == 0.2 and metric == "e2e_ms_p50": continue
                            for rate in (0.7, 1.3):
                                rows.append({"level": level, "rate": rate, "target_scv": target, "rho": rho,
                                             "seed": seed, "metric": metric, "best_k": 4, "best_value_ms": 1.0})
        changes = action_changes(rows)
        selected = next(row for row in changes if row["level"] == "two_seed_mean" and row["target_scv"] == 1.0 and row["rho"] == 0.2 and row["metric"] == "e2e_ms_p50")
        self.assertEqual(selected["low_best_k"], 2)
        self.assertEqual(selected["high_best_k"], 4)
        self.assertEqual(selected["action_changed"], 1)


if __name__ == "__main__": unittest.main()
