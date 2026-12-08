import unittest

from phase2.analyze_p7_stationary import METHODS, aggregate_rows, group_rows


class AnalyzeP7StationaryTests(unittest.TestCase):
    def test_group_rows_requires_complete_blocks(self):
        rows = [{"block": 0, "method": method} for method in METHODS]
        with self.assertRaisesRegex(ValueError, "18 complete"):
            group_rows(rows)

    def test_aggregate_counts_run_level_wins(self):
        rows=[]
        for policy in ("arrival","queue"):
            for metric in ("e2e_ms_p50","e2e_ms_p95","external_ttft_ms_p50","external_ttft_ms_p95"):
                for value in (-10.0,5.0): rows.append({"policy":policy,"metric":metric,"delta_vs_fixed4":value,"pct_vs_fixed4":value,"pct_vs_best_fixed":value+2})
        aggregate=aggregate_rows(rows)
        self.assertEqual(len(aggregate),8)
        self.assertTrue(all(row["wins_vs_fixed4"]==1 for row in aggregate))
        self.assertTrue(all(row["trace_count"]==2 for row in aggregate))


if __name__ == "__main__": unittest.main()
