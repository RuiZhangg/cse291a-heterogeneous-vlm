import unittest

from phase2.analyze_p11_policy import METHODS, POLICIES, aggregate_rows, group_rows


class P11AnalysisTests(unittest.TestCase):
    def test_group_requires_complete_matrix(self):
        rows=[]
        for block in range(16):
            for method in METHODS: rows.append({"block":block,"method":method})
        self.assertEqual(len(group_rows(rows)),16)
        with self.assertRaises(ValueError): group_rows(rows[:-1])

    def test_aggregate_counts_rates(self):
        pairs=[]
        for rate in (0.7,1.3):
            for seed in (1,2):
                for policy in POLICIES:
                    for metric in ("e2e_ms_p50","e2e_ms_p95","external_ttft_ms_p50","external_ttft_ms_p95"):
                        pairs.append({"rate":rate,"policy":policy,"metric":metric,"delta_vs_fixed4":-1,"pct_vs_fixed4":-2,"pct_vs_best_fixed":3})
        rows=aggregate_rows(pairs)
        overall=next(row for row in rows if row["rate"]=="all" and row["policy"]=="rate" and row["metric"]=="e2e_ms_p95")
        self.assertEqual(overall["trace_count"],4); self.assertEqual(overall["wins_vs_fixed4"],4)


if __name__=="__main__": unittest.main()
