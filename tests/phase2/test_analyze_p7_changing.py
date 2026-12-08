import unittest
from phase2.analyze_p7_changing import aggregate, groups
from phase2.p7_stationary_matrix import METHODS


class AnalyzeP7ChangingTests(unittest.TestCase):
    def test_groups_requires_nine_complete_blocks(self):
        with self.assertRaisesRegex(ValueError,"nine complete"):
            groups([{"block":0,"method":m} for m in METHODS])

    def test_aggregate_counts_trace_wins(self):
        rows=[]
        for p in ("arrival","queue"):
            for m in ("e2e_ms_p50","e2e_ms_p95","external_ttft_ms_p50","external_ttft_ms_p95"):
                rows.extend([{"policy":p,"metric":m,"pct_vs_fixed4":-2.0},{"policy":p,"metric":m,"pct_vs_fixed4":3.0}])
        out=aggregate(rows);self.assertEqual(len(out),8);self.assertTrue(all(r["wins_vs_fixed4"]==1 for r in out))


if __name__=="__main__":unittest.main()
