import unittest

from phase2.analyze_p11_secondary import direct_aggregate


class P11SecondaryAnalysisTests(unittest.TestCase):
    def test_direct_aggregate(self):
        rows=[]
        for rate in (.7,1.3):
            for block in range(2):
                for metric in ("e2e_ms_p50","e2e_ms_p95","external_ttft_ms_p50","external_ttft_ms_p95"):
                    rows.append({"first":"guard","second":"rate","rate":rate,"metric":metric,"pct_first_vs_second":-1.0})
        output=direct_aggregate(rows)
        row=next(item for item in output if item["first"]=="guard" and item["second"]=="rate" and item["rate"]=="all" and item["metric"]=="e2e_ms_p95")
        self.assertEqual(row["trace_count"],4); self.assertEqual(row["wins"],4); self.assertEqual(row["pct_median"],-1.0)


if __name__=="__main__": unittest.main()
