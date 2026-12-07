import unittest

from phase2.analyze_p6b_m2 import summary_text


class AnalyzeP6BM2Tests(unittest.TestCase):
    def test_summary_text_counts_action_changes(self) -> None:
        pair = {
            "delta_e2e_ms_p50": 1.0, "relative_e2e_ms_p50": 0.1,
            "idc10_direction_concordant_e2e_ms_p50": 1,
            "delta_e2e_ms_p95": -1.0, "relative_e2e_ms_p95": -0.2,
            "idc10_direction_concordant_e2e_ms_p95": 0,
            "delta_external_ttft_ms_p50": 1.0, "relative_external_ttft_ms_p50": 0.1,
            "idc10_direction_concordant_external_ttft_ms_p50": 1,
            "delta_external_ttft_ms_p95": -1.0, "relative_external_ttft_ms_p95": -0.2,
            "idc10_direction_concordant_external_ttft_ms_p95": 0,
        }
        changes = [{"metric": metric, "action_changed": int(metric.endswith("p95"))} for metric in (
            "e2e_ms_p50", "e2e_ms_p95", "external_ttft_ms_p50", "external_ttft_ms_p95",
        )]
        text = summary_text([pair], changes)
        self.assertIn("e2e_ms_p50: IDC10 direction concordant 1/1", text)
        self.assertIn("e2e_ms_p95: IDC10 direction concordant 0/1", text)
        self.assertIn("best action changed 1/12", text)


if __name__ == "__main__":
    unittest.main()
