import unittest

from phase2.analyze_p8_recovery import aggregate, groups


class AnalyzeP8RecoveryTests(unittest.TestCase):
    def test_groups_requires_complete_blocks(self):
        rows = [
            {"seed": 1001, "recovery_gap_s": 0.0, "method": method}
            for method in ("fixed-4", "fixed-5", "arrival")
        ]
        with self.assertRaises(ValueError):
            groups(rows)

    def test_aggregate_uses_seed_level_rows(self):
        rows = []
        for method in ("fixed-4", "fixed-5", "arrival"):
            for gap in (0.0, 10.0, 30.0, 60.0):
                for seed, value in ((1001, 1.0), (1102, 2.0), (1203, 3.0)):
                    rows.append(
                        {
                            "seed": seed,
                            "method": method,
                            "recovery_gap_s": gap,
                            "phase3_minus_phase1_e2e_ms_p50": value,
                            "phase3_minus_phase1_e2e_ms_p95": value,
                            "phase3_minus_phase1_external_ttft_ms_p50": value,
                            "phase3_minus_phase1_external_ttft_ms_p95": value,
                            "boundary_gpu_tiles_outstanding": value,
                            "boundary_npu_tiles_outstanding": value,
                            "boundary_decoder_requests_outstanding": value,
                        }
                    )
        result = aggregate(rows)
        selected = [
            row for row in result
            if row["method"] == "fixed-4"
            and row["recovery_gap_s"] == 0.0
            and row["metric"] == "phase3_minus_phase1_e2e_ms_p50"
        ]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["seed_count"], 3)
        self.assertEqual(selected[0]["mean"], 2.0)


if __name__ == "__main__":
    unittest.main()
