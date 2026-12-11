import tempfile
import unittest
from collections import Counter
from pathlib import Path

from phase2.analyze_p2_offload import MECHANISM, PRIMARY
from phase2.analyze_p5_short_output import optima, paired_effects
from phase2.p5_short_output_matrix import (
    COMPLETION_ACTIONS, REDUCED_ACTIONS, TARGET_SCVS, matrix_specs, write_plan,
)
from phase2.p2_offload_matrix import read_plan


class P5ShortOutputTests(unittest.TestCase):
    def test_matrix_is_complete_balanced_and_round_trips(self):
        specs = matrix_specs()
        self.assertEqual(len(specs), 54)
        self.assertEqual(len({spec.config_id for spec in specs}), 54)
        self.assertEqual({spec.target_scv for spec in specs}, set(TARGET_SCVS))
        self.assertEqual({spec.seed for spec in specs}, {101, 202, 303})
        for block in range(9):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.npu_tiles for spec in group}, set(range(6)))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
        for k in range(6):
            counts = Counter(spec.position for spec in specs if spec.npu_tiles == k)
            self.assertEqual(set(counts), set(range(6)))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        with tempfile.TemporaryDirectory() as temporary:
            plan = Path(temporary) / "plan.tsv"
            write_plan(plan, specs)
            self.assertEqual(read_plan(plan), specs)

    def test_reduced_matrix_is_preregistered_fallback(self):
        specs = matrix_specs(actions=REDUCED_ACTIONS)
        self.assertEqual(len(specs), 36)
        for block in range(9):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.npu_tiles for spec in group}, set(REDUCED_ACTIONS))
        for k in REDUCED_ACTIONS:
            counts = Counter(spec.position for spec in specs if spec.npu_tiles == k)
            self.assertEqual(set(counts), set(range(4)))
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_completion_matrix_adds_both_omitted_actions_uniformly(self):
        specs = matrix_specs(actions=COMPLETION_ACTIONS)
        self.assertEqual(len(specs), 18)
        for block in range(9):
            group = [spec for spec in specs if spec.block == block]
            self.assertEqual({spec.npu_tiles for spec in group}, set(COMPLETION_ACTIONS))
            self.assertEqual(len({spec.trace_hash for spec in group}), 1)
        for k in COMPLETION_ACTIONS:
            counts = Counter(spec.position for spec in specs if spec.npu_tiles == k)
            self.assertEqual(set(counts), {0, 1})
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)

    def test_paired_analysis_finds_downward_optimum(self):
        p2 = []
        p5 = []
        for target in TARGET_SCVS:
            for seed in (101, 202, 303):
                for k in range(6):
                    common = {
                        "target_scv": target, "seed": seed, "npu_tiles": k,
                        "realized_scv": target, "trace_hash": f"{target}-{seed}",
                        "config_id": f"{target}-{seed}-{k}", "attempt_path": "unused",
                    }
                    normal = dict(common)
                    short = dict(common)
                    for field in PRIMARY + MECHANISM + ("output_tokens_mean",):
                        normal[field] = float(abs(k - 4) + 10)
                        short[field] = float(abs(k - 2) + 5)
                    p2.append(normal)
                    p5.append(short)
        effects = paired_effects(p5, p2)
        self.assertEqual(len(effects), 54)
        best = optima(p5, p2)
        self.assertEqual(len(best), 9)
        self.assertTrue(all(row["best_k_shift_e2e_ms_p50"] == -2 for row in best))

    def test_paired_analysis_rejects_trace_mismatch(self):
        specs = matrix_specs()
        p5 = []
        p2 = []
        for spec in specs:
            base = {
                "target_scv": spec.target_scv, "seed": spec.seed,
                "npu_tiles": spec.npu_tiles, "trace_hash": spec.trace_hash,
            }
            for field in PRIMARY + MECHANISM + ("output_tokens_mean",):
                base[field] = 1.0
            p5.append(dict(base))
            p2.append(dict(base))
        p2[0]["trace_hash"] = "wrong"
        with self.assertRaisesRegex(ValueError, "trace hash mismatch"):
            paired_effects(p5, p2)


if __name__ == "__main__":
    unittest.main()
