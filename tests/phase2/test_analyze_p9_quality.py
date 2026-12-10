import unittest

from phase2.analyze_p9_quality import normalized_edit_distance, paired_bootstrap_interval
from phase2.analyze_p9_clipscore import summarize


class P9QualityAnalysisTests(unittest.TestCase):
    def test_normalized_edit_distance(self):
        self.assertEqual(normalized_edit_distance("A cat.", "A cat."), 0.0)
        self.assertAlmostEqual(normalized_edit_distance("A cat.", "A dog."), 1 / 3)
        self.assertEqual(normalized_edit_distance("", ""), 0.0)

    def test_bootstrap_is_deterministic_and_contains_constant(self):
        first = paired_bootstrap_interval([0.25] * 20, samples=100)
        second = paired_bootstrap_interval([0.25] * 20, samples=100)
        self.assertEqual(first, second)
        self.assertEqual(first, (0.25, 0.25))

    def test_clipscore_summary_separates_branches_and_groups(self):
        rows = []
        for branch, ids in (("existing", (("people/a", "people"), ("traffic/a", "traffic"))), ("coco", (("1", "coco"), ("2", "coco")))):
            for action in range(6):
                for image_id, group in ids:
                    rows.append({"branch": branch, "image_id": image_id, "group": group, "npu_tiles": action, "CLIPScore": 1.0 + action / 10})
        summary = summarize(rows)
        self.assertEqual(len(summary), 12)
        existing_one = next(row for row in summary if row["branch"] == "existing" and row["npu_tiles"] == 1)
        coco_one = next(row for row in summary if row["branch"] == "coco" and row["npu_tiles"] == 1)
        self.assertAlmostEqual(existing_one["people_mean_delta_vs_k0"], 0.1)
        self.assertEqual(existing_one["paired_delta_ci_low"], "")
        self.assertAlmostEqual(coco_one["paired_delta_ci_low"], 0.1)


if __name__ == "__main__":
    unittest.main()
