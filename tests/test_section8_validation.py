"""Tests for Section 8 matched B00/B10/B01/B11 validation protocol."""
from __future__ import annotations

import unittest

from backend.patent_v3.evaluation import ARMS, run_matched_validation


class Section8ValidationTest(unittest.TestCase):
    def test_matched_four_arms_run_without_invariant_violations(self):
        report = run_matched_validation(seed=42, replicates=1, null_world=False)
        self.assertEqual(report["protocol"], "section_8_matched_validation_v1")
        self.assertEqual(set(report["summary"].keys()), set(ARMS))
        for arm, metrics in report["summary"].items():
            self.assertEqual(metrics["invariant_violations"], 0, arm)
            self.assertGreater(metrics["total_provider_calls"], 0, arm)
            self.assertGreater(metrics["total_bytes_transferred"], 0, arm)
            self.assertEqual(metrics["mean_coverage"], 1.0, arm)
        self.assertEqual(set(report["contrasts"].keys()), {"delta_R", "delta_ERP", "delta_dual", "I_dual"})
        # B10 / B11 update relationship history and should improve MAE over fixed B00/B01
        self.assertLessEqual(report["summary"]["B10"]["mean_mae"], report["summary"]["B00"]["mean_mae"])

    def test_null_world_prevents_false_erp_promotions(self):
        report = run_matched_validation(seed=7, replicates=1, null_world=True)
        for arm in ARMS:
            self.assertEqual(report["summary"][arm]["promotions_accepted"], 0, arm)
            self.assertEqual(report["summary"][arm]["invariant_violations"], 0, arm)


if __name__ == "__main__":
    unittest.main()
