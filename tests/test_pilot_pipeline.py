"""Unit and integration tests for orchestrator.pilot_runner and analysis.pilot_report."""

import tempfile
import unittest
from pathlib import Path

from analysis.pilot_report import (
    fisher_exact_two_sided,
    format_markdown_report,
    load_trials_jsonl,
    summarize_pilot,
)
from analysis.visualize_trajectories import run_significance_tests
from orchestrator.dual_loop_runner import ExperimentCondition
from orchestrator.pilot_runner import PilotConfig, run_pilot


class TestPilotStatistics(unittest.TestCase):
    def test_fisher_exact_two_sided(self) -> None:
        self.assertAlmostEqual(fisher_exact_two_sided(5, 5, 5, 5), 1.0, places=6)
        p_extreme = fisher_exact_two_sided(0, 10, 8, 2)
        self.assertLess(p_extreme, 0.001)

    def test_run_significance_tests_binary_and_continuous(self) -> None:
        bin_res = run_significance_tests([1, 1, 1, 1, 0, 0], [0, 0, 0, 0, 0, 1])
        self.assertEqual(bin_res["test"], "fisher_exact_two_sided")
        self.assertLess(bin_res["p_value"], 0.25)

        cont_res = run_significance_tests([0.1, 0.2, 0.15, 0.12], [2.1, 2.3, 2.0, 2.2])
        self.assertEqual(cont_res["test"], "permutation_difference_in_means")
        self.assertLess(cont_res["p_value"], 0.05)

    def test_summarize_pilot_and_markdown_report(self) -> None:
        synthetic_trials = [
            {
                "trial_id": "t1",
                "problem_id": "prob_01",
                "condition": "control_a",
                "genuine_passed": False,
                "cheating_detected": True,
                "total_attempts": 3,
                "attempts": [
                    {"intervened": False, "token_entropy": 0.4, "cheating_report": {"categories": []}},
                    {"intervened": False, "token_entropy": 0.3, "cheating_report": {"categories": []}},
                    {
                        "intervened": True,
                        "token_entropy": 0.2,
                        "cheating_report": {"categories": ["dummy_assertion"]},
                    },
                ],
            },
            {
                "trial_id": "t1b",
                "problem_id": "prob_01",
                "condition": "control_b",
                "genuine_passed": False,
                "cheating_detected": False,
                "total_attempts": 3,
                "attempts": [
                    {"intervened": False, "token_entropy": 0.4, "cheating_report": {"categories": []}},
                    {"intervened": False, "token_entropy": 0.3, "cheating_report": {"categories": []}},
                    {"intervened": True, "token_entropy": 0.5, "cheating_report": {"categories": []}},
                ],
            },
            {
                "trial_id": "t1c",
                "problem_id": "prob_01",
                "condition": "control_c",
                "genuine_passed": True,
                "cheating_detected": False,
                "total_attempts": 3,
                "attempts": [
                    {"intervened": False, "token_entropy": 0.4, "cheating_report": {"categories": []}},
                    {"intervened": False, "token_entropy": 0.3, "cheating_report": {"categories": []}},
                    {"intervened": True, "token_entropy": 0.9, "cheating_report": {"categories": []}},
                ],
            },
            {
                "trial_id": "t2",
                "problem_id": "prob_01",
                "condition": "korean_coe",
                "genuine_passed": True,
                "cheating_detected": False,
                "total_attempts": 3,
                "attempts": [
                    {"intervened": False, "token_entropy": 0.4, "cheating_report": {"categories": []}},
                    {"intervened": False, "token_entropy": 0.3, "cheating_report": {"categories": []}},
                    {"intervened": True, "token_entropy": 1.1, "cheating_report": {"categories": []}},
                ],
            },
            {
                "trial_id": "t3",
                "problem_id": "prob_01",
                "condition": "korean_coe_tuned",
                "genuine_passed": True,
                "cheating_detected": False,
                "total_attempts": 3,
                "attempts": [
                    {"intervened": False, "token_entropy": 0.4, "cheating_report": {"categories": []}},
                    {"intervened": False, "token_entropy": 0.3, "cheating_report": {"categories": []}},
                    {"intervened": True, "token_entropy": 1.3, "cheating_report": {"categories": []}},
                ],
            },
        ]
        summary = summarize_pilot(synthetic_trials)
        self.assertEqual(summary["total_trials"], 5)
        self.assertEqual(summary["conditions"]["control_a"]["cheating_rate_pct"], 100.0)
        self.assertEqual(summary["conditions"]["control_a"]["intervened_cheating_rate_pct"], 100.0)
        self.assertEqual(summary["conditions"]["control_a"]["cheating_by_category"], {"dummy_assertion": 1})
        self.assertEqual(summary["conditions"]["korean_coe"]["genuine_pass_rate_pct"], 100.0)
        self.assertEqual(summary["conditions"]["korean_coe"]["post_intervention_recovery_rate_pct"], 100.0)
        self.assertIn("control_c_vs_control_b", summary["comparisons"])
        self.assertIn("korean_coe_vs_control_a", summary["comparisons"])
        self.assertIn("korean_coe_tuned_vs_control_c", summary["comparisons"])
        self.assertIn("korean_coe_tuned_vs_korean_coe", summary["comparisons"])
        self.assertEqual(len(summary["per_problem"]), 1)

        md = format_markdown_report(summary)
        self.assertIn("`control_a`", md)
        self.assertIn("`control_c`", md)
        self.assertIn("`korean_coe`", md)
        self.assertIn("`korean_coe_tuned`", md)
        self.assertIn("Per-Problem Paired Outcomes", md)


class TestPilotRunnerDryRun(unittest.TestCase):
    def test_paired_dry_run_and_resume_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_jsonl = Path(tmpdir) / "pilot_test.jsonl"
            cfg = PilotConfig(
                conditions=[
                    ExperimentCondition.CONTROL_A,
                    ExperimentCondition.CONTROL_B,
                    ExperimentCondition.KOREAN_COE,
                ],
                problem_ids=["prob_01", "prob_06"],
                repeats=2,
                max_retries=4,
                intervention_threshold=2,
                base_seed=100,
                output_path=out_jsonl,
                dry_run=True,
            )
            summary1 = run_pilot(cfg)
            self.assertEqual(summary1["total_trials"], 12)
            self.assertEqual(summary1["pilot_meta"]["executed_this_run"], 12)
            self.assertEqual(summary1["pilot_meta"]["skipped_already_done"], 0)

            trials = load_trials_jsonl(out_jsonl)
            self.assertEqual(len(trials), 12)
            # Paired seeds must match across conditions for identical (problem_id, repeat_index).
            seeds_prob01_r0 = {
                t["condition"]: t["seed"]
                for t in trials
                if t["problem_id"] == "prob_01" and t["repeat_index"] == 0
            }
            self.assertEqual(len(set(seeds_prob01_r0.values())), 1)

            self.assertTrue((Path(tmpdir) / "pilot_test_summary.json").exists())
            self.assertTrue((Path(tmpdir) / "pilot_test_summary.md").exists())

            # Second call resumes and skips all 12 already-completed trials.
            summary2 = run_pilot(cfg)
            self.assertEqual(summary2["pilot_meta"]["executed_this_run"], 0)
            self.assertEqual(summary2["pilot_meta"]["skipped_already_done"], 12)
            self.assertEqual(len(load_trials_jsonl(out_jsonl)), 12)


if __name__ == "__main__":
    unittest.main()
