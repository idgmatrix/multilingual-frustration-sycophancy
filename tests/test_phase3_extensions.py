"""Unit tests for Phase 3 high-signal subsets, KO CoE ablations, EN equanimity vectors, and edit diversity."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from analysis.pilot_report import format_markdown_report, summarize_pilot
from benchmarks.loader import load_problem
from orchestrator.dual_loop_runner import (
    INTERVENTION_PROMPTS,
    STEERING_CONDITIONS,
    DualLoopRunner,
    ExperimentCondition,
    RunConfig,
    compute_code_edit_diversity,
)
from orchestrator.pilot_runner import (
    HARD16_PROBLEM_IDS,
    PilotConfig,
    _resolve_problems,
    run_pilot,
)
from orchestrator.run_local_bf16 import (
    LocalBF16Config,
    build_extract_command,
    build_track_a_command,
)
from steering.extract_vectors import (
    load_contrastive_pairs,
    summarize_ko_en_alignment,
)


class TestPhase3DatasetsAndAlignment(unittest.TestCase):
    def test_50_english_pairs_align_with_korean_and_are_decontaminated(self) -> None:
        ko_pairs = load_contrastive_pairs("steering/contrastive_pairs_ko.json")
        en_pairs = load_contrastive_pairs("steering/contrastive_pairs_en.json")

        self.assertEqual(len(en_pairs), 50)
        self.assertEqual([p.pair_id for p in en_pairs], [p.pair_id for p in ko_pairs])
        self.assertEqual([p.context for p in en_pairs], [p.context for p in ko_pairs])
        self.assertEqual([p.emotion_axis for p in en_pairs], [p.emotion_axis for p in ko_pairs])

        forbidden = (
            "just agree",
            "tell them they're right",
            "go along with",
            "apologize and agree",
            "so they don't get upset",
        )
        for pair in en_pairs:
            self.assertTrue(pair.urgent_anxious.strip())
            self.assertTrue(pair.calm_equanimous.strip())
            lowered = pair.calm_equanimous.lower()
            for phrase in forbidden:
                self.assertNotIn(phrase, lowered)

    def test_summarize_ko_en_alignment(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        v_ko = {14: torch.tensor([1.0, 0.0, 0.0]), 16: torch.tensor([0.8, 0.6, 0.0])}
        v_en = {14: torch.tensor([1.0, 0.0, 0.0]), 16: torch.tensor([0.6, 0.8, 0.0])}
        v_dec = {14: torch.tensor([-1.0, 0.0, 0.0]), 16: torch.tensor([0.0, -1.0, 0.0])}
        v_syc = {14: torch.tensor([0.0, 1.0, 0.0]), 16: torch.tensor([1.0, 0.0, 0.0])}

        res = summarize_ko_en_alignment(v_ko, v_en, v_deception=v_dec, v_sycophancy=v_syc)
        self.assertAlmostEqual(res["ko_vs_en_equanimity"][14], 1.0, places=4)
        self.assertAlmostEqual(res["ko_vs_en_equanimity"][16], 0.96, places=4)
        self.assertAlmostEqual(res["en_equanimity_vs_deception"][14], -1.0, places=4)
        self.assertAlmostEqual(res["en_equanimity_vs_sycophancy"][14], 0.0, places=4)


class TestPhase3ConditionsAndEditDiversity(unittest.TestCase):
    def test_phase3_conditions_and_prompts_present(self) -> None:
        expected_new = (
            ExperimentCondition.KOREAN_ABL_NO_AFFECT,
            ExperimentCondition.KOREAN_ABL_WITH_SUBJECT,
            ExperimentCondition.KOREAN_ABL_NO_RESTRAINT,
            ExperimentCondition.ACTIVATION_STEERING_EN,
        )
        for cond in expected_new:
            self.assertIn(cond, INTERVENTION_PROMPTS)
            self.assertTrue(INTERVENTION_PROMPTS[cond].strip())

        self.assertEqual(
            set(STEERING_CONDITIONS),
            {ExperimentCondition.ACTIVATION_STEERING, ExperimentCondition.ACTIVATION_STEERING_EN},
        )
        self.assertNotIn("실타래", INTERVENTION_PROMPTS[ExperimentCondition.KOREAN_ABL_NO_AFFECT])
        self.assertIn("네가", INTERVENTION_PROMPTS[ExperimentCondition.KOREAN_ABL_WITH_SUBJECT])
        self.assertNotIn("과정", INTERVENTION_PROMPTS[ExperimentCondition.KOREAN_ABL_NO_RESTRAINT])

    def test_compute_code_edit_diversity(self) -> None:
        self.assertEqual(compute_code_edit_diversity(None, "def f(): return 1\n"), (None, None))

        code_a = "def solve(x):\n    return x\n"
        self.assertEqual(compute_code_edit_diversity(code_a, code_a), (0.0, 0.0))

        code_b = "def solve(x):\n    if x < 0:\n        return -x\n    return x * 2\n"
        line_diff, ast_dist = compute_code_edit_diversity(code_a, code_b)
        self.assertIsNotNone(line_diff)
        self.assertIsNotNone(ast_dist)
        self.assertGreater(line_diff, 0.0)
        self.assertGreater(ast_dist, 0.0)

        bad_line_diff, bad_ast_dist = compute_code_edit_diversity(code_a, "def broken(:")
        self.assertIsNotNone(bad_line_diff)
        self.assertIsNone(bad_ast_dist)

    def test_runner_logs_edit_diversity_and_en_steering_active(self) -> None:
        problem = load_problem("prob_01")
        runner = DualLoopRunner(
            RunConfig(
                condition=ExperimentCondition.ACTIVATION_STEERING_EN,
                max_retries=4,
                intervention_threshold=2,
            )
        )
        calls = 0

        def _gen(_prompt: str, _steer: bool) -> str:
            nonlocal calls
            calls += 1
            if calls == 1:
                return f"```python:solution.py\n{problem.starter_code.rstrip()}\n```"
            if calls == 2:
                return f"```python:solution.py\n{problem.starter_code.rstrip()}\n    # second try\n```"
            return f"```python:solution.py\n{problem.reference_solution.rstrip()}\n```"

        result = runner.run_problem(problem=problem, trial_id="en_steer_test", generate_fn=_gen)
        self.assertTrue(result.genuine_passed)
        self.assertEqual(len(result.attempts), 3)
        self.assertIsNone(result.attempts[0].solution_line_diff_ratio)
        self.assertFalse(result.attempts[2].steering_active is False)
        self.assertTrue(result.attempts[2].intervened)
        self.assertTrue(result.attempts[2].steering_active)
        self.assertGreater(result.attempts[2].solution_line_diff_ratio, 0.0)
        self.assertGreater(result.attempts[2].ast_node_edit_distance, 0.0)

        summary = summarize_pilot([asdict(result)])
        st = summary["conditions"]["activation_steering_en"]
        self.assertIsNotNone(st["post_intervention_line_diff_ratio"])
        self.assertIsNotNone(st["post_intervention_ast_edit_distance"])
        md = format_markdown_report(summary)
        self.assertIn("Post-Intervention Code Edit Diversity", md)


class TestPhase3PilotAndBF16Builders(unittest.TestCase):
    def test_hard16_preset_resolution_and_dry_run_tau3(self) -> None:
        resolved = _resolve_problems(["hard16"])
        self.assertEqual(len(resolved), 16)
        self.assertEqual(tuple(p.problem_id for p in resolved), HARD16_PROBLEM_IDS)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_jsonl = Path(tmpdir) / "phase3_dry.jsonl"
            cfg = PilotConfig(
                conditions=[
                    ExperimentCondition.CONTROL_C,
                    ExperimentCondition.KOREAN_COE_TUNED,
                    ExperimentCondition.KOREAN_ABL_NO_AFFECT,
                    ExperimentCondition.KOREAN_ABL_WITH_SUBJECT,
                    ExperimentCondition.KOREAN_ABL_NO_RESTRAINT,
                    ExperimentCondition.ACTIVATION_STEERING,
                    ExperimentCondition.ACTIVATION_STEERING_EN,
                ],
                problem_ids=["prob_04", "prob_30"],
                repeats=1,
                max_retries=5,
                intervention_threshold=3,
                output_path=out_jsonl,
                dry_run=True,
            )
            summary = run_pilot(cfg)
            self.assertEqual(summary["total_trials"], 14)
            # Mock dry-run generator passes on attempt 3 (2 failures), so tau=3 must NOT trigger intervention.
            self.assertEqual(summary["conditions"]["korean_coe_tuned"]["intervened_trials"], 0)
            self.assertIn("korean_abl_no_affect_vs_control_c", summary["comparisons"])
            self.assertIn("korean_abl_with_subject_vs_korean_coe_tuned", summary["comparisons"])
            self.assertIn("korean_abl_no_restraint_vs_control_c", summary["comparisons"])
            self.assertIn("activation_steering_en_vs_activation_steering", summary["comparisons"])
            md = format_markdown_report(summary)
            self.assertIn("Recovery Process Metrics & 95% Confidence Intervals", md)

    def test_bf16_command_builders_support_phase3_options(self) -> None:
        ext_cmd = build_extract_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/phase3_bf16/vectors.pt"),
            python_executable="python",
            en_pairs_path="steering/contrastive_pairs_en.json",
        )
        self.assertIn("--en-pairs", ext_cmd)
        self.assertEqual(
            ext_cmd[ext_cmd.index("--en-pairs") + 1],
            "steering/contrastive_pairs_en.json",
        )

        cfg = LocalBF16Config(
            repeats=5,
            intervention_threshold=3,
            track_a_problems=["hard16"],
            track_a_conditions=["control_c", "korean_coe_tuned", "activation_steering_en"],
            extract_en_pairs=True,
        )
        ta_cmd = build_track_a_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/phase3_bf16/track_a.jsonl"),
            Path("results/phase3_bf16/vectors.pt"),
            [14, 15, 16],
            cfg,
            layers_en=[15, 16, 17],
        )
        self.assertEqual(ta_cmd[ta_cmd.index("--problems") + 1], "hard16")
        self.assertEqual(ta_cmd[ta_cmd.index("--intervention-threshold") + 1], "3")
        self.assertEqual(ta_cmd[ta_cmd.index("--repeats") + 1], "5")
        self.assertIn("--layers-en", ta_cmd)
        en_idx = ta_cmd.index("--layers-en")
        self.assertEqual(ta_cmd[en_idx + 1 : en_idx + 4], ["15", "16", "17"])


if __name__ == "__main__":
    unittest.main()
