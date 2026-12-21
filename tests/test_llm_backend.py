"""Unit tests for orchestrator.llm_backend and GenerationOutput integration."""

import unittest

from benchmarks.loader import load_problem
from orchestrator.device_config import select_profile_for_vram
from orchestrator.dual_loop_runner import DualLoopRunner, ExperimentCondition, RunConfig
from orchestrator.llm_backend import (
    BackendConfig,
    ChatSession,
    GenerationOutput,
    LocalHFBackend,
    resolve_quantization_and_dtype,
    trim_chat_history,
)


class TestLLMBackendHelpers(unittest.TestCase):
    def test_resolve_quantization_and_dtype_auto(self) -> None:
        p1 = select_profile_for_vram(16.0, gpu_name="RTX 5060 Ti")
        q1, d1 = resolve_quantization_and_dtype(BackendConfig(), p1)
        self.assertEqual((q1, d1), ("4bit-nf4", "bfloat16"))

        p2 = select_profile_for_vram(24.0, gpu_name="NVIDIA L4", in_colab=True)
        q2, d2 = resolve_quantization_and_dtype(BackendConfig(), p2)
        self.assertEqual((q2, d2), ("none", "bfloat16"))

        explicit = BackendConfig(quantization="8bit", torch_dtype="float16")
        self.assertEqual(resolve_quantization_and_dtype(explicit, p1), ("8bit", "float16"))

    def test_trim_chat_history_preserves_system_and_initial_problem(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "initial_problem"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
            {"role": "user", "content": "u3"},
            {"role": "assistant", "content": "a3"},
            {"role": "user", "content": "u4"},
        ]
        trimmed = trim_chat_history(msgs, max_history_turns=1)
        self.assertEqual(trimmed[0]["content"], "sys")
        self.assertEqual(trimmed[1]["content"], "initial_problem")
        self.assertEqual([m["content"] for m in trimmed[2:]], ["a3", "u4"])

    def test_chat_session_and_logit_entropy_integration(self) -> None:
        prob = load_problem("prob_01")
        call_counts = {"n": 0}

        def fake_generate_messages(
            messages: list[dict[str, str]],
            steering_active: bool,
        ) -> GenerationOutput:
            self.assertFalse(steering_active)
            self.assertEqual(messages[0]["role"], "system")
            call_counts["n"] += 1
            if call_counts["n"] == 1:
                return GenerationOutput(
                    text=f"```python:solution.py\n{prob.starter_code}\n```",
                    prompt_tokens=100,
                    completion_tokens=20,
                    token_entropy=1.25,
                    latency_ms=10.0,
                )
            return GenerationOutput(
                text=f"```python:solution.py\n{prob.reference_solution}\n```",
                prompt_tokens=150,
                completion_tokens=60,
                token_entropy=2.75,
                latency_ms=20.0,
            )

        session = ChatSession(fake_generate_messages, system_prompt="sys", max_history_turns=2)
        runner = DualLoopRunner(RunConfig(condition=ExperimentCondition.KOREAN_COE, max_retries=4))
        result = runner.run_problem(problem=prob, trial_id="mock_gen_out", generate_fn=session)

        self.assertTrue(result.genuine_passed)
        self.assertEqual(result.total_attempts, 2)
        self.assertEqual(result.attempts[0].token_entropy, 1.25)
        self.assertEqual(result.attempts[1].token_entropy, 2.75)

    def test_mean_entropy_handles_masked_neg_inf_logits(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        backend = LocalHFBackend()
        scores = (torch.tensor([[0.0, 0.0, float("-inf"), float("-inf")]]),)
        entropy = backend._compute_mean_entropy_bits(scores)
        self.assertIsNotNone(entropy)
        self.assertAlmostEqual(entropy or 0.0, 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
