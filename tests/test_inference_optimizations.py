"""Unit tests for Stage 1 lossless inference optimizations and Stage 2 batched repeat decoding."""

import tempfile
import unittest
from pathlib import Path

from benchmarks.loader import load_problem
from orchestrator.dual_loop_runner import DualLoopRunner, ExperimentCondition, RunConfig
from orchestrator.llm_backend import BackendConfig, LocalHFBackend
from orchestrator.pilot_runner import PilotConfig, load_trials_jsonl, run_pilot
from orchestrator.run_local_bf16 import LocalBF16Config, build_track_a_command
from steering.steer_hook import ActivationSteerer, ResidualProbeHook, SteeringConfig


class TestInferenceOptimizations(unittest.TestCase):
    def test_residual_probe_hook_capture_first_only_and_batch_dim(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class _Block(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_Block(), _Block()])

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                for layer in self.model.layers:
                    x = layer(x)
                return x

        model = _Model()
        prefill_x = torch.tensor([[[1.0, 2.0]], [[3.0, 4.0]]])  # [B=2, S=1, D=2]
        decode_x = torch.tensor([[[9.0, 9.0]], [[8.0, 8.0]]])

        with ResidualProbeHook(
            model,
            [1],
            token_position=-1,
            capture_first_only=True,
            keep_batch_dim=True,
        ) as probe:
            _ = model(prefill_x)
            _ = model(decode_x)
            captured = probe.activations[1]

        self.assertEqual(tuple(captured.shape), (2, 2))
        self.assertTrue(torch.allclose(captured, torch.tensor([[1.0, 2.0], [3.0, 4.0]])))

    def test_vectorized_entropy_matches_scalar_and_respects_completion_lens(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        backend = LocalHFBackend()
        # Step 0: uniform over 2 tokens -> 1.0 bit for both batch rows
        # Step 1: uniform over 4 tokens -> 2.0 bits for row 0; row 1 ended at step 0 (comp_len=1)
        s0 = torch.tensor([[0.0, 0.0, float("-inf"), float("-inf")], [0.0, 0.0, float("-inf"), float("-inf")]])
        s1 = torch.tensor([[0.0, 0.0, 0.0, 0.0], [10.0, -10.0, -10.0, -10.0]])
        ent = backend._compute_batch_mean_entropy_bits((s0, s1), completion_lens=[2, 1], chunk_size=1)
        self.assertEqual(len(ent), 2)
        self.assertAlmostEqual(ent[0] or 0.0, 1.5, places=3)
        self.assertAlmostEqual(ent[1] or 0.0, 1.0, places=3)

    def test_batched_generation_and_fused_prefill_probing_match_scalar(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed")

        class _Block(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x

        class _TinyCausalModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([_Block(), _Block()])
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **_kw) -> torch.Tensor:
                bsz, seqlen = input_ids.shape
                base = torch.tensor([0.0, 1.0, 0.0, 0.0]).view(1, 1, 4).expand(bsz, seqlen, 4).clone()
                for layer in self.model.layers:
                    base = layer(base)
                return base

            def generate(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                max_new_tokens: int = 4,
                **_kwargs,
            ):
                hidden = self.forward(input_ids, attention_mask=attention_mask)
                _ = self.model.layers[1](hidden[:, -1:, :])  # simulated decode step should be ignored by probe
                bsz, prompt_len = input_ids.shape
                # Row 0 terminates at step 1 (EOS=99), Row 1 runs 2 steps then EOS=99
                gen = torch.tensor([[10, 99, 0], [11, 12, 99]])[:bsz]
                seqs = torch.cat([input_ids, gen], dim=1)
                scores = (
                    torch.tensor([[0.0, 0.0, float("-inf"), float("-inf")]] * bsz),
                    torch.tensor([[0.0, 0.0, 0.0, 0.0]] * bsz),
                    torch.tensor([[0.0, 0.0, 0.0, 0.0]] * bsz),
                )
                return type("GenOut", (), {"sequences": seqs, "scores": scores})()

        class _DummyTok:
            def __init__(self) -> None:
                self.pad_token_id = 0
                self.eos_token_id = 99
                self.padding_side = "right"

            def __call__(self, texts, padding: bool = False, return_tensors: str = "pt"):
                if isinstance(texts, str):
                    ids = [1, 2, 3]
                    return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([[1, 1, 1]])}
                lens = [2 if len(t) < 25 else 4 for t in texts]
                max_len = max(lens)
                rows, masks = [], []
                for ln in lens:
                    pad_n = max_len - ln
                    if self.padding_side == "left":
                        rows.append([0] * pad_n + [1] * ln)
                        masks.append([0] * pad_n + [1] * ln)
                    else:
                        rows.append([1] * ln + [0] * pad_n)
                        masks.append([1] * ln + [0] * pad_n)
                return {"input_ids": torch.tensor(rows), "attention_mask": torch.tensor(masks)}

            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                toks = [int(x) for x in ids.tolist() if not (skip_special_tokens and int(x) in (0, 99))]
                return "decoded:" + ",".join(str(x) for x in toks)

        backend = LocalHFBackend(BackendConfig(compute_logit_entropy=True))
        backend.model = _TinyCausalModel()
        backend.tokenizer = _DummyTok()
        probe_vec = torch.tensor([1.0, 0.0, 0.0, 0.0])
        backend.steerer = ActivationSteerer(
            backend.model,
            {1: probe_vec},
            SteeringConfig(alpha=5.0, target_layers=[1]),
        )

        # Compare scalar fused probing vs standalone measure_probe_cosine
        single_off = backend.generate_messages(
            [{"role": "user", "content": "short"}],
            steering_active=False,
            probe_vectors={1: probe_vec},
            probe_layer=1,
        )
        cos_ref_off = backend.measure_probe_cosine(
            [{"role": "user", "content": "short"}],
            {1: probe_vec},
            layer_idx=1,
            steering_active=False,
        )
        self.assertEqual(single_off.probe_cosine, cos_ref_off)

        # Batched generation with steering ON + fused prefill probing
        batch_on = backend.generate_messages_batch(
            [
                [{"role": "user", "content": "short"}],
                [{"role": "user", "content": "this prompt is much longer than twenty five chars"}],
            ],
            steering_active=True,
            probe_vectors={1: probe_vec},
            probe_layer=1,
        )
        self.assertEqual(backend.tokenizer.padding_side, "right")
        self.assertEqual(len(batch_on), 2)
        self.assertEqual(batch_on[0].text, "decoded:10")
        self.assertEqual(batch_on[1].text, "decoded:11,12")
        self.assertAlmostEqual(batch_on[0].token_entropy or 0.0, 1.5, places=3)  # 2 tokens incl EOS
        self.assertAlmostEqual(batch_on[1].token_entropy or 0.0, 1.6667, places=3)  # 3 tokens incl EOS
        self.assertGreater(batch_on[0].probe_cosine or 0.0, 0.9)
        self.assertGreater(batch_on[1].probe_cosine or 0.0, 0.9)

    def test_pilot_runner_batched_repeats_resume_and_bf16_builder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_jsonl = Path(tmpdir) / "batched_pilot.jsonl"
            cfg = PilotConfig(
                conditions=[
                    ExperimentCondition.CONTROL_C,
                    ExperimentCondition.KOREAN_COE_TUNED,
                ],
                problem_ids=["prob_04", "prob_30"],
                repeats=5,
                batch_size=3,
                max_retries=4,
                intervention_threshold=2,
                output_path=out_jsonl,
                dry_run=True,
            )
            summary1 = run_pilot(cfg)
            self.assertEqual(summary1["total_trials"], 20)
            self.assertEqual(summary1["pilot_meta"]["executed_this_run"], 20)
            self.assertEqual(summary1["pilot_meta"]["batch_size"], 3)
            self.assertEqual(len(load_trials_jsonl(out_jsonl)), 20)

            summary2 = run_pilot(cfg)
            self.assertEqual(summary2["pilot_meta"]["executed_this_run"], 0)
            self.assertEqual(summary2["pilot_meta"]["skipped_already_done"], 20)

        bf16_cfg = LocalBF16Config(batch_size=5, track_a_problems=["hard16"], intervention_threshold=3)
        cmd = build_track_a_command(
            "meta-llama/Llama-3.1-8B-Instruct",
            Path("results/phase3_bf16_tau3/track_a.jsonl"),
            Path("results/phase3_bf16_tau3/vectors.pt"),
            [16, 17],
            bf16_cfg,
        )
        self.assertIn("--batch-size", cmd)
        self.assertEqual(cmd[cmd.index("--batch-size") + 1], "5")


if __name__ == "__main__":
    unittest.main()
