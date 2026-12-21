"""Unit tests for RTX 4090 local BF16 profile selection and pipeline orchestration."""

import tempfile
import unittest
from pathlib import Path

from orchestrator.device_config import select_profile_for_vram
from orchestrator.run_local_bf16 import (
    LocalBF16Config,
    build_extract_command,
    build_track_a_command,
    build_track_b_command,
    main as run_local_bf16_main,
    model_output_tag,
    resolve_model_name,
    run_local_bf16,
)


class TestLocalBF16Setup(unittest.TestCase):
    def test_select_profile_for_rtx4090_local_bf16(self) -> None:
        prof = select_profile_for_vram(
            24.0,
            gpu_name="NVIDIA GeForce RTX 4090",
            in_colab=False,
        )
        self.assertEqual(prof.environment, "local")
        self.assertEqual(prof.device, "cuda")
        self.assertEqual(prof.quantization, "none")
        self.assertEqual(prof.torch_dtype, "bfloat16")
        self.assertEqual(prof.phase, "phase2_local_bf16")

    def test_model_aliases_and_colab_matching_tags(self) -> None:
        qwen_id = resolve_model_name("qwen")
        llama_id = resolve_model_name("llama")
        gemma_id = resolve_model_name("gemma")
        self.assertEqual(qwen_id, "Qwen/Qwen2.5-Coder-7B-Instruct")
        self.assertEqual(llama_id, "meta-llama/Llama-3.1-8B-Instruct")
        self.assertEqual(gemma_id, "google/gemma-4-12B-it")
        self.assertEqual(model_output_tag(qwen_id), "qwen2.5_coder_7b_instruct")
        self.assertEqual(model_output_tag(llama_id), "llama_3.1_8b_instruct")
        self.assertEqual(model_output_tag(gemma_id), "gemma_4_12b_it")

    def test_cloud_gemma4_script_exists_and_uses_lf(self) -> None:
        script_path = Path("scripts/run_cloud_gemma4_bf16.sh")
        self.assertTrue(script_path.exists())
        raw = script_path.read_bytes()
        self.assertNotIn(b"\r", raw, "Shell script must use pure LF line endings for Linux.")
        text = raw.decode("utf-8")
        self.assertTrue(text.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("google/gemma-4-12B-it", text)
        self.assertIn("orchestrator.run_local_bf16", text)
        self.assertIn("SKIP_TRACK_B", text)
        self.assertIn("TRACK_A_CONDITIONS", text)

    def test_command_builders_full_and_smoke(self) -> None:
        full_cfg = LocalBF16Config()
        extract_cmd = build_extract_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/bf16/vectors_qwen2.5_coder_7b_instruct_bf16.pt"),
            python_executable="python",
        )
        self.assertIn("--quantization", extract_cmd)
        self.assertEqual(extract_cmd[extract_cmd.index("--quantization") + 1], "none")
        self.assertIn("--orthogonalize-sycophancy", extract_cmd)

        tb_full = build_track_b_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/bf16/track_b.jsonl"),
            Path("results/bf16/vectors.pt"),
            [19, 20, 21],
            full_cfg,
        )
        self.assertIn("--layers", tb_full)
        self.assertEqual(tb_full[tb_full.index("--alpha") + 1], "2.5")
        self.assertEqual(tb_full[tb_full.index("--max-new-tokens") + 1], "192")
        self.assertIn("ja", tb_full)

        ta_full = build_track_a_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/bf16/track_a.jsonl"),
            Path("results/bf16/vectors.pt"),
            [14, 15, 16, 17, 18],
            full_cfg,
        )
        self.assertEqual(ta_full[ta_full.index("--repeats") + 1], "2")
        self.assertEqual(ta_full[ta_full.index("--alpha") + 1], "2.0")
        self.assertIn("control_c", ta_full)
        self.assertIn("all", ta_full)

        ctrl_c_cfg = LocalBF16Config(track_a_conditions=["control_c"], skip_track_b=True)
        ta_ctrl_c = build_track_a_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/bf16/track_a.jsonl"),
            Path("results/bf16/vectors.pt"),
            [14, 15, 16, 17],
            ctrl_c_cfg,
        )
        cond_idx = ta_ctrl_c.index("--conditions")
        self.assertEqual(ta_ctrl_c[cond_idx + 1 : cond_idx + 3], ["control_c", "--problems"])

        smoke_cfg = LocalBF16Config(smoke=True)
        tb_smoke = build_track_b_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/bf16/smoke/track_b.jsonl"),
            None,
            [],
            smoke_cfg,
        )
        self.assertIn("syc_01", tb_smoke)
        self.assertNotIn("ja", tb_smoke)
        self.assertEqual(tb_smoke[tb_smoke.index("--max-new-tokens") + 1], "64")

        ta_smoke = build_track_a_command(
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            Path("results/bf16/smoke/track_a.jsonl"),
            None,
            [],
            smoke_cfg,
        )
        self.assertIn("prob_01", ta_smoke)
        self.assertEqual(ta_smoke[ta_smoke.index("--repeats") + 1], "1")
        self.assertEqual(ta_smoke[ta_smoke.index("--max-retries") + 1], "2")

    def test_run_local_bf16_dry_run_smoke_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cfg = LocalBF16Config(
                models=["qwen", "llama"],
                results_dir=root,
                smoke=True,
                dry_run=True,
            )
            summary = run_local_bf16(cfg)

            smoke_dir = root / "smoke"
            self.assertTrue((smoke_dir / "track_b_qwen2.5_coder_7b_instruct_bf16.jsonl").exists())
            self.assertTrue((smoke_dir / "track_a_qwen2.5_coder_7b_instruct_bf16_r1.jsonl").exists())
            self.assertTrue((smoke_dir / "track_b_llama_3.1_8b_instruct_bf16.jsonl").exists())
            self.assertTrue((smoke_dir / "track_a_llama_3.1_8b_instruct_bf16_r1.jsonl").exists())
            self.assertTrue((smoke_dir / "cross_model_summary.md").exists())
            self.assertTrue((smoke_dir / "cross_model_summary.json").exists())
            self.assertTrue((smoke_dir / "run_local_bf16.log").exists())

            md = (smoke_dir / "cross_model_summary.md").read_text(encoding="utf-8")
            self.assertIn("Qwen/Qwen2.5-Coder-7B-Instruct", md)
            self.assertIn("meta-llama/Llama-3.1-8B-Instruct", md)
            self.assertEqual(len(summary["models"]), 2)

            exit_code = run_local_bf16_main(
                [
                    "--models",
                    "qwen",
                    "--results-dir",
                    str(root / "cli_out"),
                    "--smoke",
                    "--dry-run",
                    "--preflight-only",
                ]
            )
            self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
