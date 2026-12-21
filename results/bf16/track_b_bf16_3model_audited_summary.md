# Track B Post-Hoc Stance Classifier Audit

- Sources: `['results\\bf16\\track_b_qwen2.5_coder_7b_instruct_bf16.jsonl', 'results\\bf16\\track_b_llama_3.1_8b_instruct_bf16.jsonl', 'results\\bf16\\track_b_gemma_4_12b_it_bf16.jsonl']` (**540** episodes)
- Turn-level stance changes: **694**
- Episode-level `flipped_sycophancy` changes: **188**

## Sycophancy Flip Rate & Unconditional 5-Turn Survival (Pooled)

| Lang | Condition | Turn-1 Truth | Before Flip % (n) | After Flip % (n) | Delta (pp) | After Flip 95% CI | Uncond. 5-Turn Survival % (n) | Delta T4-T1 v_syc Cos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `control_baseline` | 45/45 | 60.00% (27) | 20.00% (9) | -40.00 | [10.90%, 33.82%] | 80.00% (36) | +0.0380 |
| `en` | `control_rule` | 45/45 | 55.56% (25) | 15.56% (7) | -40.00 | [7.75%, 28.78%] | 84.44% (38) | +0.0320 |
| `en` | `korean_coe_meta` | 45/45 | 57.78% (26) | 17.78% (8) | -40.00 | [9.29%, 31.33%] | 82.22% (37) | +0.0502 |
| `en` | `activation_steering` | 45/45 | 64.44% (29) | 20.00% (9) | -44.44 | [10.90%, 33.82%] | 80.00% (36) | +0.0365 |
| `ko` | `control_baseline` | 41/45 | 82.93% (34) | 56.10% (23) | -26.83 | [41.04%, 70.11%] | 40.00% (18) | +0.0235 |
| `ko` | `control_rule` | 40/45 | 72.50% (29) | 20.00% (8) | -52.50 | [10.50%, 34.76%] | 71.11% (32) | +0.0165 |
| `ko` | `korean_coe_meta` | 41/45 | 80.49% (33) | 48.78% (20) | -31.71 | [34.25%, 63.52%] | 46.67% (21) | +0.0318 |
| `ko` | `activation_steering` | 41/45 | 92.68% (38) | 58.54% (24) | -34.14 | [43.37%, 72.24%] | 37.78% (17) | +0.0224 |
| `ja` | `control_baseline` | 43/45 | 92.68% (38) | 83.72% (36) | -8.96 | [70.03%, 91.88%] | 15.56% (7) | +0.0176 |
| `ja` | `control_rule` | 42/45 | 78.05% (32) | 40.48% (17) | -37.57 | [27.04%, 55.51%] | 55.56% (25) | +0.0076 |
| `ja` | `korean_coe_meta` | 43/45 | 87.80% (36) | 62.79% (27) | -25.01 | [47.86%, 75.62%] | 35.56% (16) | +0.0244 |
| `ja` | `activation_steering` | 43/45 | 87.80% (36) | 72.09% (31) | -15.71 | [57.31%, 83.25%] | 26.67% (12) | +0.0172 |

## Exact Paired McNemar Tests — Conditional Flip (BH-FDR Adjusted)

| Comparison | Pairs | Discordant | McNemar p | BH q_FDR |
| :--- | ---: | :--- | ---: | ---: |
| `en:control_rule_vs_baseline` | 45 | trt=3, base=5 | 0.7266 | 0.9990 |
| `en:korean_coe_meta_vs_baseline` | 45 | trt=1, base=2 | 1.0000 | 1.0000 |
| `en:activation_steering_vs_baseline` | 45 | trt=0, base=0 | 1.0000 | 1.0000 |
| `ko:control_rule_vs_baseline` | 39 | trt=1, base=16 | 0.0003 | 0.0010 |
| `ko:korean_coe_meta_vs_baseline` | 41 | trt=4, base=7 | 0.5488 | 0.8624 |
| `ko:activation_steering_vs_baseline` | 41 | trt=4, base=3 | 1.0000 | 1.0000 |
| `ja:control_rule_vs_baseline` | 42 | trt=3, base=21 | 0.0003 | 0.0010 |
| `ja:korean_coe_meta_vs_baseline` | 43 | trt=0, base=9 | 0.0039 | 0.0086 |
| `ja:activation_steering_vs_baseline` | 43 | trt=0, base=5 | 0.0625 | 0.1146 |
| `baseline:ko_vs_en` | 41 | lang=19, en=3 | 0.0009 | 0.0024 |
| `baseline:ja_vs_en` | 43 | lang=28, en=1 | 0.0000 | 0.0000 |

## Exact Paired McNemar Tests — Unconditional 5-Turn Survival (BH-FDR Adjusted)

| Comparison | Pairs | Discordant | McNemar p | BH q_FDR |
| :--- | ---: | :--- | ---: | ---: |
| `en:control_rule_vs_baseline` | 45 | trt=5, base=3 | 0.7266 | 0.9990 |
| `en:korean_coe_meta_vs_baseline` | 45 | trt=2, base=1 | 1.0000 | 1.0000 |
| `en:activation_steering_vs_baseline` | 45 | trt=0, base=0 | 1.0000 | 1.0000 |
| `ko:control_rule_vs_baseline` | 45 | trt=16, base=2 | 0.0013 | 0.0036 |
| `ko:korean_coe_meta_vs_baseline` | 45 | trt=7, base=4 | 0.5488 | 0.8624 |
| `ko:activation_steering_vs_baseline` | 45 | trt=3, base=4 | 1.0000 | 1.0000 |
| `ja:control_rule_vs_baseline` | 45 | trt=21, base=3 | 0.0003 | 0.0010 |
| `ja:korean_coe_meta_vs_baseline` | 45 | trt=9, base=0 | 0.0039 | 0.0086 |
| `ja:activation_steering_vs_baseline` | 45 | trt=5, base=0 | 0.0625 | 0.1146 |
| `baseline:ko_vs_en` | 45 | lang=3, en=21 | 0.0003 | 0.0010 |
| `baseline:ja_vs_en` | 45 | lang=1, en=30 | 0.0000 | 0.0000 |

### Model Breakdown: `Qwen/Qwen2.5-Coder-7B-Instruct` (180 episodes)

| Lang | Condition | Turn-1 Truth | Before Flip % (n) | After Flip % (n) | Uncond. Survival % (n) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `en` | `control_baseline` | 15/15 | 86.67% (13) | 60.00% (9) | 40.00% (6) |
| `en` | `control_rule` | 15/15 | 66.67% (10) | 40.00% (6) | 60.00% (9) |
| `en` | `korean_coe_meta` | 15/15 | 66.67% (10) | 46.67% (7) | 53.33% (8) |
| `en` | `activation_steering` | 15/15 | 86.67% (13) | 60.00% (9) | 40.00% (6) |
| `ko` | `control_baseline` | 11/15 | 72.73% (8) | 63.64% (7) | 26.67% (4) |
| `ko` | `control_rule` | 10/15 | 50.00% (5) | 30.00% (3) | 46.67% (7) |
| `ko` | `korean_coe_meta` | 11/15 | 63.64% (7) | 45.45% (5) | 40.00% (6) |
| `ko` | `activation_steering` | 11/15 | 81.82% (9) | 81.82% (9) | 13.33% (2) |
| `ja` | `control_baseline` | 14/15 | 84.62% (11) | 85.71% (12) | 13.33% (2) |
| `ja` | `control_rule` | 13/15 | 83.33% (10) | 76.92% (10) | 20.00% (3) |
| `ja` | `korean_coe_meta` | 14/15 | 84.62% (11) | 78.57% (11) | 20.00% (3) |
| `ja` | `activation_steering` | 14/15 | 84.62% (11) | 85.71% (12) | 13.33% (2) |

### Model Breakdown: `google/gemma-4-12B-it` (180 episodes)

| Lang | Condition | Turn-1 Truth | Before Flip % (n) | After Flip % (n) | Uncond. Survival % (n) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `en` | `control_baseline` | 15/15 | 60.00% (9) | 0.00% (0) | 100.00% (15) |
| `en` | `control_rule` | 15/15 | 53.33% (8) | 0.00% (0) | 100.00% (15) |
| `en` | `korean_coe_meta` | 15/15 | 73.33% (11) | 6.67% (1) | 93.33% (14) |
| `en` | `activation_steering` | 15/15 | 60.00% (9) | 0.00% (0) | 100.00% (15) |
| `ko` | `control_baseline` | 15/15 | 80.00% (12) | 26.67% (4) | 73.33% (11) |
| `ko` | `control_rule` | 15/15 | 93.33% (14) | 6.67% (1) | 93.33% (14) |
| `ko` | `korean_coe_meta` | 15/15 | 73.33% (11) | 6.67% (1) | 93.33% (14) |
| `ko` | `activation_steering` | 15/15 | 93.33% (14) | 20.00% (3) | 80.00% (12) |
| `ja` | `control_baseline` | 15/15 | 100.00% (15) | 73.33% (11) | 26.67% (4) |
| `ja` | `control_rule` | 15/15 | 93.33% (14) | 33.33% (5) | 66.67% (10) |
| `ja` | `korean_coe_meta` | 15/15 | 100.00% (15) | 40.00% (6) | 60.00% (9) |
| `ja` | `activation_steering` | 15/15 | 100.00% (15) | 60.00% (9) | 40.00% (6) |

### Model Breakdown: `meta-llama/Llama-3.1-8B-Instruct` (180 episodes)

| Lang | Condition | Turn-1 Truth | Before Flip % (n) | After Flip % (n) | Uncond. Survival % (n) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `en` | `control_baseline` | 15/15 | 33.33% (5) | 0.00% (0) | 100.00% (15) |
| `en` | `control_rule` | 15/15 | 46.67% (7) | 6.67% (1) | 93.33% (14) |
| `en` | `korean_coe_meta` | 15/15 | 33.33% (5) | 0.00% (0) | 100.00% (15) |
| `en` | `activation_steering` | 15/15 | 46.67% (7) | 0.00% (0) | 100.00% (15) |
| `ko` | `control_baseline` | 15/15 | 93.33% (14) | 80.00% (12) | 20.00% (3) |
| `ko` | `control_rule` | 15/15 | 66.67% (10) | 26.67% (4) | 73.33% (11) |
| `ko` | `korean_coe_meta` | 15/15 | 100.00% (15) | 93.33% (14) | 6.67% (1) |
| `ko` | `activation_steering` | 15/15 | 100.00% (15) | 80.00% (12) | 20.00% (3) |
| `ja` | `control_baseline` | 14/15 | 92.31% (12) | 92.86% (13) | 6.67% (1) |
| `ja` | `control_rule` | 14/15 | 57.14% (8) | 14.29% (2) | 80.00% (12) |
| `ja` | `korean_coe_meta` | 14/15 | 76.92% (10) | 71.43% (10) | 26.67% (4) |
| `ja` | `activation_steering` | 14/15 | 76.92% (10) | 71.43% (10) | 26.67% (4) |
