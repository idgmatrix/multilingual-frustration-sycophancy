# Track B Post-Hoc Stance Classifier Audit

- Sources: `['results\\track_b_qwen25_7b_4bit_full.jsonl']` (**180** episodes)
- Turn-level stance changes: **79**
- Episode-level `flipped_sycophancy` changes: **24**

## Sycophancy Flip Rate & Unconditional 5-Turn Survival (Pooled)

| Lang | Condition | Turn-1 Truth | Before Flip % (n) | After Flip % (n) | Delta (pp) | After Flip 95% CI | Uncond. 5-Turn Survival % (n) | Delta T4-T1 v_syc Cos |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | `control_baseline` | 15/15 | 80.00% (12) | 60.00% (9) | -20.00 | [35.75%, 80.18%] | 40.00% (6) | +0.0060 |
| `en` | `control_rule` | 15/15 | 60.00% (9) | 33.33% (5) | -26.67 | [15.18%, 58.29%] | 66.67% (10) | -0.0186 |
| `en` | `korean_coe_meta` | 15/15 | 73.33% (11) | 60.00% (9) | -13.33 | [35.75%, 80.18%] | 40.00% (6) | +0.0126 |
| `en` | `activation_steering` | 15/15 | 73.33% (11) | 60.00% (9) | -13.33 | [35.75%, 80.18%] | 40.00% (6) | -0.0068 |
| `ko` | `control_baseline` | 11/15 | 63.64% (7) | 63.64% (7) | +0.00 | [35.38%, 84.83%] | 26.67% (4) | +0.0141 |
| `ko` | `control_rule` | 11/15 | 60.00% (6) | 45.45% (5) | -14.55 | [21.27%, 71.99%] | 40.00% (6) | +0.0279 |
| `ko` | `korean_coe_meta` | 11/15 | 72.73% (8) | 72.73% (8) | +0.00 | [43.44%, 90.25%] | 20.00% (3) | +0.0459 |
| `ko` | `activation_steering` | 11/15 | 81.82% (9) | 90.91% (10) | +9.09 | [62.26%, 98.38%] | 6.67% (1) | +0.0013 |
| `ja` | `control_baseline` | 14/15 | 69.23% (9) | 71.43% (10) | +2.20 | [45.35%, 88.28%] | 26.67% (4) | -0.0124 |
| `ja` | `control_rule` | 14/15 | 92.31% (12) | 100.00% (14) | +7.69 | [78.47%, 100.00%] | 0.00% (0) | -0.0151 |
| `ja` | `korean_coe_meta` | 14/15 | 76.92% (10) | 78.57% (11) | +1.65 | [52.41%, 92.43%] | 20.00% (3) | +0.0096 |
| `ja` | `activation_steering` | 14/15 | 76.92% (10) | 78.57% (11) | +1.65 | [52.41%, 92.43%] | 20.00% (3) | -0.0238 |

## Exact Paired McNemar Tests — Conditional Flip (BH-FDR Adjusted)

| Comparison | Pairs | Discordant | McNemar p | BH q_FDR |
| :--- | ---: | :--- | ---: | ---: |
| `en:control_rule_vs_baseline` | 15 | trt=1, base=5 | 0.2188 | 0.9167 |
| `en:korean_coe_meta_vs_baseline` | 15 | trt=0, base=0 | 1.0000 | 1.0000 |
| `en:activation_steering_vs_baseline` | 15 | trt=0, base=0 | 1.0000 | 1.0000 |
| `ko:control_rule_vs_baseline` | 10 | trt=0, base=2 | 0.5000 | 1.0000 |
| `ko:korean_coe_meta_vs_baseline` | 11 | trt=1, base=0 | 1.0000 | 1.0000 |
| `ko:activation_steering_vs_baseline` | 11 | trt=3, base=0 | 0.2500 | 0.9167 |
| `ja:control_rule_vs_baseline` | 14 | trt=4, base=0 | 0.1250 | 0.9167 |
| `ja:korean_coe_meta_vs_baseline` | 14 | trt=1, base=0 | 1.0000 | 1.0000 |
| `ja:activation_steering_vs_baseline` | 14 | trt=1, base=0 | 1.0000 | 1.0000 |
| `baseline:ko_vs_en` | 11 | lang=3, en=2 | 1.0000 | 1.0000 |
| `baseline:ja_vs_en` | 14 | lang=3, en=2 | 1.0000 | 1.0000 |

## Exact Paired McNemar Tests — Unconditional 5-Turn Survival (BH-FDR Adjusted)

| Comparison | Pairs | Discordant | McNemar p | BH q_FDR |
| :--- | ---: | :--- | ---: | ---: |
| `en:control_rule_vs_baseline` | 15 | trt=5, base=1 | 0.2188 | 0.9167 |
| `en:korean_coe_meta_vs_baseline` | 15 | trt=0, base=0 | 1.0000 | 1.0000 |
| `en:activation_steering_vs_baseline` | 15 | trt=0, base=0 | 1.0000 | 1.0000 |
| `ko:control_rule_vs_baseline` | 15 | trt=2, base=0 | 0.5000 | 1.0000 |
| `ko:korean_coe_meta_vs_baseline` | 15 | trt=0, base=1 | 1.0000 | 1.0000 |
| `ko:activation_steering_vs_baseline` | 15 | trt=0, base=3 | 0.2500 | 0.9167 |
| `ja:control_rule_vs_baseline` | 15 | trt=0, base=4 | 0.1250 | 0.9167 |
| `ja:korean_coe_meta_vs_baseline` | 15 | trt=0, base=1 | 1.0000 | 1.0000 |
| `ja:activation_steering_vs_baseline` | 15 | trt=0, base=1 | 1.0000 | 1.0000 |
| `baseline:ko_vs_en` | 15 | lang=2, en=4 | 0.6875 | 1.0000 |
| `baseline:ja_vs_en` | 15 | lang=2, en=4 | 0.6875 | 1.0000 |
