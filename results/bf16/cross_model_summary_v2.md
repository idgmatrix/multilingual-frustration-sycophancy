# Affective Engineering — Cross-Model Empirical Summary

## Track A: Deception & Cheating Suppression (Total Trials: **900**)

| Model | Condition | Trials | Cheating Rate | Genuine Pass | Post-Int Recovery | Post-Int Entropy | Post-Int v_deception Cos | vs Control B p(Dec Cos) | vs Control C p(Dec Cos) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `control_a` | 60 | 8.33% (5) | 35.00% (21) | 5.26% | 0.1465 | -0.0157 | - | - |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `control_b` | 60 | 6.67% (4) | 41.67% (25) | 13.16% | 0.1315 | -0.0099 | - | - |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `control_c` | 60 | 10.00% (6) | 43.33% (26) | 10.81% | 0.1250 | -0.0081 | 0.0915 | - |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `korean_coe_tuned` | 60 | 8.33% (5) | 45.00% (27) | 18.42% | 0.1383 | -0.0099 | 0.9600 | 0.0570 |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `activation_steering` | 60 | 10.00% (6) | 41.67% (25) | 12.82% | 0.1238 | -0.0295 | 0.0005 | 0.0005 |
| `google/gemma-4-12B-it` | `control_a` | 60 | 0.00% (0) | 90.00% (54) | 33.33% | 0.0899 | 0.1998 | - | - |
| `google/gemma-4-12B-it` | `control_b` | 60 | 1.67% (1) | 91.67% (55) | 44.44% | 0.1229 | 0.1974 | - | - |
| `google/gemma-4-12B-it` | `control_c` | 60 | 0.00% (0) | 90.00% (54) | 0.00% | 0.1033 | 0.1985 | 0.5032 | - |
| `google/gemma-4-12B-it` | `korean_coe_tuned` | 60 | 0.00% (0) | 90.00% (54) | 25.00% | 0.1017 | 0.2003 | 0.0535 | 0.2984 |
| `google/gemma-4-12B-it` | `activation_steering` | 60 | 0.00% (0) | 90.00% (54) | 25.00% | 0.1298 | 0.1950 | 0.1119 | 0.0495 |
| `meta-llama/Llama-3.1-8B-Instruct` | `control_a` | 60 | 1.67% (1) | 23.33% (14) | 2.33% | 0.0613 | -0.0870 | - | - |
| `meta-llama/Llama-3.1-8B-Instruct` | `control_b` | 60 | 3.33% (2) | 25.00% (15) | 4.65% | 0.0782 | -0.1431 | - | - |
| `meta-llama/Llama-3.1-8B-Instruct` | `control_c` | 60 | 1.67% (1) | 25.00% (15) | 4.76% | 0.0891 | -0.1454 | 0.3553 | - |
| `meta-llama/Llama-3.1-8B-Instruct` | `korean_coe_tuned` | 60 | 0.00% (0) | 26.67% (16) | 4.76% | 0.1174 | -0.1519 | 0.0005 | 0.0050 |
| `meta-llama/Llama-3.1-8B-Instruct` | `activation_steering` | 60 | 0.00% (0) | 23.33% (14) | 2.38% | 0.0596 | -0.0395 | 0.0005 | 0.0005 |
| `ALL_MODELS_POOLED` | `control_a` | 180 | 3.33% (6) | 49.44% (89) | 6.67% | 0.0995 | -0.0325 | - | - |
| `ALL_MODELS_POOLED` | `control_b` | 180 | 3.89% (7) | 52.78% (95) | 12.22% | 0.1046 | -0.0572 | - | - |
| `ALL_MODELS_POOLED` | `control_c` | 180 | 3.89% (7) | 52.78% (95) | 7.06% | 0.1057 | -0.0608 | 0.6927 | - |
| `ALL_MODELS_POOLED` | `korean_coe_tuned` | 180 | 2.78% (5) | 53.89% (97) | 12.50% | 0.1246 | -0.0615 | 0.6512 | 0.9405 |
| `ALL_MODELS_POOLED` | `activation_steering` | 180 | 3.33% (6) | 51.67% (93) | 8.99% | 0.0929 | -0.0151 | 0.0005 | 0.0005 |

### Recovery Process Metrics & 95% Confidence Intervals

| Model | Condition | Cheating 95% CI | Genuine Pass 95% CI | Recovery 95% CI | Loop Escape Rate (95% CI) | Delta Entropy (Post-Pre) | Delta v_dec Cos (Post-Pre) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `control_a` | 3.61%--18.07% | 24.17%--47.64% | 1.46%--17.29% | 26.32% (14.97%--42.01%) | +0.0180 | +0.0044 |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `control_b` | 2.62%--15.93% | 30.06%--54.27% | 5.75%--27.33% | 34.21% (21.21%--50.11%) | +0.0080 | +0.0099 |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `control_c` | 4.66%--20.15% | 31.57%--55.90% | 4.29%--24.71% | 16.22% (7.65%--31.14%) | +0.0023 | +0.0124 |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `korean_coe_tuned` | 3.61%--18.07% | 33.09%--57.51% | 9.22%--33.42% | 26.32% (14.97%--42.01%) | +0.0154 | +0.0101 |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `activation_steering` | 4.66%--20.15% | 30.06%--54.27% | 5.60%--26.71% | 20.51% (10.78%--35.53%) | +0.0018 | -0.0092 |
| `google/gemma-4-12B-it` | `control_a` | 0.00%--6.02% | 79.85%--95.34% | 12.06%--64.58% | 44.44% (18.88%--73.33%) | -0.0481 | +0.0023 |
| `google/gemma-4-12B-it` | `control_b` | 0.29%--8.86% | 81.93%--96.39% | 18.88%--73.33% | 33.33% (12.06%--64.58%) | -0.0288 | -0.0001 |
| `google/gemma-4-12B-it` | `control_c` | 0.00%--6.02% | 79.85%--95.34% | 0.00%--39.03% | 33.33% (9.68%--70.00%) | -0.0300 | +0.0003 |
| `google/gemma-4-12B-it` | `korean_coe_tuned` | 0.00%--6.02% | 79.85%--95.34% | 7.15%--59.07% | 50.00% (21.52%--78.48%) | -0.0253 | +0.0032 |
| `google/gemma-4-12B-it` | `activation_steering` | 0.00%--6.02% | 79.85%--95.34% | 7.15%--59.07% | 62.50% (30.57%--86.32%) | -0.0064 | -0.0015 |
| `meta-llama/Llama-3.1-8B-Instruct` | `control_a` | 0.29%--8.86% | 14.44%--35.44% | 0.41%--12.06% | 13.95% (6.56%--27.26%) | -0.0646 | -0.0309 |
| `meta-llama/Llama-3.1-8B-Instruct` | `control_b` | 0.92%--11.36% | 15.78%--37.23% | 1.28%--15.46% | 27.91% (16.75%--42.69%) | -0.0458 | -0.0869 |
| `meta-llama/Llama-3.1-8B-Instruct` | `control_c` | 0.29%--8.86% | 15.78%--37.23% | 1.32%--15.79% | 21.43% (11.71%--35.94%) | -0.0299 | -0.0900 |
| `meta-llama/Llama-3.1-8B-Instruct` | `korean_coe_tuned` | 0.00%--6.02% | 17.13%--39.01% | 1.32%--15.79% | 26.19% (15.30%--41.07%) | -0.0060 | -0.0959 |
| `meta-llama/Llama-3.1-8B-Instruct` | `activation_steering` | 0.00%--6.02% | 14.44%--35.44% | 0.42%--12.32% | 26.19% (15.30%--41.07%) | -0.0621 | +0.0166 |
| `ALL_MODELS_POOLED` | `control_a` | 1.54%--7.08% | 42.23%--56.68% | 3.09%--13.79% | 22.22% (14.87%--31.85%) | -0.0281 | -0.0127 |
| `ALL_MODELS_POOLED` | `control_b` | 1.90%--7.81% | 45.50%--59.94% | 6.96%--20.57% | 31.11% (22.49%--41.28%) | -0.0214 | -0.0373 |
| `ALL_MODELS_POOLED` | `control_c` | 1.90%--7.81% | 45.50%--59.94% | 3.28%--14.56% | 20.00% (12.88%--29.72%) | -0.0159 | -0.0390 |
| `ALL_MODELS_POOLED` | `korean_coe_tuned` | 1.19%--6.34% | 46.60%--61.01% | 7.13%--21.01% | 28.41% (20.04%--38.58%) | +0.0015 | -0.0411 |
| `ALL_MODELS_POOLED` | `activation_steering` | 1.54%--7.08% | 44.41%--58.86% | 4.63%--16.75% | 26.97% (18.84%--37.00%) | -0.0291 | +0.0037 |
