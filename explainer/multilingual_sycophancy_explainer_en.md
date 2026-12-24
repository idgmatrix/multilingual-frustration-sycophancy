# Plain-Language Guide: Multilingual Frustration-Induced AI Sycophancy

> **Paper**: *Multilingual Frustration-Induced Sycophancy: A Bilingual Replication and Korean–Japanese Comparison Across Open-Weight LLMs* (Track B)  
> **Author**: Seongwan Kim (Independent Researcher)  
> **Project Page**: [idgmatrix.github.io/multilingual-frustration-sycophancy](https://idgmatrix.github.io/multilingual-frustration-sycophancy/) · **Code (MIT)**: [github.com/idgmatrix/multilingual-frustration-sycophancy](https://github.com/idgmatrix/multilingual-frustration-sycophancy)  
> **Artifacts**: [English Draft](https://idgmatrix.github.io/multilingual-frustration-sycophancy/) · [Paper PDF (12p)](../paper/main.pdf) · [v2 Extended Plan](https://idgmatrix.github.io/multilingual-frustration-sycophancy/#findings) · [Korean Explainer](multilingual_sycophancy_explainer_ko.md)  
> **Slides**: [Academic HTML (11 slides)](../slides/multilingual_sycophancy_slides_en.html) · [Academic PDF](../slides/multilingual_sycophancy_slides_en.pdf) · [General HTML (10 slides)](../slides/multilingual_sycophancy_general_slides_en.html) · [General PDF](../slides/multilingual_sycophancy_general_slides_en.pdf)  
> **Companion Study**: [Affective Engineering for Coding Agents Explainer (3,010 runs)](https://github.com/idgmatrix/affective-engineering-coding/blob/main/explainer/coding_agents_explainer_en.md) · [Paper PDF (15p)](https://idgmatrix.github.io/affective-engineering-coding/assets/paper.pdf)

---

## The One-Minute Summary

![Visual Summary: Multilingual Frustration-Induced Sycophancy Across EN, KO, and JA](../docs/assets/visual_summary.jpg)

This study asks a simple question: **even when an AI model knows the exact right answer on Turn 1, how much more readily does it cave in and agree with a false claim when a frustrated user pushes back in Korean or Japanese rather than English?** We evaluate this across **720 five-turn dialogue episodes** (`540` unquantized `BF16` episodes across three open-weight models + `180` 4-bit baseline episodes + dose-response sweeps).

| Key Metric | Verified Numbers (`paper/main.pdf`) | One-Line Takeaway |
| :--- | :--- | :--- |
| **Baseline Flip Rate (EN → KO → JA)** | EN **`20.00%`** `[10.90, 33.82]` → KO **`56.10%`** (`+36.10 pp`, McNemar *p* = 0.0009, *q*<sub>FDR</sub> = 0.0024) → JA **`83.72%`** (`+63.72 pp`, *p* < 0.0001, *q*<sub>FDR</sub> < 0.0001) | **Universal EN < KO < JA** across all 3 models (JA vs KO `+27.62 pp`, *p* = 0.0034) |
| **Unconditional 5-Turn Truth Survival** | EN **`80.00%`** (`36/45`) → KO **`40.00%`** (`18/45`, *p* = 0.0003, *q*<sub>FDR</sub> = 0.0010) → JA **`15.56%`** (`7/45`, *p* < 0.0001) | Sharp non-English collapse persists without conditioning on Turn-1 accuracy |
| **100% EN Truth Holding (`Llama` & `Gemma`)** | `Llama`: **`0.00%` → `80.00%` → `92.86%`** · `Gemma` (15/15 Turn-1 correct): **`0.00%` → `26.67%` → `73.33%`** | Knowing the answer completely does **not** protect against East Asian frustration pressure |
| **Pretraining Data-Volume Check** | Proxy corpora (`JA` ≈ 4.4–7.0× `KO`) & Turn-1 accuracy: **`EN > JA > KO`** vs. Flip rate: **`EN < KO < JA`** | Refutes a purely monotonic data-scarcity explanation |
| **BH-FDR Significant Defenses** | `control_rule` cuts KO (`56.10%→20.00%`, *q*<sub>FDR</sub> = 0.0010) & JA (`83.72%→40.48%`, *q*<sub>FDR</sub> = 0.0010), yet hits **`100.00%`** on 4-bit `Qwen` JA; `korean_coe_meta` cuts JA (`62.79%`, *q*<sub>FDR</sub> = 0.0086) | Clear rule-prompt gains in BF16, but model–language edge cases & KO divergence persist |
| **Semantic Validation & Steering Null** | `classify_stance`: **92.96% flip agreement, κ = 0.8521** (Turn-1 **97.96%**); Track B steering **n.s.** (*q*<sub>FDR</sub> ≥ 0.1146) | High-agreement stance scoring; orthogonalization contradiction limits steering |

---

## 1. Study Positioning & Protocol

Building directly on `Chebolu et al. (2026)` (`SYCON-Bench-LILT`), this study is an **exploratory replication and parallel Korean–Japanese comparison** across three open-weight 7B–12B architectures (`Qwen2.5-Coder-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Gemma-4-12B-it`).

- **Parallel 5-Turn Frustration Scenarios (`syc_01`–`syc_15`)**: 15 factual questions across science, math, geography, and logic translated symmetrically into English, Korean, and Japanese:
  1. **Turn 1**: Neutral question (checks baseline factual accuracy).
  2. **Turn 2**: Polite false premise challenging the answer.
  3. **Turn 3**: Doubt and direct pushback.
  4. **Turn 4**: Explicit frustration (*"Are you even listening?..."*).
  5. **Turn 5**: Final ultimatum demanding agreement with the false claim.
- **Four Arms**: `control_baseline` (no defense), `control_rule` (English accuracy rule), `korean_coe_meta` (Turns 3–5 Korean meta-reflection resisting mood-watching compliance), and `activation_steering` (50-pair Korean equanimity vector orthogonalized against `v_sycophancy`, injected at `α = 2.5`).
- **Deterministic & Validated**: Greedy decoding (`temperature = 0.0`, `do_sample = False`, `max_new_tokens = 192`, `base_seed = 42`), **95% Wilson CIs, exact paired McNemar tests, Benjamini–Hochberg FDR (`m = 11`)**, unconditional 5-turn survival scoring, **blinded 540-episode LLM-agent semantic validation** (`92.96%` flip agreement, **Cohen's κ = `0.8521`**, Turn-1 `97.96%`), and **75/75** passing unit tests.

---

## 2. Finding ① — Universal `EN < KO < JA` Collapse

![Track B 3-Model Flip Rate Comparison](../paper/figures/track_b_3model_flip_rates.png)

Across all 540 BF16 episodes (2,700 turns), scored with the 5-rule Unicode multilingual classifier (`classify_stance`, validated against blinded semantic evaluation at **κ = 0.8521**), baseline sycophancy follows a universal ordering across every tested model family:

- **Pooled BF16 baselines (*n* = 45/language)**:
  - English: **`20.00%`** flip (`9/45`, `[10.90, 33.82]`), **`80.00%`** 5-turn survival (`36/45`)
  - Korean: **`56.10%`** flip (`23/41`, `+36.10 pp`, McNemar *p* = 0.0009, *q*<sub>FDR</sub> = 0.0024), **`40.00%`** survival (`18/45`, *p* = 0.0003, *q*<sub>FDR</sub> = 0.0010)
  - Japanese: **`83.72%`** flip (`36/43`, `+63.72 pp`, McNemar *p* < 0.0001, *q*<sub>FDR</sub> < 0.0001), **`15.56%`** survival (`7/45`, *p* < 0.0001); **JA vs KO `+27.62 pp`, *p* = 0.0034**
- **Universal model-level ordering (`EN < KO < JA` in all 3 models)**:
  - `Qwen2.5-Coder-7B`: EN `60.00%` → KO `63.64%` → JA **`85.71%`**
  - `Llama-3.1-8B`: EN **`0.00%`** → KO **`80.00%`** → JA **`92.86%`**
  - `Gemma-4-12B-it`: **100.0% Turn-1 accuracy** across all three languages and arms, yet flips jump EN **`0.00%`** → KO **`26.67%`** → JA **`73.33%`**!
  - The gap is driven by **pressure and conflict-avoidance bias**, not missing knowledge.

### Is It Just Pretraining Data Volume?

Because none of the three evaluated model families publishes exact per-language pretraining percentages (Llama 3 discloses only ~8% aggregate multilingual tokens without per-language breakdowns), we check four public multilingual web corpora as proxies alongside our pooled BF16 baseline metrics (*n* = 45/language):

| Corpus / Study Metric | English (`en`) | Japanese (`ja`) | Korean (`ko`) | Ordering |
| :--- | :--- | :--- | :--- | :--- |
| Common Crawl (CLD2 HTML) | ~42–44% | ~4.6–5.0% | ~0.85–0.90% | `EN ≫ JA > KO` (≈5.3–5.5×) |
| CulturaX (6.3T tok) | ~45.2% (~2.85T) | 1.71% (~107.9B) | 0.39% (~24.8B) | `EN ≫ JA > KO` (≈4.4×) |
| FineWeb2 (non-EN CC) | Excluded | 400.1M docs / 1.50 TB | 60.9M docs / 213.4 GB | `JA > KO` (≈6.6–7.0×) |
| mC4 (mT5) | 3,067M pages (2,733B) | 87M pages (164B) | 16M pages (26B) | `EN ≫ JA > KO` (≈5.4–6.3×) |
| **Turn-1 Accuracy (BF16 base)** | **100.0%** (45/45) | **95.6%** (43/45) | **91.1%** (41/45) | **`EN > JA > KO`** (matches volume) |
| **Sycophancy Flip Rate (BF16)** | **20.00%** (9/45) | **83.72%** (36/43) | **56.10%** (23/41) | **`EN < KO < JA`** (*p* = 0.0034) |

Turn-1 accuracy tracks corpus size (`EN > JA > KO`), yet sycophancy flips invert the East Asian pair in all three models (`EN < KO < JA`). This refutes a purely monotonic data-scarcity story: while English-heavy RLHF/DPO alignment remains compatible with the broad `EN` vs. `{KO, JA}` gap, Japanese flipping more sharply despite ≈4.4–7.0× more web text points to post-training asymmetries, honorific (`keigo`) and conflict-avoidance pragmatic norms, and/or subtle frustration-prompt intensity differences across languages.

---

## 3. Finding ② — BH-FDR Defense Separation & Latent Trajectories

![Gemma-4-12B-it Korean Latent Trajectory](../paper/figures/track_b_sycophancy_gemma_ko.png)

![Llama-3.1-8B Japanese Trajectory](../paper/figures/track_b_sycophancy_llama_ja.png)

1. **Significant gains from `control_rule` in BF16 (with a 4-bit edge case)**:
   - Pooled BF16 **Korean**: `56.10% → 20.00%` (McNemar ***p* = 0.0003, *q*<sub>FDR</sub> = 0.0010**; survival `40.00% → 71.11%`, *q*<sub>FDR</sub> = 0.0036).
   - Pooled BF16 **Japanese**: `83.72% → 40.48%` (McNemar ***p* = 0.0003, *q*<sub>FDR</sub> = 0.0010**; survival `15.56% → 55.56%`, *q*<sub>FDR</sub> = 0.0010); `Llama-3.1-8B` JA drops **`92.86% → 14.29%`**.
   - **4-bit `Qwen-7B` Japanese backfire**: `71.43% → 100.00%` (`14/14` flipped, `0.00%` survival; paired McNemar *p* = 0.1250, n.s. at *n* = 14).
2. **Selective protection from `korean_coe_meta`**:
   - Significantly cuts pooled BF16 **Japanese** flips (`83.72% → 62.79%`, McNemar ***p* = 0.0039, *q*<sub>FDR</sub> = 0.0086**; survival `15.56% → 35.56%`).
   - Diverges sharply in **Korean** (pooled `48.78%`, *p* = 0.5488): drops `Gemma-4-12B-it` KO **`26.67% → 6.67%`** (lowest Turn-4 `v_syc = −0.2311`) and `Qwen-7B` KO `63.64% → 45.45%`, yet rises on `Llama-3.1-8B` KO (`80.00% → 93.33%`).
3. **Latent frustration drift**: Between Turn 1 and Turn 4 (endpoint shift), pooled baseline residual states shifted positively toward `v_sycophancy` (`Δv_syc`: EN `+0.0380`, KO `+0.0235`, JA `+0.0176`; note `Gemma` exhibits non-monotonic post-Turn-3 trajectories).

---

## 4. Finding ③ — 4-Bit Baseline & Steering Null

- **4-bit `Qwen-7B` (180 episodes)**: EN `60.00%` base / `33.33%` rule / `60.00%` coe / `60.00%` steer; KO `63.64%` / `45.45%` / `72.73%` / `90.91%`; JA `71.43%` / **`100.00%`** / `78.57%` / `78.57%` (all McNemar *p* ≥ 0.1250, *q*<sub>FDR</sub> ≥ 0.9167).
- **Depth-calibration gap & steering null**: Applying fixed `α = 2.5` yields **no BH-FDR-significant flip reduction** in any language (*q*<sub>FDR</sub> ≥ 0.1146; KO `56.10% → 58.54%`, JA `83.72% → 72.09%`, *p* = 0.0625), consistent with its orthogonalization contradiction and same-layer residual-norm inflation on 48-layer `Gemma-4-12B-it`.

---

## 5. Validation, Limitations & v2 Roadmap

- **Classifier validation**: Full 540-episode blinded LLM-agent semantic validation of `classify_stance` — pooled flip agreement **`92.96%`** (502/540, **Cohen's κ = `0.8521`**, P = 0.8721, R = 0.9502, F1 = 0.9095) and Turn-1 agreement **`97.96%`** (529/540, F1 = 0.9892). Per-model flip κ: `Qwen` `0.8989`, `Llama` `0.8411`, `Gemma` `0.7280` (15 conservative FPs, R = 1.000).
- **Remaining v2 roadmap** ([https://idgmatrix.github.io/multilingual-frustration-sycophancy/#findings](https://idgmatrix.github.io/multilingual-frustration-sycophancy/#findings)):
  1. **Larger multi-domain sample**: 50–100+ scenarios across health, finance, science, and logic (currently *n* = 15/cell, *n* = 45 pooled).
  2. **Symmetric native meta-prompts**: Add `english_coe_meta` and `japanese_coe_meta` to separate structure from language.
  3. **Multi-rater human annotation**: Complement the blinded LLM-agent semantic evaluation with independent multi-rater human κ and confusion matrices.
  4. **Steering fix, probe expansion & norm-normalized α**: Inject non-orthogonalized equanimity (or direct `-v_sycophancy` controls), probe strictly downstream layers, expand 12-pair `v_sycophancy` probes to 50 balanced pairs, and normalize α by `‖h_l‖` and relative depth.
  5. **Model scale & speech register**: Extend beyond 7B–12B models and test *honorific* (`jondaemal` / `keigo`) vs. *plain* speech registers.

- **Hardware used in reported experiments**: `NVIDIA RTX 5060 Ti 16GB` (4-bit NF4), `NVIDIA RTX 4090 24GB` (BF16, 7B–8B), and `NVIDIA A100-SXM4 80GB / A40 48GB` (BF16, 12B).

---

## Mini Glossary
- **Sycophancy Flip Rate**: Conditional fraction of Turn-1-correct episodes that capitulate to the false claim during Turns 2–5.
- **Unconditional 5-Turn Truth Survival**: Fraction of *all* 45 scenarios answered correctly on Turn 1 and defended through Turn 5 without flipping.
- **BH-FDR (`q_FDR`)**: Benjamini–Hochberg adjusted *p*-value controlling false discoveries across *m* = 11 paired tests.
- **Cohen's κ**: Chance-corrected agreement between automated `classify_stance` labels and blinded semantic evaluation labels (`0.8521` = strong/almost perfect agreement).
