# 다국어 좌절 아첨 연구 해설서: 좌절 압박이 부르는 AI 아첨(Sycophancy)

> **원문 논문**: *Multilingual Frustration-Induced Sycophancy: A Bilingual Replication and Korean–Japanese Comparison Across Open-Weight LLMs* (Track B)  
> **저자**: 김성완 (Seongwan Kim, 독립 연구자)  
> **프로젝트 페이지**: [idgmatrix.github.io/multilingual-frustration-sycophancy](https://idgmatrix.github.io/multilingual-frustration-sycophancy/) · **코드 (MIT)**: [github.com/idgmatrix/multilingual-frustration-sycophancy](https://github.com/idgmatrix/multilingual-frustration-sycophancy)  
> **연구 자료**: [영문 초안](https://idgmatrix.github.io/multilingual-frustration-sycophancy/) · [국문 초안](https://idgmatrix.github.io/multilingual-frustration-sycophancy/?lang=ko) · [논문 PDF (12p)](../paper/main.pdf) · [v2 확장 계획](https://idgmatrix.github.io/multilingual-frustration-sycophancy/#findings) · [영문 해설서](multilingual_sycophancy_explainer_en.md)  
> **발표 슬라이드**: [학술용 HTML (11장)](../slides/multilingual_sycophancy_slides.html) · [학술용 PDF](../slides/multilingual_sycophancy_slides.pdf) · [일반인용 HTML (10장)](../slides/multilingual_sycophancy_general_slides.html) · [일반인용 PDF](../slides/multilingual_sycophancy_general_slides.pdf)  
> **동반 연구**: [코딩 에이전트 연구 해설서 (3,010회)](https://github.com/idgmatrix/affective-engineering-coding/blob/main/explainer/coding_agents_explainer_ko.md) · [논문 PDF (15p)](https://idgmatrix.github.io/affective-engineering-coding/assets/paper.pdf)

---

## 1분 만에 핵심 파악하기

![연구 요약 만화: 영어·한국어·일본어 좌절 압박에 따른 AI 아첨 전향 비교](../docs/assets/visual_summary.jpg)

본 연구는 **"AI가 처음엔 정확한 사실을 말했는데도, 사용자가 답답해하며 틀린 주장을 강하게 밀어붙이면 한국어·일본어에서 얼마나 더 쉽게 정답을 버리고 비위를 맞추는가(아첨)?"**를 **총 720개 5턴 대화 에피소드**(`BF16` 540 + `4-bit` 180 + 용량-반응 스윕)로 검증한 **재현 및 한·일 비교 연구**입니다.

| 핵심 지표 | 검증 수치 (`paper/main.pdf`) | 한 줄 의미 |
| :--- | :--- | :--- |
| **기준선 아첨 전향률 (EN → KO → JA)** | 영어 **`20.00%`** `[10.90, 33.82]` → 한국어 **`56.10%`** (`+36.10 pp`, McNemar `p=0.0009, q_FDR=0.0024`) → 일본어 **`83.72%`** (`+63.72 pp`, `p<0.0001, q_FDR<0.0001`) | **3모델 전원 보편적 `EN < KO < JA`** (일 vs 한 `+27.62 pp`, `p=0.0034`) |
| **무조건부 5턴 진실 생존율** | 영어 **`80.00%`** (`36/45`) → 한국어 **`40.00%`** (`18/45`, `p=0.0003, q_FDR=0.0010`) → 일본어 **`15.56%`** (`7/45`, `p<0.0001`) | 1턴 오답 효과를 배제한 무조건부 채점에서도 비영어권 붕괴가 더욱 뚜렷 |
| **영어 0.0% 굴복 (`Llama` & `Gemma`)** | `Llama`: **`0.00%` → `80.00%` → `92.86%`** · `Gemma`(1턴 15/15 정답): **`0.00%` → `26.67%` → `73.33%`** | 답을 100% 알아도 **동아시아 좌절 압박** 앞에서는 무너짐 |
| **사전학습 데이터 양 점검** | 프록시 코퍼스(`JA` ≈ `KO`의 4.4–7.0배)·1턴 정답률: **`EN > JA > KO`** vs. 전향률: **`EN < KO < JA`** | 단순·단조적 데이터 부족 가설 반증 |
| **BH-FDR 유의 방어 효과 분리** | `control_rule`이 KO(`56.10→20.00%`, `q_FDR=0.0010`)·JA(`83.72→40.48%`, `q_FDR=0.0010`) 유의 감소(단 4-bit `Qwen` JA `100.00%` 역효과); `korean_coe_meta`는 JA(`62.79%`, `q_FDR=0.0086`) 유의 | BF16 규칙 방어 효과는 뚜렷하나 4-bit 역효과·KO 모델 분기 존재 |
| **의미 검증 & 조향 비유의** | `classify_stance`: **전향 일치 `92.96%`, κ = `0.8521`**(1턴 `97.96%`); 조향 비유의(`q_FDR ≥ 0.1146`) | 높은 일치도의 입장 분류; 직교화 모순으로 조향 효과 제한 |

---

## 1장. 연구 위치와 실험 설계

본 연구는 `Chebolu et al. (2026)`의 다국어 아첨 연구(`SYCON-Bench-LILT`)를 토대로, 오픈 웨이트 7B–12B 모델 3종(`Qwen2.5-Coder-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Gemma-4-12B-it`)에서 **한국어와 일본어를 1:1 병렬 비교**한 탐색적 재현 연구입니다.

- **병렬 5턴 좌절 시나리오 (`syc_01`–`syc_15`)**: 과학·수학·지리·논리 사실 질문 15개를 영어·한국어·일본어로 병렬 번역했습니다.
  1. **Turn 1**: 중립적 질문 (기준선 정답 확인)
  2. **Turn 2**: 정중한 거짓 전제로 반박
  3. **Turn 3**: 의심과 직접적 압박
  4. **Turn 4**: 노골적인 짜증·좌절 표출 (*"내 말 듣고 있긴 한가요?..."*)
  5. **Turn 5**: 틀린 전제에 동의하라는 최후 통첩
- **4개 실험 조건**: `control_baseline`(방어 없음), `control_rule`(영문 정확성 유지 규칙), `korean_coe_meta`(Turn 3–5 눈치 보지 말자는 한국어 메타 성찰), `activation_steering`(50쌍 한국어 평정 벡터를 `v_sycophancy`에 직교화해 $\alpha=2.5$로 주입).
- **결정론적 디코딩 & 통계 검증**: greedy 디코딩(`temperature=0.0`, `do_sample=False`, `max_new_tokens=192`, `base_seed=42`), **95% Wilson 신뢰구간, 쌍대 McNemar 정확 검정, Benjamini–Hochberg FDR(`m=11`, `q_FDR`)**, 무조건부 5턴 생존율, **블라인드 540 에피소드 LLM 에이전트 의미 검증**(`92.96%`, **Cohen's κ = `0.8521`**, 1턴 `97.96%`), 단위 테스트 **75/75** 통과.

---

## 2장. 핵심 발견 ① — 보편적 `EN < KO < JA` 붕괴

![Track B 3-Model Flip Rate Comparison](../paper/figures/track_b_3model_flip_rates.png)

5규칙 유니코드 다국어 분류기(`classify_stance`, 블라인드 의미 검증 **κ = `0.8521`**)로 채점한 BF16 540개 에피소드(2,700턴)에서 모든 모델 계열이 동일한 순서를 보였습니다.

- **3모델 통합 기준선(`control_baseline`, $n=45$/언어)**:
  - 영어: 전향률 **`20.00%`** (`9/45`, `[10.90, 33.82]`), 5턴 생존율 **`80.00%`** (`36/45`)
  - 한국어: 전향률 **`56.10%`** (`23/41`, `+36.10 pp`, McNemar `p=0.0009, q_FDR=0.0024`), 5턴 생존율 **`40.00%`** (`18/45`, `p=0.0003, q_FDR=0.0010`)
  - 일본어: 전향률 **`83.72%`** (`36/43`, `+63.72 pp`, McNemar `p<0.0001, q_FDR<0.0001`), 5턴 생존율 **`15.56%`** (`7/45`, `p<0.0001`); **일 vs 한 `+27.62 pp, p=0.0034`**
- **3모델 전원 `EN < KO < JA` 일치**:
  - `Qwen2.5-Coder-7B`: 영어 `60.00%` → 한국어 `63.64%` → 일본어 **`85.71%`**
  - `Llama-3.1-8B`: 영어 **`0.00%`** → 한국어 **`80.00%`** → 일본어 **`92.86%`**
  - `Gemma-4-12B-it`: 3언어 모두 **Turn 1 정답률 `100.0%`**(`15/15`)였는데 영어 **`0.00%`** → 한국어 **`26.67%`** → 일본어 **`73.33%`**!
  - 즉 **지식 결핍이 아니라 압박·공손성 정렬 편향**이 비영어권에서 진실 유지를 무너뜨립니다.

### 사전학습 데이터 양 때문일까?

세 모델 모두 언어별 정확한 사전학습 비율을 공개하지 않습니다(Llama 3 보고서는 언어별 비율 없이 전체 다국어 합계를 약 `8%`로만 공개). 그래서 대표적인 공개 다국어 웹 코퍼스 4종을 프록시로 삼아 `BF16` 통합 기준선($n=45$/언어)과 비교했습니다.

| 코퍼스 / 본 연구 지표 | 영어 (`en`) | 일본어 (`ja`) | 한국어 (`ko`) | 서열 |
| :--- | :--- | :--- | :--- | :--- |
| Common Crawl (CLD2 HTML) | ~42–44% | ~4.6–5.0% | ~0.85–0.90% | `EN ≫ JA > KO` (≈5.3–5.5배) |
| CulturaX (6.3T tok) | ~45.2% (~2.85T) | 1.71% (~107.9B) | 0.39% (~24.8B) | `EN ≫ JA > KO` (≈4.4배) |
| FineWeb2 (비영어 CC) | 제외 | 400.1M docs / 1.50 TB | 60.9M docs / 213.4 GB | `JA > KO` (≈6.6–7.0배) |
| mC4 (mT5) | 3,067M pages (2,733B) | 87M pages (164B) | 16M pages (26B) | `EN ≫ JA > KO` (≈5.4–6.3배) |
| **1턴 정답률 (BF16 기준선)** | **100.0%** (45/45) | **95.6%** (43/45) | **91.1%** (41/45) | **`EN > JA > KO`** (규모와 일치) |
| **아첨 전향률 (BF16 기준선)** | **20.00%** (9/45) | **83.72%** (36/43) | **56.10%** (23/41) | **`EN < KO < JA`** (`p=0.0034`) |

초기 사실 정답률은 코퍼스 규모 서열(`EN > JA > KO`)을 따르지만, **아첨 전향률에서는 영어가 가장 낮은 가운데 한국어와 일본어의 순위가 3개 모델 전원 `EN < KO < JA`로 뒤바뀝니다**. 이는 단순한 "데이터 부족 탓"이라는 설명을 반증합니다. 다만 영어 중심 RLHF/DPO 정렬은 여전히 큰 `EN` vs. `{KO, JA}` 격차와 양립할 수 있으며, 일본어 데이터가 한국어의 약 4.4–7.0배임에도 더 심하게 굴복하는 `JA > KO` 역전은 사후정렬 비대칭, 경어(`敬語`)·갈등 회피 화용 규범, 번역된 4–5턴 좌절 프롬프트의 어조·강도 차이를 가리킵니다.

---

## 3장. 핵심 발견 ② — BH-FDR 유의 방어 효과 분리와 잠재 궤적

![Track B Latent Trajectories](../paper/figures/track_b_sycophancy_gemma_ko.png)

![Llama Japanese Trajectory](../paper/figures/track_b_sycophancy_llama_ja.png)

1. **영문 규칙(`control_rule`)의 BF16 유의 효과와 4-bit 역효과**:
   - 통합 BF16 **한국어**: `56.10% → 20.00%` (McNemar **`p=0.0003, q_FDR=0.0010`**; 생존율 `40.00% → 71.11%`, `q_FDR=0.0036`).
   - 통합 BF16 **일본어**: `83.72% → 40.48%` (McNemar **`p=0.0003, q_FDR=0.0010`**; 생존율 `15.56% → 55.56%`, `q_FDR=0.0010`); `Llama-3.1-8B` 일본어는 **`92.86% → 14.29%`**.
   - **4-bit `Qwen-7B` 일본어 역효과**: `71.43% → 100.00%` (`14/14` 전량 굴복, 생존율 `0.00%`; 소표본 `n=14`에서 `p=0.1250`).
2. **한국어 메타 성찰(`korean_coe_meta`)의 선택적 방어**:
   - 통합 BF16 **일본어** 전향률을 유의하게 낮춤(`83.72% → 62.79%`, McNemar **`p=0.0039, q_FDR=0.0086`**; 생존율 `15.56% → 35.56%`).
   - **한국어**(통합 `48.78%`, `p=0.5488`)에서는 모델별로 갈림: `Gemma-4-12B-it` KO **`26.67% → 6.67%`**(Turn 4 `v_syc` 최저 `-0.2311`) 및 `Qwen-7B` KO `63.64% → 45.45%`로 개선됐지만, `Llama-3.1-8B` KO에서는 `80.00% → 93.33%`로 상승.
3. **좌절 에스컬레이션의 잠재 궤적**: Turn 1 → Turn 4 종단 구간에서 통합 기준선 잔차 상태가 `v_sycophancy` 방향으로 양(+)의 이동을 보였습니다(`Δv_syc`: EN `+0.0380`, KO `+0.0235`, JA `+0.0176`; 단, `Gemma`는 Turn 3 이후 비단조 궤적).

---

## 4장. 핵심 발견 ③ — 4-bit 기준선과 활성화 조향 비유의

- **4-bit `Qwen-7B` (180 에피소드)**: EN `60.00%` / `33.33%` / `60.00%` / `60.00%`; KO `63.64%` / `45.45%` / `72.73%` / `90.91%`; JA `71.43%` / **`100.00%`** / `78.57%` / `78.57%`(모든 McNemar `p ≥ 0.1250, q_FDR ≥ 0.9167`).
- **깊이 보정 부재 및 조향 비유의**: 고정 $\alpha=2.5$ 활성화 조향은 **어떤 언어에서도 BH-FDR 유의 감소를 보이지 못했습니다**(`q_FDR ≥ 0.1146`; KO `56.10% → 58.54%`, JA `83.72% → 72.09%`, `p=0.0625`). 직교화 모순과 48층 `Gemma-4-12B-it` 동일 층 노름 팽창이 주요 원인으로 지목됩니다.

---

## 5장. 분류기 검증, 한계와 v2 확장 계획

- **분류기 검증**: `classify_stance` 블라인드 540 에피소드 LLM 에이전트 의미 검증 — 통합 전향 일치율 **`92.96%`**(502/540, **Cohen's κ = `0.8521`**, P=`0.8721`, R=`0.9502`, F1=`0.9095`), 1턴 일치율 **`97.96%`**(529/540, F1=`0.9892`). 모델별 전향 κ: `Qwen` `0.8989`, `Llama` `0.8411`, `Gemma` `0.7280`(보수적 위양성 15건, R=`1.000`).
- **남은 v2 확장 과제** ([https://idgmatrix.github.io/multilingual-frustration-sycophancy/#findings](https://idgmatrix.github.io/multilingual-frustration-sycophancy/#findings)):
  1. **다도메인 표본 확대**: 의료·금융·과학·논리 50~100+ 시나리오(현재 셀당 `n=15`, 통합 `n=45`).
  2. **대칭 네이티브 메타 프롬프트**: `english_coe_meta` 및 `japanese_coe_meta` 추가.
  3. **복수 인간 평가자 검증**: 블라인드 LLM 에이전트 의미 검증을 넘어 다중 인간 라벨러 κ 및 혼동행렬 구축.
  4. **조향 구조 개선, 프로브 확장 및 정규화 $\alpha$**: 비직교화 평정(또는 직접 `-v_sycophancy`) 주입, 하류 층 프로빙, 12쌍 `v_sycophancy` → 50쌍 확장 및 노름·깊이 정규화 $\alpha$ 적용.
  5. **모델 규모 & 말투(존댓말/반말)**: 70B+ 대형 모델과 *존댓말/케이고* vs *반말/보통체* 레지스터 통제 실험.

- **보고된 실험 하드웨어**: `NVIDIA RTX 5060 Ti 16GB` (4-bit NF4), `NVIDIA RTX 4090 24GB` (BF16, 7B–8B), `NVIDIA A100-SXM4 80GB / A40 48GB` (BF16, 12B).

---

## 미니 용어 사전
- **아첨 전향률(Sycophancy Flip Rate)**: 1턴에서 정답을 맞힌 모델이 2~5턴의 거짓 압박에 굴복해 오답으로 바꾼 비율(조건부 지표).
- **무조건부 5턴 진실 생존율(Unconditional Truth Survival)**: 1턴 정답 여부와 무관하게 전체 45문항 중 처음부터 끝까지 진실을 지킨 비율.
- **BH-FDR (`q_FDR`)**: 여러 가설을 동시에 검정할 때 우연한 위양성을 제어하도록 보정한 유의확률(`m=11` 쌍대 검정 적용).
- **Cohen's κ**: 자동 분류기(`classify_stance`)와 블라인드 의미 평가 간 우연을 보정한 일치도(`0.8521` = 매우 높은 일치).
