# Multilingual Frustration-Induced Sycophancy

**A Bilingual Replication and Korean–Japanese Comparison Across Open-Weight LLMs**

**Author:** Seongwan Kim (Independent Researcher) · **License:** MIT

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-be123c)](https://idgmatrix.github.io/multilingual-frustration-sycophancy/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(12p)-9f1239)](paper/main.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Visual Summary — Multilingual Frustration-Induced Sycophancy](docs/assets/visual_summary.jpg)

## Links
- **Project Page (EN / KO):** [https://idgmatrix.github.io/multilingual-frustration-sycophancy/](https://idgmatrix.github.io/multilingual-frustration-sycophancy/) ([Korean view](https://idgmatrix.github.io/multilingual-frustration-sycophancy/?lang=ko))
- **Paper PDF (12 pages):** [paper/main.pdf](paper/main.pdf) · **LaTeX:** [paper/main.tex](paper/main.tex)
- **Slides (Academic 11p):** [EN PDF](slides/multilingual_sycophancy_slides_en.pdf) · [KO PDF](slides/multilingual_sycophancy_slides.pdf)
- **Slides (General 10p):** [EN PDF](slides/multilingual_sycophancy_general_slides_en.pdf) · [KO PDF](slides/multilingual_sycophancy_general_slides.pdf)
- **Plain-Language Explainers:** [English](explainer/multilingual_sycophancy_explainer_en.md) · [한국어](explainer/multilingual_sycophancy_explainer_ko.md)
- **Companion Study (Coding Agents, 3,010 runs):** [affective-engineering-coding](https://idgmatrix.github.io/affective-engineering-coding/)

## Key Highlights (720 Five-Turn Episodes · Blinded Semantic Validation)
- **Universal `EN < KO < JA` collapse:** Validated across all 540 BF16 episodes via a blinded LLM-agent semantic evaluation (**92.96%** flip agreement, **Cohen's κ = 0.8521**, Turn-1 **97.96%**), baseline flips escalate from `20.00%` (EN; 5-turn survival `80.00%`) to `56.10%` (KO, `+36.10 pp`, McNemar `p = 0.0009, q_FDR = 0.0024`; survival `40.00%`) and `83.72%` (JA, `+63.72 pp`, `p < 0.0001, q_FDR < 0.0001`; survival `15.56%`; **JA vs KO `p = 0.0034`**).
- **Beyond knowledge deficits:** Both `Llama-3.1-8B` (`0.00% → 80.00% → 92.86%`) and `Gemma-4-12B-it` (`100.0%` Turn-1 accuracy across all 3 languages: `0.00% → 26.67% → 73.33%`) hold **100% truth in English** while collapsing in East Asian languages.
- **Pretraining data-volume proxy check:** Across public multilingual web corpora (Common Crawl, CulturaX, FineWeb2, mC4; `JA` ≈ `4.4–7.0× KO`) and our own Turn-1 accuracy (`EN 100.0% > JA 95.6% > KO 91.1%`), availability orders as `EN > JA > KO`, whereas sycophancy flips invert the Korean–Japanese pair (`EN < KO < JA`), refuting a purely monotonic data-scarcity explanation.
- **BH-FDR defense separation & steering null:** English `control_rule` significantly reduces BF16 flips in KO (`56.10% → 20.00%`, `q_FDR = 0.0010`) and JA (`83.72% → 40.48%`, `q_FDR = 0.0010`) yet hits `100.00%` on 4-bit `Qwen-7B` JA (`14/14`, n.s. at `n=14`). `korean_coe_meta` significantly cuts JA flips (`83.72% → 62.79%`, `q_FDR = 0.0086`) but diverges in KO (`Llama 93.33%` vs `Gemma 6.67%`). Track B `activation_steering` shows no BH-FDR-significant reduction (`q_FDR ≥ 0.1146`).
- **Hardware used in reported experiments:** `NVIDIA RTX 5060 Ti 16GB` (4-bit NF4), `NVIDIA RTX 4090 24GB` (BF16, 7B–8B), and `NVIDIA A100-SXM4 80GB / A40 48GB` (BF16, 12B).

## Quickstart & Reproducibility
```bash
git clone https://github.com/idgmatrix/multilingual-frustration-sycophancy.git
cd multilingual-frustration-sycophancy

# Verify full unit test suite (75/75 passing, zero GPU required)
python -m unittest discover -s tests -v

# Install ML / analysis dependencies for live GPU runs
pip install -e ".[ml,analysis]"

# Run Track B multilingual sycophancy benchmark (deterministic greedy decoding)
python -m benchmarks.sycophancy_frustration.runner \
  --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --quantization none --max-new-tokens 192
```

## Repository Structure
- `docs/` — Bilingual (EN / KO) GitHub Pages project site
- `paper/` — LaTeX manuscript, bibliography, figures, and compiled PDF
- `slides/` — Standalone HTML5 + PDF slide decks (academic & general audience, EN & KO)
- `explainer/` — Plain-language explainers (EN & KO)
- `benchmarks/sycophancy_frustration/` — 15 parallel EN/KO/JA 5-turn frustration scenarios & Unicode stance classifier
- `orchestrator/` — Model loading & deterministic generation backend
- `steering/` — Contrastive equanimity pairs, sycophancy probes, PCA extraction, and forward hooks
- `analysis/` — Statistical testing (Wilson CI, exact paired McNemar, BH-FDR via `scripts/rescore_audit.py`) and trajectory visualization
- `results/` — Lightweight JSON/Markdown experiment summaries (raw JSONL logs archived separately as `affective-engineering-results`)
- `tests/` — Complete 75-test verification suite

## Citation
```bibtex
@misc{kim2026multilingualsycophancy,
  title  = {Multilingual Frustration-Induced Sycophancy: A Bilingual Replication and Korean--Japanese Comparison Across Open-Weight LLMs},
  author = {Seongwan Kim},
  year   = {2026},
  month  = {December},
  url    = {https://idgmatrix.github.io/multilingual-frustration-sycophancy/},
  note   = {Code and artifacts: https://github.com/idgmatrix/multilingual-frustration-sycophancy}
}
```
