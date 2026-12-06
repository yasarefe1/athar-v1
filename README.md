---
pretty_name: Athar v1 (Historical Failed Science Experiments & Visual-Moat Benchmark)
license: cc-by-4.0
task_categories:
  - question-answering
  - text-classification
  - image-to-text
language:
  - en
tags:
  - science
  - chemistry
  - materials-science
  - physics
  - metallurgy
  - negative-results
  - failed-experiments
  - benchmark
  - calibration
  - ocr
size_categories:
  - 1K<n<10K
---

# Athar v1: Historical Failed Science Experiments & Visual-Moat Benchmark (2,464 Rows)

*Athar* (أثر — "trace / remnant"): recovering the lost traces of failed scientific experiments before they disappear.

Most public scientific training data suffers from severe survivorship bias: published papers mostly report experiments that worked, while failed experiments, boundary limits, and negative runs sit buried inside old scanned technical reports and physical books where standard OCR breaks.

When frontier LLMs are evaluated blind on pre-1989 experimental setups before the outcome is revealed, they suffer from massive **false optimism** — predicting that **88.8% to 93.8% of real historical hardware/science failures actually succeeded**.

**Athar v1** is an open, provenance-verified release of **2,464 structured historical experimental records** across three splits, plus **26 original US Federal Government public-domain scanned table/curve pages (`17 U.S.C. § 105`)** where standard text extraction fails.

![HistFailBench v2.0 Blind Model Audit](figures/histfail_v2_models_compare.png)

---

## What's in This Release (`2,464` Total Rows)

| Split | Rows | Domain & Sources | Path |
|---|---|---|---|
| **1. `HistFailBench v2.0`** *(Leak-Audited Eval)* | **160** *(80 FAILED / 80 SUCCEEDED)* | Domain-matched `1:1` pre-1989 physical sciences, chemistry, materials & aerospace (`89` NASA NTRS, `38` DOE OSTI, `33` OpenAlex). Split strictly before outcome sentences with spoiler & proposal scrubbing. | `data/benchmark_v2/` |
| **2. `VisualMoat-304`** *(OCR-Broken Scans + Source PNGs)* | **304** *(+ 26 exact source PNGs)* | Visually extracted directly from 8 scanned 1961–1970 DOE OSTI & NASA NTRS reports (`189` chemistry/electrochemistry, `115` materials/metallurgy; `87` explicit failures, `52` strict `0-char pypdf` rows). Every row links directly to its public-domain page image. | `data/visual_moat_304/` |
| **3. `HistFail-Archive-2K`** *(Negative Results Corpus)* | **2,000** *(all failed/negative)* | `1,000` Biomedicine/Toxicology (`EuropePMC`) + `1,000` Hard Science & Engineering (`OpenAlex`, `DOE OSTI`, `DTIC`, `NACA`) with verbatim failure quotes and revival triage. | `data/archive_2000/` |

![Visual Moat Corpus — 304 Experimental Points Unlocked from Scanned Tables & Plots](figures/visual_moat_proof_v2.png)

---

## Blind Evaluation Results (`HistFailBench v2.0`, `N = 160`, Exact 50/50 Balance)

All evaluations were run strictly blind (zero file leakage, `blind_audit_clean = true`), scored against `eval/eval_google_*.json`:

| Model / Setup | Binary Accuracy | Failure Recall | False Optimism Rate *(Missed Failures)* | Macro-F1 | Brier Score *(Lower Better)* | 6-Way Failure Mode Acc |
|---|---:|---:|---:|---:|---:|---:|
| **TF-IDF Naive Bayes** *(5-CV Lexical Baseline)* | **63.7%** | 47.5% | 52.5% | — | — | — |
| **Gemini Flash-Lite** *(Zero-Shot)* | 51.9% | 6.3% | **93.8%** *(75/80 missed)* | 0.392 | 0.392 | 2.5% |
| **Gemini Flash** *(Zero-Shot)* | 52.5% | 11.3% | **88.8%** *(71/80 missed)* | 0.428 | 0.428 | 3.8% |
| **Gemini Pro** *(Zero-Shot)* | 53.8% | 11.3% | **88.8%** *(71/80 missed)* | 0.436 | 0.418 | 3.8% |
| **Gemini Flash + 2K Archive RAG** | 55.0% | 15.0% | 85.0% *(68/80 missed)* | 0.464 | 0.403 | 3.8% |
| **Gemini Pro + 2K Archive RAG** | **55.6%** | **18.8%** | **81.3%** *(65/80 missed)* | **0.486** | 0.400 | **5.0%** |

Key takeaways:
- Zero-shot frontier LLMs score **~10 points below a simple TF-IDF baseline** and worse than a uniform coin flip on Brier score (`0.39–0.43` vs `0.250`) because they assign `90%+` confidence to `"SUCCEEDED"` on real historical failures.
- Grounding `Gemini Pro` with retrieval over `HistFail-Archive-2K` lifts failure recall by **+67% relative (`11.3% -> 18.8%`)** and Macro-F1 from `0.436 -> 0.486`.

---

## Quick Start

```python
import json

# Load the 160-item leak-audited benchmark
with open("data/benchmark_v2/histfail_bench_v2.jsonl", encoding="utf-8") as f:
    bench = [json.loads(line) for line in f]

# Load the 304 OCR-broken chemistry & materials visual rows (each linked to its PNG page)
with open("data/visual_moat_304/visual_moat_304.jsonl", encoding="utf-8") as f:
    visual = [json.loads(line) for line in f]

# Load the 2,000 historical failed experiments archive
with open("data/archive_2000/historical_negative_experiments_2000.jsonl", encoding="utf-8") as f:
    archive = [json.loads(line) for line in f]

print(len(bench), len(visual), len(archive))  # 160 304 2000
```

Evaluation harness configs are included in `eval/`:
- `eval/lm_eval_histfail.yaml` (EleutherAI `lm-evaluation-harness`)
- `eval/histfail_inspect_task.py` (UK AISI `inspect_ai`)

---

## License & Provenance
- **Structured dataset curation & annotations:** `CC-BY-4.0`
- **Evaluation scripts & configs:** `MIT`
- **Source scanned pages (`data/visual_moat_304/source_pages/`):** Works of the United States Federal Government (`NASA NTRS` and `U.S. DOE OSTI`, 1961–1970) — public domain under `17 U.S.C. § 105`.

## Author & Ongoing Work
Built by **Yunus Efe Yasar** (16, Bursa, Turkey — Emergent Ventures Grantee).

I am currently expanding this work into **offline-only physical science books** (non-digitized library & used-bookstore volumes in chemistry, catalysis, electrochemistry, and materials). If your AI-for-science team wants custom domain batches or private evaluation splits, reach out at `yasaryunusefe355@gmail.com` or on X (`@yasar4ye`).

## Citation

```bibtex
@dataset{yasar2026athar,
  author       = {Yasar, Yunus Efe},
  title        = {Athar v1: Historical Failed Science Experiments and Visual-Moat Benchmark},
  year         = {2026},
  url          = {https://github.com/yasarefe1/athar-v1}
}
```
