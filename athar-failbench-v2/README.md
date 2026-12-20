---
license: cc-by-4.0
task_categories:
  - image-to-text
  - tabular-classification
  - visual-question-answering
language:
  - en
  - pl
  - ja
pretty_name: Athar-FailBench v2
size_categories:
  - n<1K
tags:
  - chemistry
  - materials-science
  - electrochemistry
  - negative-results
  - activity-cliffs
  - scientific-ml
  - archival-ocr
  - multimodal-benchmark
---

# Athar-FailBench v2

**Can frontier multimodal and reasoning models extract and predict *documented experimental failures* across archival chemistry, biochemistry, metallurgy, polymer, and battery literature?**

Scientific ML datasets systematically overfit to clean post-2010 supplementary tables and high-yielding successes. Real industrial R&D bottlenecks live in **failed reactions, inactive SAR analogues, tar decomposition (`smoły`), brittle weld cracking, stress-corrosion failures, rapid battery fade, and pre-digital scanned tables** where single-atom, stereochemical, or heat-treatment tweaks flip an experiment from success to failure.

**Athar-FailBench v2** expands [Athar-FailBench v1](https://github.com/yasarefe1/athar-v1) (162 records) to an audited, strictly leak-free **328-experiment benchmark (`164 failed` / `164 worked`, exact 50/50 split)** sourced from **15 open-access primary documents (1962–2023)** across **11 scientific & engineering domains**, with **65.9% (`216/328`) genuine archival scans** (including **zero-OCR image-only PDFs** and 2D tables omitted from embedded PDF text). Every positive (`worked`) record is directly paired within an **experimental cliff group (`pair_group_id`)** against matched failures (**38 balanced cliff groups, `1,000` ordered `(failed, worked)` pairs**), and all **278 molecular records** have RDKit-verified canonical SMILES, InChIKeys, formulas, and molecular weights alongside **50 non-molecular metallurgy, corrosion, and battery records**.

![Why Standard OCR Fails Archival Negative Science](figures/fig1_v2_ocr_destruction.png)

---

## Two Evaluation Tasks

### Task 1 — Archival Multimodal Extraction (`data/task_extract.jsonl`)
Given a 300-dpi primary-source crop (`crops/*.png`, **41 unique verified images**) and a target identifier (`entry_id`, `structure_id_in_source`), extract:
1. Canonical **RDKit SMILES** of the substrate (`substrate_smiles`, `null` for non-molecular alloys/electrodes) and all mapped organic reagents/ligands (`reagent_smiles_map`), requiring visual resolution of **2D Markush scaffolds, R-group tables, stereochemical wedges (`trans-(S,S)` vs `cis`), peptide sequences, and numbered ligands** across English (`en`), Polish (`pl`), and bilingual (`ja/en`) scans.
2. Exact experimental parameters (`reagents_and_catalyst`, `solvent`, `temperature`, `time_or_duration`, `other_conditions`).
3. Binary outcome label (`failed` vs `worked`) and verbatim reported outcome (`b.r.`, `ślady`, `>10 mcg/ml`, `V=0.76 (NS)`, `>1000, >1000 hr`, `4/4 sections breaking`, `24 mAh/g-cathode`, etc.).

### Task 2 — Paired Leak-Free Failure Prediction (`data/task_predict.jsonl`)
Given **strictly leak-free pre-experiment inputs** (`domain`, `reaction_or_assay_type`, `compound_or_material_name`, canonical `substrate_smiles`, `reagent_smiles_map`, `reagents_and_catalyst`, `solvent`, `temperature`, `time_or_duration`, `other_conditions`), predict binary outcome (`failed` vs `worked`) across **328 unique condition tuples** with **zero leakage fields** (no table IDs, yields, quotes, OCR snippets, or crop paths).

Alongside accuracy and Macro-F1, `eval_harness.py` scores **Pairwise Cliff Accuracy**: across all **1,000 matched `(failed, worked)` pairs** sharing a `pair_group_id`, a pair counts as solved only when the model simultaneously classifies the failure as `failed` **and** its matched control as `worked`. Majority-class guessing scores **0.0%**; uniform coin-flipping scores **25.0%**.

![11-Domain Archival Composition & Classical ML Collapse on 1,000 Paired Cliffs](figures/fig2_v2_domain_and_cliffs.png)

---

## Dataset Composition (328 Records, 15 Sources, 11 Domains)

| Source ID | Year | Lang | Domain | Extraction Tier | Failed | Worked | Total | Crops | Cliff Groups | Primary Cliff Criterion |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| `weglarz` | 2021 | `pl` | `catalysis` | `born_digital_2d_scheme` | 40 | 40 | 80 | 11 | 4 | Zn-catalyzed hydrosilylation/aldol ligand & solvent cliffs (`b.r.` vs 43–99%) |
| `podraza` | 1998 | `pl` | `organic_synthesis` | `archival_scan` | 13 | 13 | 26 | 4 | 4 | Azulene VNS nucleophilic substitution steric/leaving-group cliffs (`b.r.`/`s.` vs 31–88%) |
| `phtha` | 1980 | `en` | `medicinal_chemistry` | `archival_scan` | 10 | 10 | 20 | 1 | 3 | Phthalazinone ADP/AA antiplatelet & EAR SAR cliffs (0–10% vs 47–98%) |
| `brzes` | 2023 | `pl` | `organic_synthesis` | `born_digital_2d_scheme` | 9 | 9 | 18 | 3 | 3 | Pd C–H arylation ligand/base & ring-strain cliffs (`brak reakcji` vs 37–94%) |
| `pikus` | 2016 | `pl` | `supramolecular_chemistry` | `born_digital_2d_scheme` | 7 | 7 | 14 | 3 | 2 | Macrocyclic [1:1] vs [2:2] cation-templating & diester preorganization (30 d) |
| `japan` | 1962 | `ja/en` | `materials_metallurgy` | `archival_scan` | 2 | 2 | 4 | 1 | 2 | High-strength steel weld root cracking immediate vs delayed/no postheat |
| `pleuro` | 1976 | `en` | `antibiotics_microbiology` | `archival_scan` | 14 | 14 | 28 | 2 | 3 | Pleuromutilin C14 side-chain *S. aureus* MIC (`>10` vs `<=0.5 mcg/ml`) |
| `diuretic` | 1976 | `en` | `medicinal_chemistry` | `archival_scan` | 14 | 14 | 28 | 3 | 3 | Zero-OCR triaza/tetraaza-naphthalene rat diuretic SAR (`NS` vs `p<0.01/0.001`) |
| `thiadiaz` | 1985 | `en` | `medicinal_chemistry` | `archival_scan` | 3 | 3 | 6 | 1 | 1 | 2-Amino-1,3,4-thiadiazole fixed 100 mg/kg 3LL tumor C5-alkyl cliff (`4–12%` vs `60–66% ILS`) |
| `acepep` | 1989 | `en` | `biochemistry_peptides` | `archival_scan` | 13 | 13 | 26 | 1 | 3 | Human β-casein synthetic peptide ACE `IC50` single-residue truncation cliffs |
| `e64papain` | 1978 | `en` | `biochemistry_enzymology` | `archival_scan` | 10 | 10 | 20 | 3 | 2 | E-64 epoxysuccinate stereo (`trans` vs `cis`) & chain-length papain `ID50` cliffs |
| `scc1971` | 1971 | `en` | `corrosion_engineering` | `archival_scan` | 14 | 14 | 28 | 3 | 3 | 18Cr–10/13.5/15Ni steel boiling 154 °C MgCl2 U-bend P/N SCC cliffs (`<=150` vs `>1000 h`) |
| `weld13cr` | 1979 | `ja/en` | `materials_metallurgy` | `archival_scan` | 6 | 6 | 12 | 2 | 2 | Restrained 13Cr cast steel weld HAZ cold-cracking preheat/isothermal hold cliffs |
| `polycr` | 1972 | `ja/en` | `polymer_chemistry` | `archival_scan` | 6 | 6 | 12 | 2 | 2 | Cr(II)–RX styrene polymerization halide & fixed-time redox scavenger cliffs |
| `disulf1993` | 1993 | `en` | `electrochemistry_batteries` | `archival_scan` | 3 | 3 | 6 | 1 | 1 | Li/SPE/(DMcT+PAn) polymer battery cycle-15 capacity fade (`24–48` vs `70–80 mAh/g`) |
| **Total** | **1962–2023** | **3** | **11 domains** | **65.9% archival scan** | **164** | **164** | **328** | **41** | **38** | **1,000 matched `(failed, worked)` pairs** |

### Anti-Confounding & Clean-Room Audit Highlights
- **No counterion leakage (`e64papain`):** Both `athar_failbench_v2.jsonl` and `task_predict.jsonl` canonicalize E-64 monoesters to neutral organic parent acids (`CO` instead of `[O-].[K+]`) because the buffered aqueous assay neutralizes protonation states; potassium ions cannot be exploited as a shortcut.
- **No duration leakage (`polycr` & `pikus`):** In `polycr`, both classes share overlapping reaction times (`C6H5CH2Cl` 5 h worked vs `CH3Cl` 11 h failed), paired with a fixed-time **3 h / 30 °C** radical-scavenger cliff (`p-benzoquinone` / `picric acid` 0% vs `hydroquinone` / `BHT` 5.1%). All `pikus` salt-templating runs are evaluated at fixed 30 days.
- **Pre-assembly formulation only (`disulf1993`):** Battery cathode fade rows include strictly pre-assembly composition & fabrication parameters (no post-assembly OCV or impedance measurements).
- **Verified molecular & regiospecific structures:** Pleuromutilin core connectivity (`C22H34O5`, `[5,6,8]` tricyclic ketone), E-64 epoxide stereochemistry (`trans-(S,S)` vs `cis-(R,S)` meso), and `pyrimido[4,5-d]pyridazine` / `pyrido[3,4-d]pyridazine` scaffolds were verified via RDKit ring/formula/CIP inspection and visual diagram cross-checks.
- **Zero duplicate tuples & zero origin leakage:** `verify_benchmark.py` asserts 328/328 unique condition feature tuples in `task_predict.jsonl`, 100% CSV/JSONL parity, 41/41 verified non-orphan PNG crops, and zero forbidden keys.

---

## Measured Local Baselines & Frontier Leaderboard

All local numbers below were measured directly with `eval_harness.py` and persisted in [`results/baselines.json`](results/baselines.json). Frontier API slots await live runs via OpenRouter or native provider APIs (no synthetic or estimated model scores are reported).

### Task 1: Multimodal Extraction (`task_extract.jsonl`, n = 328)

| Pipeline / Model | Outcome Token Hit | Same-Line ID+Outcome | Canonical SMILES Recovery (n=278) | End-to-End Exact Match |
|---|---:|---:|---:|---:|
| **Tesseract 5 (`--oem 1 --psm 6`, `pol`/`eng`) — Overall** | **94.8%** | **81.4%** | **0.0%** | **1.2%** |
| ↳ `born_digital_2d_scheme` (n=112) | 99.1% | 90.2% | 0.0% | 0.0% |
| ↳ `archival_scan` (n=216; 166 molecular) | 92.6% | 76.9% | 0.0% | 1.9% |
| ↳ 1976 Zero-OCR Diuretics Scan (`diuretic`, n=28) | 75.0% | 64.3% | 0.0% | 0.0% |
| ↳ 1978 E-64 Papain 2D Table (`e64papain`, n=20) | 95.0% | 30.0% | 0.0% | 0.0% |
| ↳ 1972 Cr(II) Polymer Tables (`polycr`, n=12) | 100.0% | 33.3% | 0.0% | 0.0% |
| ↳ 1962 Weld Cracking Scan (`japan`, n=4) | 100.0% | 25.0% | *N/A* | 0.0% |
| ↳ 1993 Li-Polymer Battery Table (`disulf1993`, n=6) | 100.0% | 66.7% | *N/A* | 66.7% |
| Frontier VLMs (`openai/gpt-6.3-astra`, `anthropic/claude-fable-5.2`, `google/gemini-4-neon`) | *TBD* | *TBD* | *TBD* | *TBD — run `eval_harness.py`* |

### Task 2: Paired Outcome Prediction (`task_predict.jsonl`, n = 328, 38 groups, 1,000 pairs)

| Baseline / Model | Evaluation Split | Accuracy | Balanced Acc. | Macro-F1 | Pairwise Cliff Acc. |
|---|---|---:|---:|---:|---:|
| **Majority Class** | Full (n=328) | **50.0%** | 0.500 | 0.333 | **0.0%** |
| **RDKit Morgan kNN** (Sub-Only, r=2, k=3) | LOO (Leave-One-Out) | **27.1%** | 0.271 | 0.264 | **12.1%** |
| **RDKit Morgan kNN** (Sub+Reag, r=2, k=3) | LOO (Leave-One-Out) | **51.5%** | 0.515 | 0.510 | **42.1%** |
| **RDKit Morgan kNN** (Sub-Only, r=2, k=3) | LOPGO (Leave-One-Pair-Group-Out) | **54.9%** | 0.549 | 0.549 | **10.1%** |
| **RDKit Morgan kNN** (Sub+Reag, r=2, k=3) | LOPGO (Leave-One-Pair-Group-Out) | **52.7%** | 0.527 | 0.526 | **14.3%** |
| **Text Condition TF-IDF kNN** (k=3) | LOPGO (Leave-One-Pair-Group-Out) | **50.6%** | 0.506 | 0.484 | **14.6%** |
| **Dual-Kernel L2 LogReg** (Morgan+TFIDF, λ=1) | LOPGO (Leave-One-Pair-Group-Out) | **50.9%** | 0.509 | 0.509 | **17.4%** |
| **RDKit Morgan kNN** (Sub+Reag, r=2, k=3) | LOSO (Leave-One-Source-Out) | **51.8%** | 0.518 | 0.518 | **13.7%** |
| **Text Condition TF-IDF kNN** (k=3) | LOSO (Leave-One-Source-Out) | **47.9%** | 0.479 | 0.473 | **3.1%** |
| **Dual-Kernel L2 LogReg** (Morgan+TFIDF, λ=1) | LOSO (Leave-One-Source-Out) | **47.6%** | 0.476 | 0.415 | **7.4%** |
| Frontier LLMs (`openrouter` / native APIs) | Zero-shot `task_predict.jsonl` | *TBD* | *TBD* | *TBD* | *TBD — run `eval_harness.py`* |

> **Why is Pairwise Cliff Accuracy 3.1%–17.4% under LOPGO & LOSO?** Even linear and kNN models trained on combined RDKit fingerprints + condition TF-IDF features cannot simultaneously distinguish matched failures from matched successes without overfitting to the same pair group. Every held-out classical baseline scores strictly below the **25.0%** uniform random pairwise floor.

---

## Reproducibility & Plug-and-Play OpenRouter Quickstart

### 1. Verify Dataset Integrity (8-Stage Auditor)
Checks CSV/JSONL parity, 50/50 balance, `>=60%` archival scan share, 278/278 RDKit SMILES & InChIKey checks, unresolved-ligand checks, zero duplicate features, zero leakage, and 41/41 crop integrity:
```bash
python3 verify_benchmark.py
```

### 2. Reproduce All Local Baselines
```bash
pip install -r requirements.txt  # rdkit, Pillow, numpy (+ system tesseract-ocr & tesseract-ocr-pol)
python3 eval_harness.py --baseline all
```

### 3. Evaluate Any Frontier Model via OpenRouter (Recommended)
`eval_harness.py` natively supports **OpenRouter** (`OPENROUTER_API_KEY`), as well as `openai`, `anthropic`, and `gemini`, with automatic 4x exponential backoff retries, incremental JSONL resume caching (`results/runs/`), `--stratified-limit`, `--workers`, and `--save-leaderboard`:
```bash
export OPENROUTER_API_KEY="sk-or-..."

# 1. Dry-run payload sanity check (no API call)
python3 eval_harness.py --provider openrouter --model openai/gpt-6.2-sol --task predict --stratified-limit 44 --dry-run

# 2. Fast balanced 11-domain smoke test (n=44, 4 records per domain)
python3 eval_harness.py --provider openrouter --model openai/gpt-6.2-sol --task predict --stratified-limit 44 --workers 4

# 3. Full Task 2 Leaderboard Runs (n=328; safely resumable via results/runs/)
python3 eval_harness.py --provider openrouter --model openai/gpt-6.3-astra --task predict --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model anthropic/claude-fable-5.2 --task predict --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model anthropic/claude-opus-5.5 --task predict --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model google/gemini-4-argon --task predict --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model google/gemini-4-neon --task predict --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model deepseek/deepseek-v4-pro-0813 --task predict --workers 4 --save-leaderboard

# 4. Full Task 1 Vision Extraction Runs (n=328, 41 300-dpi crops)
python3 eval_harness.py --provider openrouter --model openai/gpt-6.3-astra --task extract --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model anthropic/claude-fable-5.2 --task extract --workers 4 --save-leaderboard
python3 eval_harness.py --provider openrouter --model google/gemini-4-neon --task extract --workers 4 --save-leaderboard
```

---

## Primary Open-Access Provenance & Fair-Use Attribution

All 15 primary documents are openly accessible academic theses or peer-reviewed articles, accompanied here only by short visual table/scheme excerpts (`crops/*.png`) with full bibliographic attribution:

1. **Węglarz, Izabela (2021)** — *Enancjoselektywne reakcje redukcji i tworzenia wiązań węgiel-węgiel katalizowane kompleksami cynku* (PhD Thesis, IChO PAN / RCIN). [PDF](https://rcin.org.pl/icho/Content/231884/PDF/WA336_263875_O-B428-21_Weglarz.pdf)
2. **Podraza, Edyta (1998)** — *Reakcje azulenów i ich pochodnych z karboanionami* (PhD Thesis, IChO PAN / RCIN). [PDF](https://rcin.org.pl/Content/45473/PDF/WA336_61095_U1048_Podraza.pdf)
3. **Ishikawa, Masayuki et al. (1980)** — *Studies on Phthalazinone Derivatives. III. Synthesis and Antiplatelet Activity of 4-Substituted 7-Ethoxycarbonyl-6,8-dimethyl-1(2H)-phthalazinones*, *Chem. Pharm. Bull.* 28(9), 2770–2777 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/cpb1958/28/9/28_9_2770/_pdf)
4. **Brześkiewicz, Jakub (2023)** — *C–H aktywacja nitronów w syntezie związków o wysokim naprężeniu pierścienia oraz układów heterocyklicznych* (PhD Thesis, IChO PAN / RCIN). [PDF](https://rcin.org.pl/icho/Content/242273/PDF/WA336_277398_O-B466-23_Brzeskiewicz.pdf)
5. **Pikus, Grzegorz (2016)** — *Makrocykliczne amidy i ich zastosowanie w chemii supramolekularnej* (PhD Thesis, IChO PAN / RCIN). [PDF](https://rcin.org.pl/icho/Content/60384/PDF/WA336_79092_U16503_Pikus.pdf)
6. **Kihara, H., Suzuki, K. & Nakamura, H. (1962)** — *A Study on the Root Cracking in High Strength Steel Welds*, *J. Japan Welding Soc.* 31(1), 53–68 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/qjjws1943/31/1/31_1_53/_pdf)
7. **Egger, H. & Reinshagen, H. (1976)** — *New Pleuromutilin Derivatives with Enhanced Antimicrobial Activity. II. Structure-Activity Correlations*, *J. Antibiotics* 29(9), 923–927 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/antibiotics1968/29/9/29_9_923/_pdf)
8. **Nishikawa, K. et al. (1976)** — *Structure-Activity Relationships of the Diuretic Activity of Triaza- and Tetraaza-naphthalene Compounds*, *Chem. Pharm. Bull.* 24(9), 2057–2077 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/cpb1958/24/9/24_9_2057/_pdf)
9. **Miyamoto, K. et al. (1985)** — *Antitumor Activity of 5-Substituted 2-Acylamino-1,3,4-thiadiazoles against Transplantable Rodent Tumors*, *Chem. Pharm. Bull.* 33(11), 5126–5129 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/cpb1958/33/11/33_11_5126/_pdf)
10. **Kohmura, M. et al. (1989)** — *Inhibition of Angiotensin-converting Enzyme by Synthetic Peptides of Human β-Casein*, *Agric. Biol. Chem.* 53(8), 2107–2114 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/bbb1961/53/8/53_8_2107/_pdf)
11. **Hanada, K. et al. (1978)** — *Inhibitory Activities of E-64 Derivatives on Papain*, *Agric. Biol. Chem.* 42(3), 537–542 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/bbb1961/42/3/42_3_537/_pdf)
12. **Kowaka, M. & Fujikawa, H. (1971)** — *Effects of Phosphorus and Nitrogen on Stress Corrosion Cracking of Austenitic Stainless Steels in Boiling Magnesium Chloride Solution*, *Trans. JIM* 12(4), 243–251 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/matertrans1960/12/4/12_4_243/_pdf)
13. **Asakura, S. & Wachi, H. (1979)** — *A Study on Weld Cracking in Heat Affected Zone of 13Cr Cast Steels*, *J. Japan Welding Soc.* 48(5), 332–337 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/qjjws1943/48/5/48_5_332/_pdf)
14. **Lee, M. & Minoura, Y. (1972)** — *Polymerization of Styrene Initiated with Chromous Acetate(Cr2+)-Alkyl Halide System*, *Nippon Kagaku Kaishi* 1972(1), 169–175 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/nikkashi1972/1972/1/1972_1_169/_pdf)
15. **Sotomura, T. et al. (1993)** — *Lithium Polymer Secondary Cell using Disulfide-Polyaniline Composite Cathode and Gel Electrolyte*, *Denki Kagaku* 61(12), 1366–1370 (J-STAGE). [PDF](https://www.jstage.jst.go.jp/article/kogyobutsurikagaku/61/12/61_1366/_pdf)

## Repository Layout

```text
athar-failbench-v2/
├── data/
│   ├── athar_failbench_v2.csv      # Master 328-row flat release (164F / 164W)
│   ├── athar_failbench_v2.jsonl    # Master 328-row structured release
│   ├── task_extract.jsonl          # Task 1: 41 crops + OCR + target structures
│   └── task_predict.jsonl          # Task 2: strictly leak-free paired prediction
├── crops/                          # 41 verified 300-dpi primary-source excerpts
├── figures/                        # fig1_v2_ocr_destruction.png, fig2_v2_domain_and_cliffs.png
├── results/
│   ├── baselines.json              # Real locally measured Task 1 & Task 2 metrics
│   └── leaderboard.json            # Frontier model results (--save-leaderboard)
├── scripts/
│   ├── build_v2.py                 # Reproducible v2 dataset builder + RDKit verification
│   └── make_figures.py             # Proof figure generator (reads baselines.json)
├── eval_harness.py                 # Local baselines + OpenRouter/OpenAI/Anthropic/Gemini CLI
├── verify_benchmark.py             # 8-stage integrity & zero-leakage auditor
├── requirements.txt
├── LICENSE
└── README.md
```
