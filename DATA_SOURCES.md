# Verified Data Sources for P-Accept

## ICLR 2027

The [December 20, 2026 OpenReview snapshot](https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612) contains 42,762 public submissions. Chair decision notes identify 10,876 accepts, 22,056 rejects and 19 conditional accepts. The remaining submissions comprise 7,561 withdrawals and 2,250 desk rejections.

The ICLR 2027 prior uses confirmed accepts divided by all public submissions (25.43%). Among 32,932 unconditional decisions the rate is 33.03% and the mean review count is 3.10. The existing four-point review noise ratio of 4.21 is unchanged. These are retrospective snapshot statistics. No weights were refitted.

The preset contains only unconditional accepts. Its 39 temporary top references each have at least two reviews, all rated 4/4. One has two reviews and 38 have three. These are provisional comparison peers pending official award and presentation designations. The metadata comes from the December snapshot with keywords joined by forum ID from the [October index](https://huggingface.co/datasets/latkes/ai-research-index-iclr-openreview/tree/4c9e09931a7814d7500630ffd064b74f1c01bcf3).

To rebuild only this preset, install the `iclr-build` extra, place the four files in the [pinned source manifest](data/iclr_2027_sources.json) under `data/raw/iclr_pool/` using the manifest keys as filenames, then run `python scripts/build_preset_catalog.py --iclr-2027-only`. The builder verifies SHA-256 digests before processing the local files. No manuscript text, reviewer comments or PDFs are bundled.

---

## 1. OpenReview Calibration & Benchmark Datasets (Online, Public, Ungated)

> **Important Note on `api2.openreview.net`:**  
> Unauthenticated direct HTTP queries to `https://api2.openreview.net/notes` currently return `403 ChallengeRequiredError` (`https://openreview.net/challenge?...`). **Do NOT attempt to bypass this anti-bot challenge.** Use the verified public datasets below instead (or authenticated `openreview-py` only if the user explicitly supplies credentials).

### Primary Source: HuggingFace `WENJINLIU/Paper-Review-Dataset`
- **URL:** `https://huggingface.co/datasets/WENJINLIU/Paper-Review-Dataset`
- **Access Status:** Verified `HTTP/2 200`, public, ungated, full-speed streaming & download.
- **Available Files (Exact Verified Sizes):**

| File | Size | Contents & Best Use |
| :--- | ---: | :--- |
| `ICLR_2026.jsonl` | 1,319.7 MB | **ICLR 2026** submissions with full paper Markdown (`context`), parsed `decision`, `avg_rating`, `review_ratings`, and `related_notes`. **Ideal held-out test set** (minimizes LLM pretraining memorization!). |
| `ICLR_merged_cleaned_huggingface.jsonl` | 1,648.2 MB | **ICLR 2023–2025** submissions with full paper Markdown (`content`) and `related_notes` (Python tuple/dict string containing reviews & decisions). **Ideal calibration set** (especially ICLR 2024 & 2025). |
| `paper_reviews_dataset_iclr_reviews_filtered.jsonl` | 1,278.0 MB | ICLR 2023–2025 with JSON-formatted `related_notes` list (`[{"review_id": ..., "paper_summary": ...}]`) + full paper `content`. |
| `ICML_2025.jsonl` | 766.2 MB | **ICML 2025** submissions (optional cross-venue OpenReview transfer validation). |
| `neurips_2024.jsonl` | 674.8 MB | **NeurIPS 2024** submissions (optional cross-venue OpenReview transfer validation). |
| `neurips_2023.jsonl` | 417.4 MB | **NeurIPS 2023** submissions. |

#### Exact Verified JSONL Schemas (Watch the Field-Name Difference!)
1. **`ICLR_2026.jsonl`** keys:
   - `id`, `title`, `authors`, `abstract`, `year` (`"2026"`), `conference` (`"ICLR"`)
   - `decision` (e.g. `"Accept (Poster)"`, `"Reject"`, `"Accept (Oral)"`, `"Accept (Spotlight)"`)
   - `avg_rating` (string float, e.g. `"7.0"`), `review_ratings` (e.g. `"6, 8, 6, 8"`)
   - **`context`** (full paper text in Markdown — **NOTE:** named `context`, NOT `content`!)
   - `related_notes` (Python dict/tuple literal string; parse safely with `ast.literal_eval` — prefer `ast.literal_eval` over `eval`!)
2. **`ICLR_merged_cleaned_huggingface.jsonl`** keys:
   - `id`, `title`, `authors`, `abstract`, `year` (`"2023"` / `"2024"` / `"2025"`), `conference` (`"ICLR"`)
   - **`content`** (full paper text in Markdown)
   - `content_meta` (JSON string with TOC & page stats)
   - `related_notes` (Python tuple/dict literal string; extract `decision` and reviewer `rating` values via `ast.literal_eval`; note 2023 stores direct strings like `{'decision': 'Accept: poster'}`, while 2024–2025 wraps values in `{'decision': {'value': 'Accept (poster)'}}`)

#### Tip: Stream Without Wasting Disk/Bandwidth
Since `ICLR_2026.jsonl` (~1.3 GB) and `ICLR_merged_cleaned_huggingface.jsonl` (~1.6 GB) are line-delimited JSONL files, you can either download them once into `data/raw/` (gitignored) **or** stream lines directly over HTTP to sample stratified subsets cleanly. Downloading `ICLR_2026.jsonl` and `ICLR_merged_cleaned_huggingface.jsonl` locally to `data/raw/` lets you compute exact full-conference statistics (true empirical acceptance rates, rating distributions, stratified sampling across Oral/Spotlight/Poster/Reject) rapidly!

### Secondary Metadata Source: GitHub `papercopilot/paperlists`
- **URL:** `https://raw.githubusercontent.com/papercopilot/paperlists/main/iclr/iclr2025.json` (and `iclr2024.json`, `iclr2023.json`, etc.; also has NeurIPS, ICML, CVPR, etc.).
- **Access Status:** Verified `HTTP/2 200`.
- **Use:** Lightweight structured JSON containing full venue submission counts, ratings, decisions, primary areas, and exact historical acceptance rates $\pi_v$ for `configs/venues.yaml`.

### Additional Backup HuggingFace Dataset
- `WestlakeNLP/Review-5K` — ICLR 2024 peer reviews (~4,991 papers, 16k+ reviews, numerical scores & final decisions).

---

## 2. Local Non-OpenReview Validation Dataset (Computer Architecture & IC Venues)

Point the environment variable **`P_ACCEPT_ARCH_LIB`** to your local proceedings PDF root matching the relative paths in `data/architecture_best_papers.json`.

### Verified Proceedings Inventory
| Venue | Total Local PDFs | Index Files Available (`_index/`) |
| :--- | ---: | :--- |
| **ISCA** | 561 | `ISCA_2024.json` (98 PDFs), `ISCA_2025.json` (135 PDFs), `ISCA_2026.json` (172 PDFs) |
| **ASPLOS** | 527 | `ASPLOS_2024.json` (168 PDFs), `ASPLOS_2025.json` (177 PDFs), `ASPLOS_2026.json` (155 PDFs) |
| **MICRO** | 456 | `MICRO_2024.json` (112 PDFs), `MICRO_2025.json` (123 PDFs), `MICRO_2026.json` |
| **HPCA** | 255 | `HPCA_2025.json` (133 PDFs), `HPCA_2026.json` (122 PDFs) |
| **DAC** | 1,207 | `DAC_2025.json`, `DAC_2026.json` |
| **ISSCC** | 1,201 | `ISSCC_2023.json` – `ISSCC_2026.json` |
| **VLSI** | 784 | `VLSI_2025.json`, `VLSI_2026.json` |
| **HCS** | 54 | `HCS_2025.json` |

### Verified Best Paper Manifest
See [`data/architecture_best_papers.json`](./data/architecture_best_papers.json) for exact absolute file paths of **26 verified award papers** across 10 venue-years:
- **ISCA 2024 (1):** *Constable*
- **ISCA 2025 (2):** *Precise exceptions in relaxed architectures*, *H2-LLM*
- **ISCA 2026 (2):** *Patterns Behind Chaos*, *Cerberus*
- **ASPLOS 2024 (6):** *Centauri*, *GIANTSAN*, *Automatic Generation of Vectorizing Compilers*, *CSSTs*, *PDIP*, *ngAP*
- **ASPLOS 2025 (6):** *CXLfork*, *Extended User Interrupts (xUI)*, *H-HOUDINI*, *MetaSapiens*, *Orion*, *SmoothE*
- **ASPLOS 2026 (2):** *Finding Reusable Instructions via E-Graph Anti-Unification*, *PF-LLM*
- **MICRO 2024 (1):** *Fusion-3D*
- **MICRO 2025 (2):** *LLM.265*, *Flexing RISC-V Instruction Subset Processors to Extreme Edge*
- **HPCA 2025 (1 Best + 2 Honorable Mentions):** *DynamoLLM* (Best), *UniNDP* (HM), *CORDOBA* (HM)
- **HPCA 2026 (1):** *RPU: A Reasoning Processing Unit*

*(Note: Camera-ready proceedings PDFs include publisher headers and award banners, so `blind.py` aggressively strips ACM/IEEE copyright blocks, proceedings headers/footers, author blocks, affiliations, acknowledgments, and any award stamps before evaluation!)*
