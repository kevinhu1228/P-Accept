<div align="center">

<h1><img src="figures/p_accept_icon.svg" width="40" height="40" alt="P-Accept" align="absmiddle">&nbsp; P-Accept v4.2</h1>

### Know where your paper stands — *before* you wait months for reviews.

**Compare your draft with real papers accepted at your target conference. Get an acceptance estimate and a review you can use to revise it.**

**How P-Accept works** · [English video (YouTube)](https://youtu.be/ANQ8s4Qlc74) · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1gtU5zcEC9)

**Full deep-dive explainer** · [English video (YouTube)](https://youtu.be/Ruo38LDmRMA) · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1URUBzfEJx/)

[English](README.md) · [简体中文](README_CN.md) · [Quick start](#quick-start) · [Local GUI](#local-gui-workbench-new-in-v42) · [Example report](examples/example_report_ICLR2025_Oral.pdf) · [Results](RESULTS.md)

[![Version](https://img.shields.io/badge/version-v4.2-0f172a.svg)](pyproject.toml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1d4ed8.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-0d9488.svg)](LICENSE)
[![Agent Skill](https://img.shields.io/badge/Agent%20Skill-Codex%20%C2%B7%20Claude%20%C2%B7%20Gemini%20%C2%B7%20Cursor-15803d.svg)](#quick-start)

<a href="https://trendshift.io/repositories/409813?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-409813" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/409813/daily?language=Python&amp;theme=dark" alt="mikutyan4%2FP-Accept | Trendshift" width="250" height="55"/></a>
<a href="https://trendshift.io/repositories/409813?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-409813" target="_blank" rel="noopener noreferrer"><img src="https://trendshift.io/api/badge/trendshift/repositories/409813/daily?theme=dark" alt="mikutyan4%2FP-Accept | Trendshift" width="250" height="55"/></a>

</div>

[![P-Accept v4.1 benchmarks. ICLR 2025 acceptance AUC 0.723, rank correlation 0.937 between evaluators, and architecture award AUC 0.778 compared with 0.529 for direct GPT scoring.](figures/v41_benchmarks.svg)](RESULTS.md)

**An AI reviewer gives your paper 7/10. How would it score the papers that got in?**

By default, P-Accept finds ten related papers accepted at your target conference the year before, removes identifying details, and shuffles your draft in with them.

## Local GUI Workbench (New in v4.2)

Prefer clicking options and inspecting your manuscript side-by-side instead of typing CLI flags? **P-Accept v4.2** adds a local-first browser workbench that auto-binds a free loopback port with zero extra dependencies and a built-in Low-Power mode for older laptops.

[![P-Accept v4.2 local GUI workbench showing a calibrated Strong Accept verdict card, calibration ruler, V-H diagnostics, and side-by-side Report PDF.](figures/v42_gui_preview.png)](examples/example_report_CLM_ICLR2027.pdf)

- **Interactive setup & zero-token previews:** Drag and drop a PDF or Markdown draft (rendered offline with Markdown + LaTeX math), pick any venue and token mode, and preview matched same-field peers or blind-masked excerpts locally before spending a single LLM token.
- **Live pipeline tracking & side-by-side PDF viewer:** Watch real-time stage progress, inspect calibration and V-H diagnostics alongside the rendered EN/中文 Report PDF, browse built-in example reports, or send feedback to the core team in one click.
- **Zero extra LLM tokens — safe to close anytime:** Launching the GUI adds **zero extra token cost**. When triggered through your AI agent (`Codex`, `Claude Code`, `Gemini`, `Cursor`), the agent opens the local page in the background **and still outputs its full verdict, revision priorities, and PDF path directly in chat**, so you can close the browser tab anytime with zero disruption.

```bash
p-accept gui --port 0 --open --background
```

## What's new in v4.1?

### Can a well-written paper fool an AI reviewer?

**Paper A** solves a long-standing problem with a simple idea and two convincing experiments.

**Paper B** introduces elaborate mathematics and pages of experiments. Its advantage disappears as soon as a baseline is allowed to use a standard technique.

Even v3.0 could give Paper B a high score. In v4.1 the reviewer considers two questions separately.

| | What the reviewer asks |
|---|---|
| **Scientific value** | If the claims hold, what can we do or understand today that we couldn't before? |
| **Credibility** | Do the proofs, experiments, and comparisons support those claims? |

That distinction matters when you revise. If the idea is strong but the evidence is thin, a well-chosen experiment could help. If a simpler method already solves the problem, adding more tables may do little.

**How P-Accept assesses novelty** · [English video (YouTube)](https://youtu.be/Ruo38LDmRMA) · [中文视频（哔哩哔哩）](https://www.bilibili.com/video/BV1URUBzfEJx/)

[![In 243 simulated comparisons the lower-novelty profile tied or won 220 times with v2.7, 182 times with v4 ruler, and zero times with v4.1.](figures/v41_novelty.svg)](results/v41/v41_cv_summary.json)

[This simulation](experiments/cv_v41_validation.py) pairs 27 polished, low-novelty score profiles with 9 more original profiles with weaker execution. It tests the scoring rule. Recognizing novelty in a real manuscript is a separate challenge.

[See the novelty prompt](prompts/v41_stage_b_value_system.md) · [Help us catch mistakes](#can-you-fool-p-accept)

## Quick start

You'll need Python 3.10+ and access to an AI model. These commands install P-Accept on macOS or Linux.

```bash
git clone https://github.com/mikutyan4/P-Accept.git
cd P-Accept
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

### Use your AI agent

```bash
p-accept install-skill --agent codex
```

Replace `codex` with `claude`, `gemini`, `cursor`, or `all` as needed. Open your agent in the folder containing your draft. Try this prompt.

> Use P-Accept to review `draft.pdf` for ICLR 2027. Generate a PDF report and tell me which revision would make the biggest difference.

If you invoke P-Accept without naming a specific paper file, your agent automatically opens the local GUI workbench first so you can drag and drop a draft visually (or simply reply with the file path in chat).

### Or run it from the terminal

```bash
p-accept evaluate --candidate ./draft.pdf --venue ICLR --year 2027 --out ./report.pdf
```

Prefer a guided setup? Run `p-accept gui --port 0 --open --background` for the local visual workbench, or `p-accept wizard` in the terminal. For a Chinese PDF, add `--lang zh` to the evaluation command.

**Before reviewing an unpublished draft**, check your model provider. Automatic selection can use a configured API and consume paid quota. Blinding happens locally, but a cloud evaluator receives manuscript content, which can include page images. You can select a provider explicitly with `--model`.

### Check your figures

```bash
p-accept figures --candidate ./draft.pdf --html
```

This reads the PDF only. For every figure it reports the size and contrast of the lettering at print size, the resolution of embedded images, colors that look alike with red-green color blindness, and Type 3 fonts, and it writes a Markdown and a JSON file; with `--html` it also writes a page that shows each figure beside its findings. It calls no model, uses no tokens, and is not part of P(Accept). Add `--lang zh` for a Chinese report.

Add `--review` to also have a vision model answer a fixed checklist about the figures (caption, consistency, layout). This is off by default and uses tokens; `--passes 1` halves the cost.

## What you get

P-Accept writes a **PDF review**, a Markdown report, and a JSON result. Start with the reviewer's explanation of the biggest weakness. Use the rankings to see whether the same issue shows up across comparisons.

Kinetix ranked second for novelty but closer to fifth for experiments. The [review summary](figures/v41_overview.svg) suggests testing whether the agent can handle tasks unlike those it trained on.

[![Kinetix v3.0 review card showing a 91.3% acceptance estimate and peer rankings.](figures/report_pdf_preview.png)](examples/example_report_ICLR2025_Oral.pdf)

*Kinetix · ICLR 2025 · v3.0 example*   [Open the full PDF](examples/example_report_ICLR2025_Oral.pdf) · [中文 PDF](examples/example_report_ICLR2025_Oral_zh.pdf)

| Example from v3.0 | Target | Estimated P(Accept) | Verdict |
|---|---|---:|---|
| [Kinetix · PDF](examples/example_report_ICLR2025_Oral.pdf) | ICLR | 91.3% | Strong Accept |
| [Context Language Models · PDF](examples/example_report_CLM_ICLR2027.pdf) | ICLR | 86.9% | Strong Accept |
| [RPU · PDF](examples/example_report_RPU_vs_ISCA2025.pdf) | ISCA | 17.7% | Borderline Reject |

> **Short drafts**
>
> When a main-text page limit is available, this branch automatically assigns **Reject (0.5%)** to PDFs more than two pages short of that limit. For an eight-page limit, five pages trigger the rule and six pass it. A `PAGE LIMIT REJECT` report contains no scientific review or novelty score.

## Choose a token mode

**Save is the default.** All three modes evaluate novelty, methodology, experiments, clarity, potential reasons for rejection, and overall contribution.

| Mode | Papers compared with your draft | How it works |
|---|---:|---|
| **Save** (`save`) | 10 | One run for all six dimensions |
| **Standard** (`standard`) | 10 | Three runs for all six dimensions, plus extra checks on the reference papers |
| **Min** (`min`) | 6 | The same review schedule as Save, with a smaller comparison group |

Ask your agent to use **Min** for a first look or add `--token-mode standard` for a more thorough check. Actual token use depends on the papers, model, and cache. Strong submissions can trigger a second comparison with award or oral papers. Add `--no-oral` to skip it.

## How it works

[![Match ten papers, hide identities, compare value and evidence, and produce a review.](figures/v41_workflow.svg)](prompts/README.md)

1. **Find comparable papers.** P-Accept searches 66,663 paper records across 22 conferences and retrieves available PDFs. Preview the matches with `p-accept search-peers --candidate ./draft.pdf --venue ICLR --year 2027`.
2. **Blind the review.** The program removes identifying cues, checks for remaining identifiers, and shuffles the papers. The evaluator reviews the supplied material without web search.
3. **Rank and challenge.** Reviewers compare papers in different orders, check selected pairs in both directions, and look for evidence that supports or rules out serious objections.
4. **Estimate acceptance.** P-Accept combines the comparisons with historical review data and the venue's acceptance rate. The report includes an uncertainty interval.

### Choosing a reference pool for ICML 2027

An ICML 2027 review uses **ICML 2026** peers by default. To compare with newer papers, select **ICLR 2027** in the GUI or wizard, or pass `--ref-venue ICLR` to `evaluate` or `search-peers`.

```bash
p-accept evaluate --candidate ./draft.pdf --venue ICML --year 2027 --ref-venue ICLR --out ./review.pdf
```

Each run uses one pool and produces one report. You can also choose any bundled preset catalog as an alternate reference pool in the GUI workbench (**Other Preset Pool**) or via `--ref-venue <VENUE> --ref-year <YEAR>`. The target prior, reviewer noise and page limit always stay with `--venue` / `--year`. ICLR 2027 peers use the same-year recency adjustment for 2027 targets. To supply local papers, use `--refs-dir PATH` with top references in `PATH/oral/`. Cross-venue preset runs match files to the accepted catalog by title or provenance. Ordinary ICLR 2027 evaluations still default to ICLR 2026 peers.

The [ICLR 2027 catalog](DATA_SOURCES.md#iclr-2027) includes 10,876 accepted papers. For Stage 2, the 39 with unanimous 4/4 reviews serve as **provisional Best Paper / Oral references** pending official designations. Preview these locally with `p-accept search-peers --candidate ./draft.pdf --venue ICLR --ref-year 2027 --oral-only`.

### Can I use this outside AI?

Yes. For example, use `--venue MICRO` for computer architecture. Run `p-accept presets` to see available conference years. For a custom venue, supply relevant accepted PDFs and the historical acceptance rate. This example uses a 25% rate.

```bash
p-accept evaluate --candidate ./draft.pdf --refs-dir ./accepted_papers \
  --venue MyConference --year 2027 --accept-rate 0.25 --out ./report.pdf
```

The comparison papers change with the field. The novelty prompt is shared across disciplines, so check whether its reasoning fits your field.

## How reliable is it?

In the opening figure, the left panel shows GPT-6.2-Sol estimates for 60 ICLR papers. Each dot in the middle is one of those papers, ranked by both Sol and Astra. The right panel compares direct GPT-6.2-Sol scores with the P-Accept ensemble on the same 45 accepted architecture papers. The chart below averages the two evaluators’ estimates for the 60 ICLR papers.

[![Mean estimates on 60 ICLR 2025 papers ranged from 30.4% for rejects to 33.7% for posters, 38.4% for spotlights, and 72.5% for oral papers.](figures/v41_outcomes.svg)](results/v41/v41_cv_summary.json)

Oral papers stand out. Rejected papers and posters were only **3.3 percentage points** apart on average. Near the cutoff, pay particular attention to the specific concerns in the review.

| v4.1 evaluation | Papers | Result |
|---|---:|---|
| ICLR 2023, cross-validation | 120 | ROC-AUC 0.824 |
| ICLR 2025, held-out set, single model | 60 | ROC-AUC 0.723 |
| Architecture, award winners vs. regular accepted papers | 45 | ROC-AUC 0.778 |
| Initial blind test, four strong and four negative examples | 8 | All eight classified on the expected side of the acceptance threshold |

ROC-AUC measures how well a system ranks two groups. A random ranking scores 0.5 and a perfect ranking scores 1.0. The architecture test compared papers that were **already accepted**. The eight-paper test is an early check. We still need more independent examples to measure how often polished but weak work slips through.

In an [earlier test](results/gemini_reduced_analysis.json), GPT-6.2-Sol and Gemini 4 Neon reviewed the same 115 papers. Their acceptance estimates differed by 16.4 percentage points on average when asked directly and 10.2 points with P-Accept. This measures agreement between models.

[![On the same 115 papers, the average absolute gap between two models fell from 16.4 to 10.2 percentage points.](figures/v41_agreement.svg)](RESULTS.md)

[Results and confidence intervals](RESULTS.md) · [Mathematical details](PROOF.md) · [v3.0 technical report](docs/P_Accept_Technical_Report.pdf)

## What counts as novelty in your field?

Does a new hardware design change what fits within a power budget? Does a shorter proof remove an assumption everyone thought was necessary?

Help us improve the [novelty prompt](prompts/v41_stage_b_value_system.md). [Open a public issue](https://github.com/mikutyan4/P-Accept/issues/new) with your field, a public or invented example, and the question you wish the reviewer had asked. A pair of examples that should score differently is especially useful.

## Can you fool P-Accept?

Did an AI-generated paper get a high score for a trivial idea? Did we miss a genuinely original contribution? We care about the quality of the idea, regardless of who wrote the paper.

**Keep private material out of GitHub issues and pull requests.** Never share a manuscript you received in confidence as a reviewer.

**[Upload a PDF or leave a message](https://docs.google.com/forms/d/e/1FAIpQLSdqP-5tZoQCueEXCd4qZYNE1FvcNoQRaAaaH6etKGUVtW-NAA/viewform?usp=header)**

Both fields are optional. Attach one PDF (up to 100 MB), tell us what the review missed, or do both. Google requires sign-in and records your account name, email, and photo when you upload a file. Share only material you have permission to share.

Only the project owner reviews submissions. We use them to improve P-Accept and delete them within 90 days. We never publish your paper or identity. We’ll ask separately before using external AI or sharing anonymized findings. For early deletion, use the same form and mention the filename and submission date.

## Contributing

We welcome new venues, model adapters, reproducible tests, and ways to reduce token use. See the [contributing guide](CONTRIBUTING.md), [prompt library](prompts/README.md), and [data sources](DATA_SOURCES.md).

Released under the [MIT License](LICENSE).
