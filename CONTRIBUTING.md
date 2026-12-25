# Contributing to P-Accept

Thank you for your interest in contributing to **P-Accept**. This project aims to keep blind, peer-anchored paper evaluation scientifically calibrated, leak-free, and strictly offline across academic conferences and journals.

---

## 1. Issue-First Policy

To avoid wasted effort on misaligned architectural or statistical changes, please align before writing large patches:

- **Small Documentation & Bug Fixes (Direct PR Allowed)**: Typos, formatting fixes, broken relative links, documentation clarifications under 25 changed lines, or well-isolated bug fixes backed by unit tests may be submitted directly via a Pull Request.
- **Protocol Guard, Blinding, Calibration, or Stage 2 Changes (Issue First)**: Before modifying `.agents/skills/p-accept/SKILL.md`, `src/p_accept/protocol.py`, `src/p_accept/blind.py`, `src/p_accept/calibration.py` (`POSITIONING_TIERS`, `STRONG_ACCEPT_STAGE2_MIN_SCORE`, `PriorAdjustedCalibrator`), `src/p_accept/oral.py` (`STAGE2_RECENCY_MULTIPLIER`, `SISTER_VENUES`), or shipped weights in `configs/`, open a GitHub Issue describing:
  1. The concrete evaluation failure mode, calibration bias, leakage vector, or protocol loophole you observed;
  2. Why existing protocol guards, blinding checks, or weights miss it;
  3. The falsifiable validation experiment or deterministic test criterion you propose adding.
  Wait for maintainer discussion/acceptance before opening the PR.
- **New Venue Configs & Preset Catalog Updates**: Proposals to add conferences to `configs/venues.yaml` or extend `data/presets/` should start with an Issue specifying the authoritative source for historical acceptance rates ($\pi_v$), committee review-noise parameters ($v_v, m_v$) if known, and metadata provenance (see [`DATA_SOURCES.md`](DATA_SOURCES.md) and [`scripts/build_preset_catalog.py`](scripts/build_preset_catalog.py)). Running that script, or anything under `experiments/`, needs the optional extra: `uv pip install -e ".[dev,experiments]"`.

---

## 2. Fork & Local Development Workflow

1. **Fork & Clone**: Fork [`mikutyan4/P-Accept`](https://github.com/mikutyan4/P-Accept) on GitHub, clone your fork locally, and install in editable mode with dev dependencies:
   ```bash
   git clone https://github.com/<your-username>/P-Accept.git
   cd P-Accept
   uv venv && uv pip install -e ".[dev]" && source .venv/bin/activate
   # Or with pip: python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
   ```
2. **Create a feature branch**:
   ```bash
   git checkout -b fix/short-descriptive-name
   ```
3. **Sync the local skill for live agent testing**:
   ```bash
   p-accept install-skill --agent all
   ```
4. **Keep commits focused and atomic**: Separate core code and unit-test changes from regenerated example reports (`examples/`) or rebuilt technical report PDFs (`docs/P_Accept_Technical_Report.pdf`). Never commit `.venv/`, `data/raw/`, `data/processed/`, `blind_arena/`, `*_sealed/`, `results/raw_evals/`, or stray `.pdf` files outside the tracked report/example paths listed in `.gitignore`.

---

## 3. Repository & Engineering Standards

### Skill & Documentation Hygiene
- **`SKILL.md` Conciseness**: Keep `.agents/skills/p-accept/SKILL.md` concise and under 200 lines so it loads cleanly into agent context via progressive disclosure. Place detailed prompt templates, venue tables, and calibration artifacts in `.agents/skills/p-accept/references/` and `configs/` (and keep bundled copies in `.agents/skills/p-accept/references/` synchronized with `configs/` when updating `venues.yaml` or shipped weights).
- **Bilingual Parity**: Keep `README.md` (English) and `README_CN.md` (Simplified Chinese) synchronized whenever CLI flags, architecture, venue coverage, or benchmark results change.
- **Zero Placeholders**: Do not merge files containing unfinished `TODO`, `TBD`, or broken relative links.

### Strict Blinding, Offline Isolation & Copyright Hygiene
- **Never Redistribute Copyrighted Paper Texts**: Never commit copyrighted paper PDFs, `data/raw/`, `data/processed/`, or `results/raw_evals/`. Preset catalogs under `data/presets/` must remain metadata-only (passing the private-text/URL scrubbing rules and `< 8 MB` total size limit enforced by `scripts/build_preset_catalog.py`).
- **Strict Offline Evaluation Isolation**: All evaluator adapters in `src/p_accept/evaluators/` must enforce zero web search, zero browsing, and zero external tool access (`:online` model suffixes rejected; CLI adapters run inside empty temporary directories with tools disabled) and accurately report `supports_vision` / `vision_used`.
- **Zero-Leak Blinding & Protocol Integrity**: Changes to `blind.py`, `dossier.py`, `ranking.py`, or `protocol.py` must preserve `audit_blinding()` zero-leakage guarantees and must never weaken `validate_protocol_args()` defaults (`K >= 10`, `M >= 3`, `topic_matched`, vision, independent aspect forks, bidirectional `A/B + B/A` pairwise) without explicit `--allow-nonstandard-protocol` gating.
- **Access-Control & Anti-Bot Compliance**: As noted in [`DATA_SOURCES.md`](DATA_SOURCES.md), never attempt to bypass OpenReview `403 ChallengeRequiredError` anti-bot challenges; rely on verified public datasets, bundled presets, or user-provided `--refs-dir` PDFs.

### Code & Test Standards
- **Python 3.10+ Compatibility**: Follow `pyproject.toml` (`requires-python = ">=3.10"`). Note that `scripts/install_skill.sh` may run under macOS default Bash 3.2—keep shell scripts POSIX/Bash-3.2 compatible.
- **Deterministic Offline Tests**: All tests under `tests/` must run completely offline without live LLM API calls or unmocked network requests, using fixed seeds and mocked/scripted evaluators.

---

## 4. AI-Assisted Contributions

AI coding and research assistants may be used to draft issues, evaluator adapters, tests, or documentation updates, provided you:
1. Understand every statistical assumption, blinding guarantee, and line of code in your PR;
2. Verify all claims, CLI commands, and `pytest` runs locally rather than relying on generated summaries;
3. Disclose AI assistance briefly in your Pull Request description if substantial portions were generated.

---

## 5. Pre-PR Verification Checklist

Before submitting a Pull Request, run all local checks from the repository root and confirm every check passes:

```bash
# 1. Run the full offline test suite
pytest -q

# 2. Verify CLI entrypoint and bundled preset catalog integrity
p-accept presets

# 3. Verify SKILL.md stays concise (<200 lines)
wc -l .agents/skills/p-accept/SKILL.md
```

If your PR modifies `calibration.py`, `ranking.py`, `oral.py`, `configs/calibration_weights*.json`, or `.agents/skills/p-accept/SKILL.md`, also include in your PR description:
- Exact `pytest -q` pass/skip output;
- Held-out or cross-venue empirical metrics (e.g., AUROC, ECE, Spearman $\rho$, or tier monotonicity) when calibration or ranking behavior changes;
- Honest disclosure of any remaining limitations or edge cases observed during testing.
