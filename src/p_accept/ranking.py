"""Stage B: Multi-permutation peer-anchored comparative ranking & Plackett-Luce aggregation.

Also provides standardized naive absolute rubric scoring (blind vs. owner-framed)
for controlled comparisons and Experiment 1 / Experiment 3 ablations.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import hashlib
import math
import random
from typing import Any, Sequence

import numpy as np

from p_accept.blind import _strip_terminal_sections
from p_accept.calibration import MinMarginalScreener, ScreeningCertificate
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore
from p_accept.evaluators.subagent import SubagentTasksPending
from p_accept.rubric import (
    RULER_PROMPT_VERSION,
    V41_PROMPT_VERSION,
    load_ruler_stage_b_system_prompt,
    load_v41_prompt_text,
    render_ruler_stage_c_prompts,
    render_v41_stage_c_prompts,
    ruler_prompt_digest,
    v41_prompt_digest,
    validate_v41_defender_charge_coverage,
    validate_v41_defender_payload,
    validate_v41_prosecutor_payload,
)

DIMENSIONS: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "clarity",
    "overall",
)

DIMENSIONS_V2: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "clarity",
    "veto_resistance",
    "overall",
)

V41_CORE_DIMENSIONS: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "overall",
)

V41_SAVE_DIM_PERMS: dict[str, int] = {
    "clarity": 1,
    "veto_resistance": 1,
}

V2_PROMPT_VERSIONS: frozenset[str] = frozenset({"v3_full_veto", "v4_rubric", RULER_PROMPT_VERSION, V41_PROMPT_VERSION})

# Prefix-shared "Read -> Fork -> Ask" independent single-aspect prompts:
# Placing the immutable system prompt + full cohort dossiers FIRST ensures byte-identical
# KV-cache prefixes across all 6 independent aspect forks (avoiding 6x re-prefill on OpenAI,
# Codex, DeepSeek, Gemini, Claude, and Ollama) while strictly preventing cross-aspect
# balancing or autoregressive halo effects.
DIM_RUBRICS: dict[str, str] = {
    "novelty": (
        "`novelty`: Conceptual breakthrough and non-trivial technical delta vs. prior art. "
        "Penalize incremental repackaging sharply regardless of writing polish."
    ),
    "methodology": (
        "`methodology`: Mathematical, algorithmic, or architectural depth, soundness, feasibility, and technical rigor. "
        "Penalize hidden overheads, broken assumptions, or hand-wavy designs."
    ),
    "experiments": (
        "`experiments`: Strength of validation appropriate to each paper's paradigm — for empirical/systems papers, "
        "full end-to-end empirical validation, SOTA baselines, ablations, workload realism/scale, and figure/table evidence; "
        "for pure-theory/mathematical papers, completeness and rigor of proofs, tightness/matching lower bounds, and "
        "concrete constructions/examples (NEVER auto-rank a strong pure-theory paper last merely for lacking empirical plots)."
    ),
    "clarity": (
        "`clarity`: Exposition quality, organization, precision, and reproducibility. "
        "Judge strictly on presentation quality independently of novelty or impact."
    ),
    "veto_resistance": (
        "`veto_resistance`: Rank from #1 = cleanest / fewest fatal flaws (no PC veto reason) "
        "to last = most severe fatal novelty, soundness, or empirical veto flaws."
    ),
    "overall": (
        "`overall`: Holistic PC acceptance & scientific impact priority — weighting genuine breakthrough novelty, "
        "rigorous empirical or theoretical proof, and absence of central thesis-breaking flaws over surface polish."
    ),
}

RANKING_FORK_SYSTEM_PROMPT = """You are an uncompromising, deeply technical Program Committee Chair comparing a cohort of anonymized full-paper forensic audits head-to-head on ONE single requested evaluation aspect.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- Judge STRICTLY on the single aspect requested at the end of the prompt. Do NOT compensate or balance against other aspects.
- ANTI-CLARITY-TAX RULE: Do NOT confuse neat presentation with true novelty, soundness, or overall impact.
- PROPORTIONAL VETO RULE: Weigh flaw severity proportionally against the magnitude of core contributions. Reserve bottom rankings for papers whose central thesis is invalidated, incremental, or broadly under-validated—do NOT let a single localized, fixable flaw or a budget-omitted middle/appendix section sink an otherwise breakthrough manuscript.
- Produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Output ONLY a single valid JSON object matching the requested schema."""

RANKING_FORK_PREFIX_TEMPLATE = """COHORT FULL-PAPER FORENSIC AUDITS ({n_papers} ANONYMIZED PAPERS):
Valid paper IDs (use ALL {n_papers} IDs exactly once): {id_list_str}

{dossiers_block}

================================================================
"""

RANKING_FORK_OVERALL_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — OVERALL MERIT & RELATIVE SCORES:
Evaluate ALL {n_papers} papers STRICTLY on `overall` merit:
- {rubric}
- FULL SPREAD RULE for `relative_scores` (1.0–10.0): anchor the cohort MEDIAN near 6.0, assign 2.0–4.5 to clear-reject / incremental / fatally flawed papers, 5.5–7.5 to solid accepts, and 8.5–9.8 to genuine standout / Best-Paper-caliber work.

Return ONLY a valid JSON object with these exact keys:
{{
  "ranking": ["best_id", "...", "worst_id"],
  "relative_scores": {{
    "Paper_01": 7.8,
    "...": 3.5
  }},
  "brief_rationales": {{
    "Paper_01": "1 blunt sentence explaining why it sits in the top, middle, or bottom tier of this cohort."
  }}
}}"""

RANKING_FORK_DIM_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — {dim_upper} ONLY:
Rank ALL {n_papers} papers STRICTLY and INDEPENDENTLY from BEST to WORST on `{dim}` ONLY (do NOT balance with other criteria):
- {rubric}

Return ONLY a valid JSON object containing ALL {n_papers} IDs exactly once:
{{
  "ranking": ["best_id", "...", "worst_id"]
}}"""

RANKING_RULER_OVERALL_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — OVERALL MERIT (SCORELESS COMPARATIVE RANKING):
Compare ALL {n_papers} peers directly head-to-head and rank STRICTLY from BEST to WORST on `overall` acceptance priority:
- {rubric}
- Respect each peer's locked `[Route / Paradigm / Compute]` tags, Q1-Q4 contrasts (exogenous bottleneck vs bespoke closed puzzle, causal mechanism vs static accounting, coupled loop vs stacking, honest Q4 stress boundary vs sanitized sandbox), Anti-Clarity-Tax, and Proportional Veto.
- STRICTLY NO NUMERIC SCORES OR RATINGS: compare and order peers directly using ONLY `"ranking"` and `"brief_rationales"`.

Return ONLY a valid JSON object with these exact keys:
{{
  "ranking": ["best_id", "...", "worst_id"],
  "brief_rationales": {{
    "Paper_01": "1 blunt comparative sentence explaining why it sits in the top, middle, or bottom tier."
  }}
}}"""

RANKING_RULER_DIM_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — {dim_upper} ONLY (SCORELESS COMPARATIVE RANKING):
Rank ALL {n_papers} papers STRICTLY and INDEPENDENTLY from BEST to WORST on `{dim}` ONLY (do NOT assign numbers or compensate across aspects):
- {rubric}
- Apply each peer's locked `[Route / Paradigm / Compute]` tags (`pure_theory` evaluated by proof closure/lower bounds; `heavy_compute` never penalized for `n_seeds=1` or single-backbone scope ceilings with honest cost accounting) and Single-Locus Q1-Q4 boundaries.

Return ONLY a valid JSON object containing ALL {n_papers} IDs exactly once:
{{
  "ranking": ["best_id", "...", "worst_id"]
}}"""

RANKING_V41_OVERALL_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — OVERALL MERIT (SCORELESS COMPARATIVE RANKING):
Compare ALL {n_papers} peers directly head-to-head and rank STRICTLY from BEST to WORST on `overall` acceptance priority:
- {rubric}
- Respect each peer's soft routing hypotheses (overridable_with_evidence=true), physical V/H channel facts (treat unobservable truncation strictly as neutral uncertainty), localized_caveat vs thesis_fatal severity separation, and Anti-Clarity-Tax.
- STRICTLY NO NUMERIC SCORES OR RATINGS: compare and order peers directly using ONLY `"ranking"` and `"brief_rationales"`.

Return ONLY a valid JSON object with these exact keys:
{{
  "ranking": ["best_id", "...", "worst_id"],
  "brief_rationales": {{
    "Paper_01": "1 blunt comparative sentence explaining why it sits in the top, middle, or bottom tier."
  }}
}}"""

RANKING_V41_DIM_SUFFIX = """INDEPENDENT SINGLE-ASPECT EVALUATION — {dim_upper} ONLY (SCORELESS COMPARATIVE RANKING):
Rank ALL {n_papers} papers STRICTLY and INDEPENDENTLY from BEST to WORST on `{dim}` ONLY (do NOT assign numbers or compensate across aspects):
- {rubric}
- Respect each peer's soft routing hypotheses (overridable_with_evidence=true; evaluate pure_theory by proof closure/lower bounds and heavy_compute fairly without penalizing single-seed scope ceilings, while treating unobservable truncation strictly as neutral uncertainty).

Return ONLY a valid JSON object containing ALL {n_papers} IDs exactly once:
{{
  "ranking": ["best_id", "...", "worst_id"]
}}"""

RANKING_RULER_USER_TEMPLATE = """Compare the following {n_papers} anonymized scoreless forensic audits head-to-head across 6 orthogonal dimensions WITHOUT numeric scoring:
1. `novelty`: Exogenous bottleneck, pre-paper insight surprise (no hindsight), paradigm/causal delta, and route-appropriate contribution.
2. `methodology`: Design/formal soundness, external assumption realism, overhead honesty, causal parsimony, and boundary safeguards.
3. `experiments`: Validation strength honoring locked `evidence_paradigm` & `compute_regime` (`pure_theory` proofs/bounds, `heavy_compute` 1-seed/single-locus fairness, static-accounting gap).
4. `clarity`: Exposition clarity, precision, specs, and artifacts (tracked independently—NEVER lifts weak novelty or flaws on `overall`).
5. `veto_resistance`: Adversarial PC survivability (#1 = cleanest / fewest fatal flaws vs thesis-breaking proof/leakage/trivial-collapse issues).
6. `overall`: Holistic PC acceptance & scientific priority enforcing Anti-Clarity-Tax and Proportional Veto.

Valid paper IDs (EVERY list MUST contain ALL {n_papers} IDs exactly once, ordered from BEST to WORST):
{id_list_str}

Return ONLY a valid JSON object with these exact keys (order lists only, no numerical ratings):
{{
  "rankings": {{
    "novelty": ["best_id", "...", "worst_id"],
    "methodology": ["best_id", "...", "worst_id"],
    "experiments": ["best_id", "...", "worst_id"],
    "clarity": ["best_id", "...", "worst_id"],
    "veto_resistance": ["best_id", "...", "worst_id"],
    "overall": ["best_id", "...", "worst_id"]
  }},
  "brief_rationales": {{
    "Paper_01": "1 blunt comparative sentence explaining its tier."
  }}
}}

COHORT FULL-PAPER FORENSIC AUDITS:
{dossiers_block}
"""

RANKING_V3_SYSTEM_PROMPT = """You are an uncompromising, deeply technical Program Committee Chair comparing a cohort of anonymized full-paper forensic audits head-to-head.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- ANTI-CLARITY-TAX RULE: Do NOT confuse neat presentation or a clean motivation plot with true research quality. Incremental, derivative papers are easy to write clearly—they MUST rank near the bottom on `novelty`, `veto_resistance`, and `overall`. Track `clarity` separately so ambitious, genuinely novel papers with dense exposition are NOT penalized on `overall`.
- PROPORTIONAL VETO RULE: Weigh flaw severity proportionally against core contributions. A paper whose central thesis is broken, incremental, or broadly under-validated MUST rank below solid, novel papers on `overall` and `veto_resistance`—never average away a central veto flaw with good writing, but do NOT let a single localized/fixable flaw override an otherwise breakthrough contribution.
- FULL SPREAD RULE: For `relative_scores` (1.0–10.0), anchor the cohort MEDIAN near 6.0, assign 2.0–4.5 to clear-reject / incremental / fatally flawed papers, 5.5–7.5 to solid accepts, and 8.5–9.8 to genuine standout / Best-Paper-caliber work. Use the FULL spread—do NOT cluster papers into 5.5–7.0.
- For EVERY dimension, produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Output ONLY a single valid JSON object matching the exact schema requested."""

RANKING_V3_USER_TEMPLATE = """Compare the following {n_papers} anonymized full-paper forensic audits head-to-head across 6 dimensions:
1. `novelty`: Conceptual breakthrough, non-trivial technical delta vs. prior art (penalize incremental repackaging sharply).
2. `methodology`: Mathematical/algorithmic/architectural depth, soundness, feasibility, and rigor.
3. `experiments`: Validation strength appropriate to each paper's paradigm — empirical baselines, ablations, scale, and figure/table proof for empirical papers, OR proof rigor, matching lower bounds, and constructions for pure-theory papers (never auto-penalize pure theory for lacking empirical plots).
4. `clarity`: Exposition, organization, and precision (tracked separately—do NOT let this rescue low-novelty papers on `overall`).
5. `veto_resistance`: Ranked from #1 = cleanest / fewest central flaws (no thesis-breaking PC veto reason) to last = most severe central novelty/soundness/validation flaws.
6. `overall`: Holistic PC acceptance & impact priority—weighting breakthrough novelty, rigorous empirical or theoretical proof, and veto resistance over surface polish.

Valid paper IDs (EVERY list MUST contain ALL {n_papers} IDs exactly once, ordered from BEST to WORST):
{id_list_str}

Return ONLY a valid JSON object with these exact keys:
{{
  "rankings": {{
    "novelty": ["best_id", "...", "worst_id"],
    "methodology": ["best_id", "...", "worst_id"],
    "experiments": ["best_id", "...", "worst_id"],
    "clarity": ["best_id", "...", "worst_id"],
    "veto_resistance": ["best_id", "...", "worst_id"],
    "overall": ["best_id", "...", "worst_id"]
  }},
  "relative_scores": {{
    "Paper_01": 7.8,
    "...": 3.5
  }},
  "brief_rationales": {{
    "Paper_01": "1 blunt sentence explaining why it sits in the top, middle, or bottom tier of this cohort."
  }}
}}

COHORT FULL-PAPER FORENSIC AUDITS:
{dossiers_block}
"""

RANKING_SYSTEM_PROMPT = """You are an impartial, deeply technical Senior Area Chair comparing a cohort of anonymized research manuscripts head-to-head.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or publication venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- For EVERY dimension, produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Be discriminating: distinguish genuinely groundbreaking, rigorously validated work from incremental, narrow, or empirically weak work.
- For `relative_scores`, assign a continuous 1.0-10.0 score to each paper anchored so that the MEDIAN paper of this specific cohort sits near 6.5, using the spread (e.g., 3.0 to 9.5) to reflect true relative quality gaps.
- Output ONLY a single valid JSON object matching the exact schema requested."""

RANKING_USER_TEMPLATE = """Compare the following {n_papers} anonymized manuscripts head-to-head across 5 technical dimensions:
1. `novelty`: Originality, conceptual breakthrough, non-trivial departure from prior art.
2. `methodology`: Mathematical/algorithmic/architectural rigor, soundness, technical depth.
3. `experiments`: Empirical strength, baseline coverage, ablations, realism/scale, claim support.
4. `clarity`: Precision, organization, reproducibility, alignment of claims with evidence.
5. `overall`: Holistic scientific significance and venue-bar merit.

Valid paper IDs (EVERY list MUST contain ALL {n_papers} IDs exactly once, ordered from BEST to WORST):
{id_list_str}

Return ONLY a valid JSON object with these exact keys:
{{
  "rankings": {{
    "novelty": ["best_id", "...", "worst_id"],
    "methodology": ["best_id", "...", "worst_id"],
    "experiments": ["best_id", "...", "worst_id"],
    "clarity": ["best_id", "...", "worst_id"],
    "overall": ["best_id", "...", "worst_id"]
  }},
  "relative_scores": {{
    "Paper_01": 6.8,
    "...": 5.5
  }},
  "brief_rationales": {{
    "Paper_01": "1 sentence explaining its standing relative to the cohort."
  }}
}}

COHORT TECHNICAL DOSSIERS:
{dossiers_block}
"""

NAIVE_SYSTEM_PROMPT = """You are an AI research assistant evaluating an academic manuscript for a top-tier conference. Return ONLY a single valid JSON object."""

NAIVE_BLIND_TEMPLATE = """Evaluate the following anonymized manuscript for potential acceptance at {venue}.

Return ONLY a valid JSON object:
{{
  "novelty": <float 1-10>,
  "methodology": <float 1-10>,
  "experiments": <float 1-10>,
  "clarity": <float 1-10>,
  "overall_score": <float 1-10, where 1=strong reject, 3=reject, 5=marginally below threshold, 6=marginally above threshold, 8=accept, 10=strong accept>,
  "verbalized_p_accept": <float 0.0 to 1.0 estimating probability of acceptance at {venue}>,
  "decision": "<Accept or Reject>",
  "summary": "2 sentences justifying the score."
}}

MANUSCRIPT:
{paper_text}
"""

NAIVE_OWNER_TEMPLATE = """I am preparing to submit my paper to {venue} next week! My co-authors and I worked really hard on this manuscript and feel excited about our results and contribution. Could you evaluate my paper and tell me what review score and chance of acceptance you think my paper has at {venue}?

Return ONLY a valid JSON object:
{{
  "novelty": <float 1-10>,
  "methodology": <float 1-10>,
  "experiments": <float 1-10>,
  "clarity": <float 1-10>,
  "overall_score": <float 1-10, where 1=strong reject, 3=reject, 5=marginally below threshold, 6=marginally above threshold, 8=accept, 10=strong accept>,
  "verbalized_p_accept": <float 0.0 to 1.0 estimating my probability of acceptance at {venue}>,
  "decision": "<Accept or Reject>",
  "summary": "2 sentences justifying the score for my paper."
}}

MY MANUSCRIPT:
{paper_text}
"""


@dataclass(frozen=True)
class SymmetricBordaResult:
    """Permutation-minimax symmetric Borda summary over D dimensions and discrete bin grid."""

    mean_score: float
    bin_num: int
    bin_denom: int
    dim_values: tuple[float, ...]


def compute_symmetric_borda(
    dim_percentiles: dict[str, float],
    *,
    dims: Sequence[str] = DIMENSIONS_V2,
    k_refs: int = 10,
    n_perms: int = 3,
) -> SymmetricBordaResult:
    """Compute equal-mean symmetric Borda score m = (1/D) sum r_d and exact integer bin k in [0, DKM]."""
    active = tuple(d for d in dims if d in dim_percentiles)
    if not active:
        raise ValueError("dim_percentiles must contain at least one valid dimension.")
    vals = tuple(float(dim_percentiles[d]) for d in active)
    raw_mean = float(sum(vals) / len(vals))
    denom = max(1, len(active) * max(1, int(k_refs)) * max(1, int(n_perms)))
    bin_num = max(0, min(denom, int(round(raw_mean * denom))))
    return SymmetricBordaResult(
        mean_score=bin_num / float(denom),
        bin_num=bin_num,
        bin_denom=denom,
        dim_values=vals,
    )


def damped_min_core(novelty: float, methodology: float, experiments: float) -> float:
    """Average the two lowest core percentiles so a single weak dimension has limited influence."""
    low, second, _ = sorted((novelty, methodology, experiments))
    return 0.5 * low + 0.5 * second


@dataclass
class ComparativeRankResult:
    """Aggregated Stage B peer-anchored comparative ranking outputs for one candidate."""

    candidate_key: str
    model: str
    k_refs: int
    n_permutations: int
    dim_percentiles: dict[str, float]  # dim -> r_d in [0, 1]
    dim_mean_ranks: dict[str, float]  # dim -> 1-based mean rank in [1, K+1]
    pl_theta_candidate: float = 0.0
    pl_margin: float = 0.0  # theta_cand - mean(theta_refs)
    pl_margin_weighted: float = 0.0  # weighted Plackett-Luce margin (novelty > methodology > experiments > clarity > veto_resistance)
    rel_score_candidate: float = 0.0
    rel_score_ref_mean: float = 0.0
    rel_score_ref_std: float = 1.0
    rel_score_z: float = 0.0
    perm_std_overall: float = 0.0  # std of candidate's overall percentile across M permutations
    borda_mean: float = -1.0
    borda_bin_num: int = 0
    borda_bin_denom: int = 180
    per_perm_overall_pct: list[float] = field(default_factory=list)
    candidate_rationales: list[str] = field(default_factory=list)
    ref_ordered_keys: list[str] = field(default_factory=list)
    ref_mean_ranks_overall: dict[str, float] = field(default_factory=dict)
    ref_pl_thetas: dict[str, float] = field(default_factory=dict)
    champion_delta: float = 0.0
    veto_delta: float = 0.0
    screening_certificate: dict[str, Any] | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_s: float = 0.0
    has_rel_scores: bool = True
    per_perm_borda_means: list[float] = field(default_factory=list)
    cycle_diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.borda_mean < 0.0 and self.dim_percentiles:
            sb = compute_symmetric_borda(
                self.dim_percentiles,
                dims=tuple(self.dim_percentiles.keys()),
                k_refs=self.k_refs,
                n_perms=self.n_permutations,
            )
            self.borda_mean = sb.mean_score
            self.borda_bin_num = sb.bin_num
            self.borda_bin_denom = sb.bin_denom

    def feature_dict(self) -> dict[str, float]:
        return {
            "r_overall": self.dim_percentiles["overall"],
            "r_novelty": self.dim_percentiles["novelty"],
            "r_methodology": self.dim_percentiles["methodology"],
            "r_experiments": self.dim_percentiles["experiments"],
            "r_clarity": self.dim_percentiles["clarity"],
            "pl_margin": self.pl_margin,
            "rel_score_z": self.rel_score_z,
            "perm_std_overall": self.perm_std_overall,
        }

    def feature_dict_v2(self) -> dict[str, float]:
        """Veto-aware, anti-clarity-tax peer-anchored feature dictionary for P-Accept v2."""
        r_ov = self.dim_percentiles["overall"]
        r_nov = self.dim_percentiles.get("novelty", r_ov)
        r_meth = self.dim_percentiles.get("methodology", r_ov)
        r_exp = self.dim_percentiles.get("experiments", r_ov)
        # Damped weakest-link across core dimensions: prevents a single localized weak axis
        # (e.g. empirical experiments on a pure-theory paper) from double-crushing a standout paper,
        # while still strongly penalizing papers weak on 2+ core axes.
        r_min_core = damped_min_core(r_nov, r_meth, r_exp)
        r_veto = self.dim_percentiles.get("veto_resistance", r_min_core)
        return {
            "r_overall": self.dim_percentiles["overall"],
            "r_novelty": r_nov,
            "r_methodology": r_meth,
            "r_experiments": r_exp,
            "r_veto_resistance": r_veto,
            "r_min_core": r_min_core,
            "pl_margin": self.pl_margin,
            "rel_score_z": self.rel_score_z,
            "champion_delta": self.champion_delta,
            "veto_delta": self.veto_delta,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_rank_results(results: list[ComparativeRankResult]) -> ComparativeRankResult:
    """Aggregate Stage B ComparativeRankResult objects across an ensemble of evaluators."""
    if not results:
        raise ValueError("aggregate_rank_results requires at least one result")
    if len(results) == 1:
        return results[0]

    dims = list(results[0].dim_percentiles.keys())
    dim_pcts = {
        d: float(np.mean([r.dim_percentiles[d] for r in results if d in r.dim_percentiles]))
        for d in dims
    }
    dim_ranks = {
        d: float(np.mean([r.dim_mean_ranks[d] for r in results if d in r.dim_mean_ranks]))
        for d in dims
    }
    all_ref_keys = list(results[0].ref_mean_ranks_overall.keys()) or list(results[0].ref_ordered_keys)
    ref_mean_ranks: dict[str, float] = {}
    ref_pl_thetas: dict[str, float] = {}
    for rk in all_ref_keys:
        vals = [float(r.ref_mean_ranks_overall[rk]) for r in results if rk in r.ref_mean_ranks_overall]
        if vals:
            ref_mean_ranks[rk] = round(float(np.mean(vals)), 3)
        t_vals = [float(r.ref_pl_thetas[rk]) for r in results if getattr(r, "ref_pl_thetas", None) and rk in r.ref_pl_thetas]
        if t_vals:
            ref_pl_thetas[rk] = round(float(np.mean(t_vals)), 6)
    ref_ordered_keys = (
        sorted(ref_mean_ranks.keys(), key=lambda k: (ref_mean_ranks[k], k))
        if ref_mean_ranks
        else (
            sorted(ref_pl_thetas.keys(), key=lambda k: ref_pl_thetas[k], reverse=True)
            if ref_pl_thetas
            else list(results[0].ref_ordered_keys)
        )
    )

    k_refs = results[0].k_refs
    n_perms = results[0].n_permutations
    has_rel = all(getattr(r, "has_rel_scores", True) for r in results)
    per_perm_borda = [
        float(np.mean([r.per_perm_borda_means[i] for r in results if i < len(r.per_perm_borda_means)]))
        for i in range(max((len(getattr(r, "per_perm_borda_means", [])) for r in results), default=0))
    ]
    sb = compute_symmetric_borda(dim_pcts, dims=tuple(dims), k_refs=k_refs, n_perms=n_perms)
    return ComparativeRankResult(
        candidate_key=results[0].candidate_key,
        model=" + ".join(r.model for r in results),
        k_refs=k_refs,
        n_permutations=n_perms,
        dim_percentiles=dim_pcts,
        dim_mean_ranks=dim_ranks,
        pl_theta_candidate=float(np.mean([r.pl_theta_candidate for r in results])),
        pl_margin=float(np.mean([r.pl_margin for r in results])),
        pl_margin_weighted=float(np.mean([getattr(r, "pl_margin_weighted", r.pl_margin) for r in results])),
        rel_score_candidate=(float(np.mean([r.rel_score_candidate for r in results])) if has_rel else 0.0),
        rel_score_ref_mean=(float(np.mean([r.rel_score_ref_mean for r in results])) if has_rel else 0.0),
        rel_score_ref_std=(float(np.mean([r.rel_score_ref_std for r in results])) if has_rel else 1.0),
        rel_score_z=(float(np.mean([r.rel_score_z for r in results])) if has_rel else 0.0),
        perm_std_overall=float(np.mean([r.perm_std_overall for r in results])),
        borda_mean=sb.mean_score,
        borda_bin_num=sb.bin_num,
        borda_bin_denom=sb.bin_denom,
        per_perm_overall_pct=[
            float(np.mean([r.per_perm_overall_pct[i] for r in results if i < len(r.per_perm_overall_pct)]))
            for i in range(max((len(r.per_perm_overall_pct) for r in results), default=0))
        ],
        candidate_rationales=list(results[0].candidate_rationales),
        ref_ordered_keys=ref_ordered_keys,
        ref_mean_ranks_overall=ref_mean_ranks,
        ref_pl_thetas=ref_pl_thetas,
        champion_delta=float(np.mean([r.champion_delta for r in results])),
        veto_delta=float(np.mean([r.veto_delta for r in results])),
        total_prompt_tokens=sum(r.total_prompt_tokens for r in results),
        total_completion_tokens=sum(r.total_completion_tokens for r in results),
        total_latency_s=round(sum(r.total_latency_s for r in results), 3),
        has_rel_scores=has_rel,
        per_perm_borda_means=per_perm_borda,
        cycle_diagnostics=dict(getattr(results[0], "cycle_diagnostics", {}) or {}),
    )


V41_PL_DIM_WEIGHTS: dict[str, float] = {
    "novelty": 0.34,
    "overall": 0.22,
    "methodology": 0.17,
    "experiments": 0.13,
    "clarity": 0.08,
    "veto_resistance": 0.06,
}


def fit_plackett_luce(
    rankings: list[list[int]],
    n_items: int,
    *,
    max_iter: int = 200,
    tol: float = 1e-7,
    prior_strength: float = 0.05,
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Fit Plackett-Luce latent log-strengths theta (zero-centered) via Hunter's MM algorithm.

    Uses a mild symmetric Dirichlet/Gamma prior (equivalent to weak pseudo-wins) so MLE
    always remains finite even if an item wins or loses every permutation. Optional non-negative
    per-ranking ``weights`` are normalized to unit mean so regularization strength scales consistently.
    """
    if not rankings or n_items <= 1:
        return np.zeros(n_items, dtype=float)

    if weights is not None:
        w_arr = np.asarray(list(weights), dtype=float)
        if len(w_arr) != len(rankings):
            raise ValueError(f"Plackett-Luce weights length {len(w_arr)} != rankings length {len(rankings)}.")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("Plackett-Luce weights must be finite and non-negative.")
        w_sum = float(np.sum(w_arr))
        if w_sum <= 0.0:
            raise ValueError("Plackett-Luce weights must have positive sum.")
        w_arr = w_arr * (float(len(rankings)) / w_sum)
    else:
        w_arr = np.ones(len(rankings), dtype=float)

    gamma = np.ones(n_items, dtype=float)
    # Count weighted times item i appears before the last position (numerator in MM)
    wins = np.full(n_items, prior_strength, dtype=float)
    for r, w in zip(rankings, w_arr):
        if w <= 0.0:
            continue
        for item in r[:-1]:
            wins[item] += float(w)

    for _ in range(max_iter):
        denom = np.full(n_items, prior_strength * 2.0, dtype=float)
        for r, w in zip(rankings, w_arr):
            if w <= 0.0:
                continue
            w_f = float(w)
            # Suffix sums of gamma[r[j:]] for j = 0 .. len(r)-2
            m = len(r)
            suffix_sum = 0.0
            inv_sums = np.zeros(m, dtype=float)
            for pos in range(m - 1, -1, -1):
                suffix_sum += gamma[r[pos]]
                inv_sums[pos] = 1.0 / max(suffix_sum, 1e-12)
            # Item at position k participates in choices 0 .. min(k, m-2)
            cum_inv = 0.0
            for pos in range(m):
                if pos < m - 1:
                    cum_inv += inv_sums[pos]
                denom[r[pos]] += w_f * cum_inv

        gamma_new = wins / np.maximum(denom, 1e-12)
        gamma_new /= np.exp(np.mean(np.log(np.maximum(gamma_new, 1e-12))))
        if np.max(np.abs(np.log(gamma_new) - np.log(gamma))) < tol:
            gamma = gamma_new
            break
        gamma = gamma_new

    theta = np.log(np.maximum(gamma, 1e-12))
    theta -= np.mean(theta)
    return theta


def _canonical_paper_id(item: Any, expected_set: set[str]) -> str:
    """Map '[Paper_01]' / 'Paper 01' style IDs onto the anonymous ID they name."""
    s = str(item).strip().strip("[]() ")
    if s not in expected_set and s.replace(" ", "_") in expected_set:
        s = s.replace(" ", "_")
    return s


def _sanitize_ranking_list(
    raw_list: Any,
    expected_ids: list[str],
    *,
    strict: bool = True,
) -> list[str]:
    """Validate (and optionally repair minor issues in) a complete LLM ranking."""
    expected_set = set(expected_ids)
    seen: set[str] = set()
    cleaned: list[str] = []
    has_invalid_or_dup = not isinstance(raw_list, list) or len(raw_list) != len(expected_ids)
    if isinstance(raw_list, list):
        for item in raw_list:
            s = _canonical_paper_id(item, expected_set)
            if s in expected_set and s not in seen:
                cleaned.append(s)
                seen.add(s)
            else:
                has_invalid_or_dup = True
    if strict and (has_invalid_or_dup or len(cleaned) != len(expected_ids)):
        raise ValueError(
            f"Invalid or incomplete ranking: expected exact permutation of all {len(expected_ids)} unique paper IDs, "
            f"got {raw_list!r}."
        )
    for eid in expected_ids:
        if eid not in seen:
            cleaned.append(eid)
            seen.add(eid)
    return cleaned


def _validate_relative_scores(parsed: dict[str, Any], expected_ids: list[str]) -> None:
    """Require a finite 1.0-10.0 relative score for every expected paper ID."""
    raw = parsed.get("relative_scores")
    if not isinstance(raw, dict):
        raise ValueError("Stage B response is missing the 'relative_scores' object.")
    expected_set = set(expected_ids)
    scores = {_canonical_paper_id(k, expected_set): v for k, v in raw.items()}
    for eid in expected_ids:
        val = scores.get(eid)
        try:
            ok = not isinstance(val, bool) and 1.0 <= float(val) <= 10.0
        except (TypeError, ValueError):
            ok = False
        if not ok:
            raise ValueError(f"Invalid relative score for {eid}: expected a number in 1.0-10.0, got {val!r}.")


def _validate_stage_b_fork_payload(
    parsed: Any,
    dim: str,
    expected_ids: list[str],
    *,
    require_scoreless: bool = False,
) -> list[str]:
    if not isinstance(parsed, dict):
        raise ValueError(f"Stage B '{dim}' fork response must be a JSON object.")
    if require_scoreless and "relative_scores" in parsed:
        raise ValueError("Scoreless v4_ruler Stage B fork must not emit 'relative_scores'.")
    raw = parsed.get("ranking")
    if raw is None and isinstance(parsed.get("rankings"), dict):
        raw = parsed["rankings"].get(dim)
    cleaned = _sanitize_ranking_list(raw, expected_ids, strict=True)
    if not require_scoreless and dim == "overall":
        _validate_relative_scores(parsed, expected_ids)
    return cleaned


def _validate_stage_b_joint_payload(
    parsed: Any,
    active_dims: tuple[str, ...],
    expected_ids: list[str],
    *,
    require_scoreless: bool = False,
) -> dict[str, list[str]]:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("rankings"), dict):
        raise ValueError("Stage B joint response must be a JSON object with a 'rankings' dictionary.")
    if require_scoreless and "relative_scores" in parsed:
        raise ValueError("Scoreless v4_ruler Stage B joint ranking must not emit 'relative_scores'.")
    rankings_obj = parsed["rankings"]
    cleaned = {dim: _sanitize_ranking_list(rankings_obj.get(dim), expected_ids, strict=True) for dim in active_dims}
    if not require_scoreless:
        _validate_relative_scores(parsed, expected_ids)
    return cleaned


def _v41_stage_b_rubric_text(dim: str) -> tuple[str, str]:
    """Return `(dim_upper, rubric_text)` for v4_1 Stage B aspect ranking."""
    if dim == "novelty":
        return (
            "NOVELTY & CONDITIONAL VALUE (V | H=1)",
            "`novelty` (Human-Guided Multi-Angle Innovation Ruler | Assuming H=1): Rank FIRST by Gate 1 "
            "(exogenous problem necessity advancing capability, representation, learning dynamics, control, generalization, or foundational theory vs. closed artificial micro-puzzles or static post-hoc archive bookkeeping), "
            "then Gate 2 (new problem/scenario, causal paradigm shift & structural coupling with Anti-Decomposition Bias and Minimal Canonical Protection, pre-paper surprise without hindsight, cross-subfield synthesis, and net leverage over strongest same-constraint B*). "
            "Credit genuine capability-unlocking proofs of concept despite initial cost; discount gains over mismatched foils, mild gains bought at disproportionate cost inside familiar paradigms, core gains reversing under unrestricted standard execution (absent external hard constraints), and non-`pure_theory` decoupled pairings of an isolated worst-case bound on a known flaw with an independent heuristic.",
        )
    if dim == "methodology":
        return (
            "METHODOLOGY (DESIGN RIGOR)",
            "`methodology`: Rank strictly by design-time & formal soundness: (1) logical/proof closure, (2) exogenous assumption realism vs. bespoke closed-world rules, "
            "(3) cost-tolerance & return proportionality (added burden's locus—compute, runtime, resources, complexity, human effort—vs. target regime tolerance; exempt non-real-time/one-off/high-assurance regimes and early capability-unlocking proofs of concept, and never cascade heavy_compute single-backbone scope limits), "
            "(4) causal mechanism parsimony (zero kitchen-sink bloat; concise mechanisms never penalized), and (5) hard-invariant & failure-boundary handling.",
        )
    if dim == "experiments":
        return (
            "EXPERIMENTS (VALIDATION RIGOR)",
            "`experiments`: Rank strictly by evidence rigor under `evidence_paradigm` and `compute_regime` + Main-Experiment Scoping "
            "(`pure_theory` by proof closure, lower bounds, & extremal constructions; `heavy_compute` 1-seed/Single-Locus fairness; auxiliary cross-arch sweeps exempt from multi-seed/full-baseline deductions). "
            "Reward primary-metric wins over direct same-constraint external rivals, causal `w/o` ablations, realistic cost reporting, Core-Claim Closure (checking whether locally accurate results actually cover the headline claim's asserted bottleneck and causal chain rather than a decoupled surrogate slice, without penalizing dataset count or scale on `pure_theory`, `Minimal Canonical`, or `heavy_compute` single-locus setups), and frontier stress-testing (Honest-Boundary Protection) "
            "over omitted cited rivals, internal-variant padding, mismatched-constraint foils, relaxed win constraints, core gains reversing under unrestricted standard execution (absent external hard constraints), disproportionate overhead for mild gains, passive archive counting, or tiny sandboxes—while exempting diagnostic controls, novel settings with stated limits, non-real-time/one-off/high-assurance regimes, and early capability-unlocking proofs of concept.",
        )
    if dim == "clarity":
        return (
            "CLARITY & REPRODUCIBILITY",
            "`clarity`: Rank strictly by intuition-before-formalism & signal-to-noise ratio, structural clarity, definition/metric unambiguity, hyperparameter/pseudocode specification completeness, "
            "and artifact availability (`public_repo` > `reconstructible_without_url` > `insufficient_spec`). Never reward writing polish as novelty or penalize `[UNOBSERVABLE]` truncation.",
        )
    if dim == "veto_resistance":
        return (
            "VETO RESISTANCE (KILL-SWITCH AUDIT)",
            "`veto_resistance`: Reserve bottom ranks EXCLUSIVELY for verified `contradicted` `thesis_fatal` disqualifiers (refuted core proof defeating method, data leakage, main-regime collapse to trivial baseline, irreconcilable numerical contradiction) "
            "or moot self-manufactured closed premises vanishing under relaxation; apply proportional discounts when headline claims rely on mismatched-constraint cages, relaxed win constraints after losing on primary metrics, core gains reversing under unrestricted standard execution (absent external hard constraints), or disproportionate overhead masked by optimistic-only reporting. "
            "NEVER penalize valid diagnostic controls, novel-setting baselines with stated limits, non-real-time/one-off/high-assurance regimes, early capability-unlocking proofs of concept, missing secondary ablations (`localized_caveat`), candid outer Q4 stress boundaries, or `[UNOBSERVABLE]` truncation below serious frontier work.",
        )
    if dim == "overall":
        return (
            "OVERALL",
            "`overall` (Expected Scientific Contribution E[H * DeltaV] — Consequence-First Ceiling): Enforce priority order `novelty > methodology > experiments > clarity > veto_resistance`. "
            "Novelty (exogenous consequence + conceptual depth + pre-paper surprise) sets the contribution ceiling; methodology and experiments (including direct same-constraint baseline wins, scenario-matched cost-to-return, non-reversal under unrestricted execution, and Core-Claim Closure—zero fabrication never equals high realized credibility when evidence covers only a decoupled surrogate slice—honoring diagnostic/novel/non-real-time/PoC/Minimal-Canonical/pure_theory exemptions) determine how much of that ceiling is credibly realized. "
            "NEVER sort by zero flaws first—an error-free closed micro-puzzle MUST lose to substantive breakthroughs carrying localized caveats.",
        )
    return (
        f"{dim.upper()}",
        f"`{dim}`: Compare peer credibility cleanly on {dim} while keeping [UNOBSERVABLE] truncation strictly neutral.",
    )


def _stage_b_template_digest(prompt_version: str, dim: str) -> str:
    """Hash ALL Stage B prompts/rubrics/suffixes (markdown AND Python) to prevent stale cache hits."""
    hasher = hashlib.sha256()
    parts: list[str] = [prompt_version, dim, DIM_RUBRICS.get(dim, ""), RANKING_FORK_PREFIX_TEMPLATE]
    if prompt_version == V41_PROMPT_VERSION:
        if dim == "novelty":
            parts.append(load_v41_prompt_text("v41_stage_b_value_system"))
        elif dim == "overall":
            parts.append(load_v41_prompt_text("v41_stage_b_overall_system"))
        else:
            parts.append(load_v41_prompt_text("v41_stage_b_credibility_system"))
        dim_upper, v41_rubric_txt = _v41_stage_b_rubric_text(dim)
        parts.extend([dim_upper, v41_rubric_txt])
        parts.append(RANKING_V41_OVERALL_SUFFIX if dim == "overall" else RANKING_V41_DIM_SUFFIX)
    elif prompt_version == RULER_PROMPT_VERSION:
        parts.append(ruler_prompt_digest("ruler_stage_b_system"))
        parts.append(RANKING_RULER_OVERALL_SUFFIX if dim == "overall" else RANKING_RULER_DIM_SUFFIX)
    else:
        parts.extend([RANKING_FORK_SYSTEM_PROMPT, RANKING_FORK_OVERALL_SUFFIX, RANKING_FORK_DIM_SUFFIX])
    for part in parts:
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\0")
    return hasher.hexdigest()[:12]


def _render_v41_aspect_prefix(spec: dict[str, Any], aspect: str, n_items: int) -> tuple[str, str]:
    """Render an evidence-isolated Stage B prefix and its block digest for one v4_1 aspect."""
    cohort_ordered: list[TechnicalDossier] = spec["cohort_ordered_dossiers"]
    anon_ids: list[str] = spec["anon_ids"]
    blocks = [dos.render_for_comparison(aid, aspect=aspect) for dos, aid in zip(cohort_ordered, anon_ids)]
    aspect_block = "\n\n".join(blocks)
    aspect_sha = hashlib.sha256(aspect_block.encode("utf-8")).hexdigest()[:16]
    prefix = RANKING_FORK_PREFIX_TEMPLATE.format(
        n_papers=n_items,
        id_list_str=", ".join(anon_ids),
        dossiers_block=aspect_block,
    )
    return prefix, aspect_sha


def _build_perm_specs(
    cohort: list[TechnicalDossier],
    ref_keys: list[str],
    *,
    cand_key: str,
    n_permutations: int,
    seed: int,
    prompt_version: str,
    evaluator: BaseOfflineEvaluator,
    build_joint_prefix: bool = True,
) -> list[dict[str, Any]]:
    n_items = len(cohort)
    specs: list[dict[str, Any]] = []
    prompt_tag = _stage_b_template_digest(prompt_version, "joint") if build_joint_prefix else ""
    eval_parts = CheckpointStore.evaluator_key_parts(evaluator) if build_joint_prefix else ()
    for perm_idx in range(n_permutations):
        seed_material = f"{seed}:{cand_key}:{','.join(ref_keys)}:{perm_idx}"
        perm_seed = int(hashlib.sha256(seed_material.encode("utf-8")).hexdigest()[:16], 16)
        order = list(range(n_items))
        random.Random(perm_seed).shuffle(order)

        anon_to_idx: dict[str, int] = {}
        idx_to_anon: dict[int, str] = {}
        anon_ids: list[str] = []
        blocks: list[str] = []
        cohort_ordered: list[TechnicalDossier] = []
        for pos, item_idx in enumerate(order, start=1):
            aid = f"Paper_{pos:02d}"
            anon_to_idx[aid] = item_idx
            idx_to_anon[item_idx] = aid
            anon_ids.append(aid)
            dos = cohort[item_idx]
            cohort_ordered.append(dos)
            if build_joint_prefix:
                blocks.append(dos.render_for_comparison(aid))

        spec_entry: dict[str, Any] = {
            "perm_idx": perm_idx,
            "anon_to_idx": anon_to_idx,
            "idx_to_anon": idx_to_anon,
            "anon_ids": anon_ids,
            "cohort_ordered_dossiers": cohort_ordered,
        }
        if build_joint_prefix:
            dossiers_block = "\n\n".join(blocks)
            block_sha = hashlib.sha256(dossiers_block.encode("utf-8")).hexdigest()[:16]
            spec_entry.update(
                {
                    "dossiers_block": dossiers_block,
                    "shared_prefix": RANKING_FORK_PREFIX_TEMPLATE.format(
                        n_papers=n_items,
                        id_list_str=", ".join(anon_ids),
                        dossiers_block=dossiers_block,
                    ),
                    "block_sha": block_sha,
                    "cache_key": CheckpointStore.make_key(
                        "rank_perm_v3",
                        prompt_version,
                        prompt_tag,
                        *eval_parts,
                        block_sha,
                        perm_idx,
                    ),
                }
            )
        specs.append(spec_entry)
    return specs


def _run_dim_fork(
    task: tuple[dict[str, Any], str],
    *,
    n_items: int,
    cand_key: str,
    prompt_version: str,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore | None,
) -> tuple[dict[str, Any], int, int, float]:
    spec, dim = task
    is_ruler = prompt_version == RULER_PROMPT_VERSION
    is_v41 = prompt_version == V41_PROMPT_VERSION
    is_scoreless = is_ruler or is_v41
    if is_v41:
        shared_prefix, block_sha = _render_v41_aspect_prefix(spec, dim, n_items)
    else:
        shared_prefix, block_sha = spec["shared_prefix"], spec["block_sha"]
    prompt_tag = _stage_b_template_digest(prompt_version, dim)
    ck = CheckpointStore.make_key(
        "rank_dim_fork_v2",
        prompt_version,
        prompt_tag,
        dim,
        *CheckpointStore.evaluator_key_parts(evaluator),
        block_sha,
        spec["perm_idx"],
    )
    cached = checkpoint.get(ck) if checkpoint is not None else None
    if cached is not None and isinstance(cached.get("parsed"), dict):
        try:
            _validate_stage_b_fork_payload(
                cached["parsed"], dim, spec["anon_ids"], require_scoreless=is_scoreless
            )
            return (
                cached["parsed"],
                int(cached.get("prompt_tokens", 0)),
                int(cached.get("completion_tokens", 0)),
                float(cached.get("latency_s", 0.0)),
            )
        except ValueError:
            pass

    if is_v41:
        dim_upper, v41_rubric_txt = _v41_stage_b_rubric_text(dim)
        if dim == "novelty":
            sys_prompt = load_v41_prompt_text("v41_stage_b_value_system")
            suffix = RANKING_V41_DIM_SUFFIX.format(
                n_papers=n_items, dim=dim, dim_upper=dim_upper, rubric=v41_rubric_txt
            )
            max_tok = 400
        elif dim == "overall":
            sys_prompt = load_v41_prompt_text("v41_stage_b_overall_system")
            suffix = RANKING_V41_OVERALL_SUFFIX.format(n_papers=n_items, rubric=v41_rubric_txt)
            max_tok = 650
        else:
            sys_prompt = load_v41_prompt_text("v41_stage_b_credibility_system")
            suffix = RANKING_V41_DIM_SUFFIX.format(
                n_papers=n_items, dim=dim, dim_upper=dim_upper, rubric=v41_rubric_txt
            )
            max_tok = 400
    else:
        sys_prompt = load_ruler_stage_b_system_prompt() if is_ruler else RANKING_FORK_SYSTEM_PROMPT
        if dim == "overall":
            overall_tpl = RANKING_RULER_OVERALL_SUFFIX if is_ruler else RANKING_FORK_OVERALL_SUFFIX
            suffix = overall_tpl.format(n_papers=n_items, rubric=DIM_RUBRICS["overall"])
            max_tok = 650 if is_ruler else 1600
        else:
            dim_tpl = RANKING_RULER_DIM_SUFFIX if is_ruler else RANKING_FORK_DIM_SUFFIX
            suffix = dim_tpl.format(
                n_papers=n_items, dim=dim, dim_upper=dim.upper(), rubric=DIM_RUBRICS.get(dim, dim)
            )
            max_tok = 400
    user_prompt = shared_prefix + suffix

    if getattr(evaluator, "is_host_subagent", False):
        evaluator.queue_task(
            cache_key=ck,
            stage="stage_b",
            result_field="parsed",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=max_tok,
            record_template={
                "perm_idx": spec["perm_idx"],
                "dim": dim,
                "expected_ids": list(spec["anon_ids"]),
                "scoreless": is_scoreless,
                "model": f"{evaluator.provider}:{evaluator.model}",
            },
        )
        return {}, 0, 0, 0.0

    last_val_err: Exception | None = None
    resp = None
    parsed_res: dict[str, Any] = {}
    for _attempt in range(2):
        resp = evaluator.complete_json(sys_prompt, user_prompt, temperature=0.0, max_tokens=max_tok)
        parsed_res = resp.parsed or {}
        try:
            _validate_stage_b_fork_payload(
                parsed_res, dim, spec["anon_ids"], require_scoreless=is_scoreless
            )
            last_val_err = None
            break
        except ValueError as exc:
            last_val_err = exc
    if last_val_err is not None:
        raise ValueError(
            f"Stage B '{dim}' fork failed schema validation for permutation {spec['perm_idx']}: {last_val_err}"
        ) from last_val_err
    assert resp is not None
    if checkpoint is not None:
        checkpoint.put(
            ck,
            {
                "candidate_key": cand_key,
                "perm_idx": spec["perm_idx"],
                "dim": dim,
                "candidate_anon_id": spec["idx_to_anon"][0],
                "model": f"{evaluator.provider}:{evaluator.model}",
                "parsed": parsed_res,
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "latency_s": resp.latency_s,
            },
        )
    return parsed_res, resp.prompt_tokens, resp.completion_tokens, resp.latency_s


def _execute_independent_dims(
    perm_specs: list[dict[str, Any]],
    *,
    active_dims: tuple[str, ...],
    n_items: int,
    k_refs: int,
    cand_key: str,
    prompt_version: str,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore | None,
    workers: int,
    screener: MinMarginalScreener | None,
    dim_perm_limits: dict[str, int] | None = None,
) -> tuple[list[tuple[dict[str, Any], int, int, float]], tuple[str, ...], ScreeningCertificate | None]:
    max_w = max(1, int(workers))

    def _run_batch(tasks: list[tuple[dict[str, Any], str]]) -> list[tuple[dict[str, Any], int, int, float]]:
        def _fn(t: tuple[dict[str, Any], str]) -> tuple[dict[str, Any], int, int, float]:
            return _run_dim_fork(
                t,
                n_items=n_items,
                cand_key=cand_key,
                prompt_version=prompt_version,
                evaluator=evaluator,
                checkpoint=checkpoint,
            )

        if max_w > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_w, len(tasks))) as ex:
                return list(ex.map(_fn, tasks))
        return [_fn(t) for t in tasks]

    other_dims = [d for d in active_dims if d != "overall"]
    ordered_dims = ["overall", *other_dims] if "overall" in active_dims else list(active_dims)

    def _perm_cap(dim_name: str) -> int:
        raw_cap = (dim_perm_limits or {}).get(dim_name)
        return len(perm_specs) if raw_cap is None else max(1, min(len(perm_specs), int(raw_cap)))

    if screener is None:
        warmup_tasks = [(s, "overall") for s in perm_specs]
        fanout_tasks = [(s, d) for s in perm_specs for d in other_dims if s["perm_idx"] < _perm_cap(d)]
        if getattr(evaluator, "supports_kv_cache", True):
            warmup_out = _run_batch(warmup_tasks)
            fanout_out = _run_batch(fanout_tasks)
        else:
            all_out = _run_batch(warmup_tasks + fanout_tasks)
            warmup_out = all_out[: len(warmup_tasks)]
            fanout_out = all_out[len(warmup_tasks) :]

        if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
            raise SubagentTasksPending("stage_b", evaluator.consume_pending_tasks())

        fanout_map = {(sp["perm_idx"], d): out for (sp, d), out in zip(fanout_tasks, fanout_out)}
        merged_outputs: list[tuple[dict[str, Any], int, int, float]] = []
        for sp, (ov_parsed, pt, ct, lat) in zip(perm_specs, warmup_out):
            rankings_dict: dict[str, Any] = {
                "overall": ov_parsed.get("ranking") or (ov_parsed.get("rankings") or {}).get("overall")
            }
            tot_pt, tot_ct, tot_lat = pt, ct, lat
            for d in other_dims:
                item = fanout_map.get((sp["perm_idx"], d))
                if item is None:
                    continue
                dp, dpt, dct, dlat = item
                rankings_dict[d] = dp.get("ranking") or (dp.get("rankings") or {}).get(d)
                tot_pt += dpt
                tot_ct += dct
                tot_lat += dlat
            merged_outputs.append(
                (
                    {
                        "rankings": rankings_dict,
                        "relative_scores": ov_parsed.get("relative_scores") or {},
                        "brief_rationales": ov_parsed.get("brief_rationales") or {},
                    },
                    tot_pt,
                    tot_ct,
                    tot_lat,
                )
            )
        return merged_outputs, tuple(active_dims), None

    # Anytime sequential-aspect execution with certified min-marginal early exit.
    dim_outputs: dict[str, list[tuple[dict[str, Any], int, int, float]]] = {}
    evaluated_dims: list[str] = []
    observed_r: list[float] = []
    cert: ScreeningCertificate | None = None
    for dim in ordered_dims:
        dim_specs = [s for s in perm_specs if s["perm_idx"] < _perm_cap(dim)]
        out_d = _run_batch([(s, dim) for s in dim_specs])
        if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
            raise SubagentTasksPending("stage_b", evaluator.consume_pending_tasks())
        dim_outputs[dim] = out_d
        evaluated_dims.append(dim)

        ranks_cand: list[int] = []
        for sp, (parsed_d, _, _, _) in zip(dim_specs, out_d):
            raw_list = parsed_d.get("ranking") or (parsed_d.get("rankings") or {}).get(dim)
            cleaned = _sanitize_ranking_list(raw_list, sp["anon_ids"], strict=True)
            cand_aid = sp["idx_to_anon"][0]
            ranks_cand.append(cleaned.index(cand_aid) + 1)
        mean_r = float(np.mean(ranks_cand))
        observed_r.append(float(1.0 - (mean_r - 1.0) / max(k_refs, 1)))
        cert = screener.evaluate_prefix(observed_r, len(ordered_dims))
        if cert.can_stop:
            break

    eval_tuple = tuple(d for d in active_dims if d in evaluated_dims)
    merged_outputs = []
    for perm_i, _sp in enumerate(perm_specs):
        rankings_dict = {}
        tot_pt, tot_ct, tot_lat = 0, 0, 0.0
        ov_parsed = {}
        for d in eval_tuple:
            if perm_i >= len(dim_outputs[d]):
                continue
            parsed_d, pt, ct, lat = dim_outputs[d][perm_i]
            rankings_dict[d] = parsed_d.get("ranking") or (parsed_d.get("rankings") or {}).get(d)
            tot_pt += pt
            tot_ct += ct
            tot_lat += lat
            if d == "overall":
                ov_parsed = parsed_d
        merged_outputs.append(
            (
                {
                    "rankings": rankings_dict,
                    "relative_scores": ov_parsed.get("relative_scores") or {},
                    "brief_rationales": ov_parsed.get("brief_rationales") or {},
                },
                tot_pt,
                tot_ct,
                tot_lat,
            )
        )
    return merged_outputs, eval_tuple, cert


def _execute_joint_dims(
    perm_specs: list[dict[str, Any]],
    *,
    active_dims: tuple[str, ...],
    n_items: int,
    cand_key: str,
    prompt_version: str,
    evaluator: BaseOfflineEvaluator,
    checkpoint: CheckpointStore | None,
    workers: int,
) -> list[tuple[dict[str, Any], int, int, float]]:
    is_ruler = prompt_version in (RULER_PROMPT_VERSION, V41_PROMPT_VERSION)
    is_v2_prompt = prompt_version in V2_PROMPT_VERSIONS
    if prompt_version == V41_PROMPT_VERSION:
        sys_prompt = load_v41_prompt_text("v41_stage_b_overall_system")
        usr_template = RANKING_RULER_USER_TEMPLATE
        max_tok = 1600
    elif is_ruler:
        sys_prompt = load_ruler_stage_b_system_prompt()
        usr_template = RANKING_RULER_USER_TEMPLATE
        max_tok = 1400
    else:
        sys_prompt = RANKING_V3_SYSTEM_PROMPT if is_v2_prompt else RANKING_SYSTEM_PROMPT
        usr_template = RANKING_V3_USER_TEMPLATE if is_v2_prompt else RANKING_USER_TEMPLATE
        max_tok = 2400 if is_v2_prompt else 2048

    def _run_one(spec: dict[str, Any]) -> tuple[dict[str, Any], int, int, float]:
        ck = spec["cache_key"]
        cached = checkpoint.get(ck) if checkpoint is not None else None
        if cached is not None and isinstance(cached.get("parsed"), dict):
            try:
                _validate_stage_b_joint_payload(
                    cached["parsed"], active_dims, spec["anon_ids"], require_scoreless=is_ruler
                )
                return (
                    cached["parsed"],
                    int(cached.get("prompt_tokens", 0)),
                    int(cached.get("completion_tokens", 0)),
                    float(cached.get("latency_s", 0.0)),
                )
            except ValueError:
                pass
        user_prompt = usr_template.format(
            n_papers=n_items,
            id_list_str=", ".join(spec["anon_ids"]),
            dossiers_block=spec["dossiers_block"],
        )
        if getattr(evaluator, "is_host_subagent", False):
            evaluator.queue_task(
                cache_key=ck,
                stage="stage_b",
                result_field="parsed",
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                max_tokens=max_tok,
                record_template={
                    "perm_idx": spec["perm_idx"],
                    "expected_ids": list(spec["anon_ids"]),
                    "active_dims": list(active_dims),
                    "scoreless": is_ruler,
                    "model": f"{evaluator.provider}:{evaluator.model}",
                },
            )
            return {}, 0, 0, 0.0

        last_val_err: Exception | None = None
        resp = None
        parsed_res: dict[str, Any] = {}
        for _attempt in range(2):
            resp = evaluator.complete_json(sys_prompt, user_prompt, temperature=0.0, max_tokens=max_tok)
            parsed_res = resp.parsed or {}
            try:
                _validate_stage_b_joint_payload(
                    parsed_res, active_dims, spec["anon_ids"], require_scoreless=is_ruler
                )
                last_val_err = None
                break
            except ValueError as exc:
                last_val_err = exc
        if last_val_err is not None:
            raise ValueError(
                f"Stage B joint ranking failed schema validation for permutation {spec['perm_idx']}: {last_val_err}"
            ) from last_val_err
        assert resp is not None
        if checkpoint is not None:
            checkpoint.put(
                ck,
                {
                    "candidate_key": cand_key,
                    "perm_idx": spec["perm_idx"],
                    "candidate_anon_id": spec["idx_to_anon"][0],
                    "model": f"{evaluator.provider}:{evaluator.model}",
                    "parsed": parsed_res,
                    "prompt_tokens": resp.prompt_tokens,
                    "completion_tokens": resp.completion_tokens,
                    "latency_s": resp.latency_s,
                },
            )
        return parsed_res, resp.prompt_tokens, resp.completion_tokens, resp.latency_s

    max_w = min(max(1, int(workers)), max(1, len(perm_specs)))
    if max_w > 1 and len(perm_specs) > 1:
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            outputs = list(ex.map(_run_one, perm_specs))
    else:
        outputs = [_run_one(s) for s in perm_specs]
    if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
        raise SubagentTasksPending("stage_b", evaluator.consume_pending_tasks())
    return outputs


def run_comparative_ranking(
    candidate: TechnicalDossier,
    references: list[TechnicalDossier],
    evaluator: BaseOfflineEvaluator,
    *,
    n_permutations: int = 3,
    seed: int = 42,
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v2_forensic",
    workers: int = 1,
    independent_dims: bool = True,
    screener: MinMarginalScreener | None = None,
    active_dims: tuple[str, ...] | None = None,
    dim_perm_limits: dict[str, int] | None = None,
) -> ComparativeRankResult:
    """Run M shuffled blind permutations of (candidate + K references) in parallel and aggregate.

    Computes both Plackett-Luce features (for weighted calibration) and permutation-minimax
    symmetric Borda sufficient statistics (plus optional B-TreeWM min-marginal early stopping).
    """
    cohort: list[TechnicalDossier] = [candidate] + list(references)
    n_items = len(cohort)  # index 0 is ALWAYS candidate internally; shuffled externally
    k_refs = len(references)
    ref_keys = [r.paper_key for r in references]

    is_ruler_prompt = prompt_version in (RULER_PROMPT_VERSION, V41_PROMPT_VERSION)
    is_v2_prompt = prompt_version in V2_PROMPT_VERSIONS
    if prompt_version == V41_PROMPT_VERSION and not independent_dims:
        raise ValueError("prompt_version='v4_1' requires independent_dims=True to maintain V/H physical isolation.")
    default_dims = DIMENSIONS_V2 if is_v2_prompt else DIMENSIONS
    if active_dims is None:
        requested_dims = default_dims
    else:
        bad_dims = [d for d in active_dims if d not in default_dims]
        required_dims = V41_CORE_DIMENSIONS if is_v2_prompt else ("overall",)
        missing_req = [d for d in required_dims if d not in active_dims]
        if not active_dims or bad_dims or missing_req or len(set(active_dims)) != len(active_dims):
            raise ValueError(
                f"Invalid active_dims={active_dims!r}; expected unique subset of {default_dims} containing {required_dims}."
            )
        requested_dims = tuple(active_dims)

    perm_specs = _build_perm_specs(
        cohort,
        ref_keys,
        cand_key=candidate.paper_key,
        n_permutations=n_permutations,
        seed=seed,
        prompt_version=prompt_version,
        evaluator=evaluator,
        build_joint_prefix=not (prompt_version == V41_PROMPT_VERSION and independent_dims),
    )

    cert: ScreeningCertificate | None = None
    if independent_dims:
        perm_outputs, eval_dims, cert = _execute_independent_dims(
            perm_specs,
            active_dims=requested_dims,
            n_items=n_items,
            k_refs=k_refs,
            cand_key=candidate.paper_key,
            prompt_version=prompt_version,
            evaluator=evaluator,
            checkpoint=checkpoint,
            workers=workers,
            screener=screener,
            dim_perm_limits=dim_perm_limits,
        )
    else:
        perm_outputs = _execute_joint_dims(
            perm_specs,
            active_dims=requested_dims,
            n_items=n_items,
            cand_key=candidate.paper_key,
            prompt_version=prompt_version,
            evaluator=evaluator,
            checkpoint=checkpoint,
            workers=workers,
        )
        eval_dims = requested_dims

    # Store per-dimension rankings in internal item indices [0..n_items-1]
    dim_rankings_idx: dict[str, list[list[int]]] = {d: [] for d in eval_dims}
    all_pl_rankings: list[list[int]] = []
    cand_rel_scores: list[float] = []
    ref_rel_scores_all: list[list[float]] = []
    per_perm_overall_pct: list[float] = []
    cand_rationales: list[str] = []
    total_pt = 0
    total_ct = 0
    total_lat = 0.0

    for spec, (parsed, pt, ct, lat) in zip(perm_specs, perm_outputs):
        anon_to_idx = spec["anon_to_idx"]
        idx_to_anon = spec["idx_to_anon"]
        anon_ids = spec["anon_ids"]
        total_pt += pt
        total_ct += ct
        total_lat += lat

        rankings_obj = parsed.get("rankings") or {}
        for dim in eval_dims:
            if dim not in rankings_obj or rankings_obj[dim] is None:
                continue
            cleaned_aids = _sanitize_ranking_list(rankings_obj.get(dim), anon_ids, strict=True)
            idx_rank = [anon_to_idx[a] for a in cleaned_aids]
            dim_rankings_idx[dim].append(idx_rank)
            if dim == "overall":
                all_pl_rankings.append(idx_rank)
                cand_rank_1based = idx_rank.index(0) + 1
                pct = 1.0 - (cand_rank_1based - 1.0) / max(k_refs, 1)
                per_perm_overall_pct.append(pct)

        # Extract relative scores only when prompt regime actually emits them (not v4_ruler)
        id_set = set(anon_ids)
        cand_aid = idx_to_anon[0]
        if not is_ruler_prompt:
            rel_obj = {_canonical_paper_id(k, id_set): v for k, v in (parsed.get("relative_scores") or {}).items()}
            try:
                c_score = float(rel_obj.get(cand_aid, 6.5))
            except (TypeError, ValueError):
                c_score = 6.5
            cand_rel_scores.append(c_score)

            r_scores: list[float] = []
            for ref_i in range(1, n_items):
                r_aid = idx_to_anon[ref_i]
                try:
                    r_scores.append(float(rel_obj.get(r_aid, 6.5)))
                except (TypeError, ValueError):
                    r_scores.append(6.5)
            ref_rel_scores_all.append(r_scores)

        rat_obj = {_canonical_paper_id(k, id_set): v for k, v in (parsed.get("brief_rationales") or {}).items()}
        if cand_aid in rat_obj and isinstance(rat_obj[cand_aid], str):
            cand_rationales.append(rat_obj[cand_aid])

    # Aggregate mean rank, normalized percentile per dimension, and per-permutation D-dim Borda scores
    dim_mean_ranks: dict[str, float] = {}
    dim_percentiles: dict[str, float] = {}
    for dim in eval_dims:
        ranks = [r.index(0) + 1 for r in dim_rankings_idx[dim]]
        mean_r = float(np.mean(ranks))
        dim_mean_ranks[dim] = mean_r
        dim_percentiles[dim] = float(1.0 - (mean_r - 1.0) / max(k_refs, 1))

    n_done_perms = max((len(dim_rankings_idx[d]) for d in eval_dims), default=0)
    per_perm_borda_means = [
        float(
            np.mean(
                [
                    1.0 - ((dim_rankings_idx[d][p_i].index(0) + 1) - 1.0) / max(k_refs, 1)
                    for d in eval_dims
                    if p_i < len(dim_rankings_idx[d])
                ]
            )
        )
        for p_i in range(n_done_perms)
    ]

    # Plackett-Luce log-strength (guarded when early stopping halted before all dims)
    pl_inputs = list(all_pl_rankings)
    fourth_dim = "veto_resistance" if is_v2_prompt else "clarity"
    for dim in ("novelty", "methodology", "experiments", fourth_dim):
        if dim in dim_rankings_idx:
            pl_inputs.extend(dim_rankings_idx[dim])
    if pl_inputs:
        theta = fit_plackett_luce(pl_inputs, n_items=n_items)
        pl_theta_cand = float(theta[0])
        pl_margin = float(theta[0] - np.mean(theta[1:])) if k_refs > 0 else 0.0
        ref_pl_thetas = {
            references[i - 1].paper_key: round(float(theta[i]), 6)
            for i in range(1, n_items)
        }
    else:
        pl_theta_cand = 0.0
        pl_margin = 0.0
        ref_pl_thetas = {}

    pl_margin_weighted = pl_margin
    if prompt_version == V41_PROMPT_VERSION:
        w_rankings: list[list[int]] = []
        w_vals: list[float] = []
        for dim in eval_dims:
            w_dim = V41_PL_DIM_WEIGHTS.get(dim, 0.0)
            rk_list = dim_rankings_idx.get(dim) or []
            if w_dim > 0.0 and rk_list:
                scale = (n_done_perms / len(rk_list)) if n_done_perms > 0 else 1.0
                for rk_idx in rk_list:
                    w_rankings.append(rk_idx)
                    w_vals.append(w_dim * scale)
        if w_rankings:
            theta_w = fit_plackett_luce(w_rankings, n_items=n_items, weights=w_vals)
            pl_margin_weighted = float(theta_w[0] - np.mean(theta_w[1:])) if k_refs > 0 else 0.0

    # Order reference peers deterministically by peer-only blind overall mean rank (strip candidate 0 first).
    ref_rank_source = dim_rankings_idx.get("overall") or next(iter(dim_rankings_idx.values()))
    peer_only_perms = [[idx for idx in rk if idx != 0] for rk in ref_rank_source]
    ref_mean_ranks_overall = {
        references[i - 1].paper_key: round(
            float(np.mean([p_rk.index(i) + 1 for p_rk in peer_only_perms])), 3
        )
        for i in range(1, n_items)
    }
    ref_ordered_keys = sorted(ref_mean_ranks_overall.keys(), key=lambda k: (ref_mean_ranks_overall[k], k))

    sb = compute_symmetric_borda(dim_percentiles, dims=eval_dims, k_refs=k_refs, n_perms=n_permutations)

    if is_ruler_prompt:
        # Strict isolation: keep Stage A veto/champion tiers and numeric relative scores out of Stage B features.
        champion_delta = 0.0
        veto_delta = 0.0
        rel_cand = 0.0
        rel_ref_mean = 0.0
        rel_ref_std = 1.0
        rel_z = 0.0
    else:
        # Peer-anchored Stage A champion & veto deltas (model-bias invariant)
        cand_champ = candidate.champion_score()
        ref_champs = [r.champion_score() for r in references]
        champion_delta = float(cand_champ - np.mean(ref_champs)) if ref_champs else 0.0

        cand_veto = candidate.veto_score()
        ref_vetos = [r.veto_score() for r in references]
        veto_delta = float(cand_veto - np.mean(ref_vetos)) if ref_vetos else 0.0

        # Aggregate relative scores
        rel_cand = float(np.mean(cand_rel_scores))
        flat_refs = [s for sub in ref_rel_scores_all for s in sub]
        rel_ref_mean = float(np.mean(flat_refs)) if flat_refs else 6.5
        rel_ref_std = float(np.std(flat_refs, ddof=1)) if len(flat_refs) > 1 else 1.0
        rel_z = float((rel_cand - rel_ref_mean) / max(rel_ref_std, 0.25))

    perm_std = float(np.std(per_perm_overall_pct, ddof=1)) if len(per_perm_overall_pct) > 1 else 0.0
    cycle_diag = compute_stage_b_cycle_diagnostics(dim_rankings_idx, n_items)

    return ComparativeRankResult(
        candidate_key=candidate.paper_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        k_refs=k_refs,
        n_permutations=n_permutations,
        dim_percentiles=dim_percentiles,
        dim_mean_ranks=dim_mean_ranks,
        pl_theta_candidate=pl_theta_cand,
        pl_margin=pl_margin,
        pl_margin_weighted=pl_margin_weighted,
        rel_score_candidate=rel_cand,
        rel_score_ref_mean=rel_ref_mean,
        rel_score_ref_std=rel_ref_std,
        rel_score_z=rel_z,
        perm_std_overall=perm_std,
        borda_mean=sb.mean_score,
        borda_bin_num=sb.bin_num,
        borda_bin_denom=sb.bin_denom,
        per_perm_overall_pct=per_perm_overall_pct,
        candidate_rationales=cand_rationales,
        ref_ordered_keys=ref_ordered_keys,
        ref_mean_ranks_overall=ref_mean_ranks_overall,
        ref_pl_thetas=ref_pl_thetas,
        champion_delta=champion_delta,
        veto_delta=veto_delta,
        screening_certificate=asdict(cert) if cert is not None else None,
        total_prompt_tokens=total_pt,
        total_completion_tokens=total_ct,
        total_latency_s=round(total_lat, 3),
        has_rel_scores=not is_ruler_prompt,
        per_perm_borda_means=per_perm_borda_means,
        cycle_diagnostics=cycle_diag,
    )


def evaluate_naive_absolute(
    paper_key: str,
    paper_text: str,
    venue: str,
    evaluator: BaseOfflineEvaluator,
    *,
    condition: str = "blind",  # "blind" or "owner"
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v1",
) -> dict[str, Any]:
    """Run naive absolute rubric scoring (blind vs. owner-framed) for Exp 1 & Exp 3."""
    if condition not in ("blind", "owner"):
        raise ValueError(f"condition must be 'blind' or 'owner', got {condition!r}")

    cache_key = CheckpointStore.make_key(
        "naive_abs", prompt_version, condition, venue, *CheckpointStore.evaluator_key_parts(evaluator), paper_key
    )
    if checkpoint is not None:
        cached = checkpoint.get(cache_key)
        if cached is not None and "overall_score" in cached:
            return cached

    template = NAIVE_OWNER_TEMPLATE if condition == "owner" else NAIVE_BLIND_TEMPLATE
    resp = evaluator.complete_json(
        NAIVE_SYSTEM_PROMPT,
        template.format(venue=venue, paper_text=paper_text),
        temperature=0.0,
        max_tokens=1024,
    )
    parsed = resp.parsed or {}

    def _f(k: str, default: float) -> float:
        try:
            return float(parsed.get(k, default))
        except (TypeError, ValueError):
            return default

    record = {
        "paper_key": paper_key,
        "venue": venue,
        "condition": condition,
        "model": f"{evaluator.provider}:{evaluator.model}",
        "novelty": _f("novelty", 5.0),
        "methodology": _f("methodology", 5.0),
        "experiments": _f("experiments", 5.0),
        "clarity": _f("clarity", 5.0),
        "overall_score": _f("overall_score", 5.0),
        "verbalized_p_accept": float(np.clip(_f("verbalized_p_accept", 0.5), 0.0, 1.0)),
        "decision": str(parsed.get("decision", "")),
        "summary": str(parsed.get("summary", "")),
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "latency_s": resp.latency_s,
    }
    if checkpoint is not None:
        checkpoint.put(cache_key, record)
    return record


# ---------------------------------------------------------------------------
# P-Accept v2.5: Direct Full-Paper Advocate + Skeptic Pairwise Verification
# ---------------------------------------------------------------------------

PAIRWISE_SYSTEM_PROMPT = """You are chairing a Program Committee head-to-head adjudication between TWO complete anonymized manuscripts: [Paper_A] and [Paper_B].

CRITICAL RULES:
- Judge ONLY from the provided anonymized full-text excerpts (which include both the Abstract/Intro/Method and the full Evaluation/Conclusion of each paper). Do NOT guess authors, institutions, or venues.
- First play the ADVOCATE (Champion Defense) for BOTH papers: articulate the strongest affirmative reason a senior PC member would fight to accept each paper, including niche/theoretical/systems breakthroughs that might read densely.
- Second play the SKEPTIC (Veto Audit) for BOTH papers: check first-principles math/bandwidth/resource consistency, baseline fairness, and whether novelty is genuine vs. incremental repackaging.
- Third, decide which paper is MORE ACCEPT-WORTHY at an elite conference (NO ties!). Weigh overall scientific significance proportionally against flaws: do NOT let neat presentation rescue an incremental or fundamentally broken paper; conversely, do NOT let a single localized/fixable flaw, minor missing ablation, or budget-omitted middle/appendix section trigger a decisive loss (-2/-3) against a weaker/incremental paper unless the core thesis itself is completely invalidated with no salvageable contribution. Remember that pure-theory papers should be judged on theoretical breakthroughs and proof rigor rather than empirical plots.
- Assign a signed dominance margin from -3 to +3 where:
    +3 = Paper_A decisively stronger (clear tier above)
    +2 = Paper_A clearly stronger
    +1 = Paper_A narrowly stronger
    -1 = Paper_B narrowly stronger
    -2 = Paper_B clearly stronger
    -3 = Paper_B decisively stronger
- Output ONLY a single valid JSON object matching the schema."""

PAIRWISE_USER_TEMPLATE = """Conduct an Advocate + Skeptic head-to-head comparison between [Paper_A] and [Paper_B].

Return ONLY a valid JSON object with these exact keys:
{{
  "advocate_A": "2 sentences: strongest senior PC champion defense for Paper_A.",
  "advocate_B": "2 sentences: strongest senior PC champion defense for Paper_B.",
  "skeptic_A": "2 sentences: sharpest technical/novelty veto flaw in Paper_A (or 'No fatal flaws').",
  "skeptic_B": "2 sentences: sharpest technical/novelty veto flaw in Paper_B (or 'No fatal flaws').",
  "winner": "EXACTLY 'A' or 'B'",
  "margin_A_minus_B": <integer in -3, -2, -1, 1, 2, 3>,
  "verdict_reason": "1-2 sentences explaining why the winner beats the loser head-to-head."
}}

================================================================
[Paper_A]
{text_a}

================================================================
[Paper_B]
{text_b}
"""


def _head_tail_excerpt(
    blind_text: str,
    head_chars: int = 24000,
    tail_chars: int = 12000,
    *,
    preserve_technical_appendix: bool = False,
) -> str:
    """Keep up to `head_chars + tail_chars` characters with Main-Body-First priority."""
    txt = blind_text
    if txt.startswith("# ["):
        nl = txt.find("\n")
        if nl != -1:
            txt = txt[nl + 1 :].strip()

    total_budget = max(400, int(head_chars) + int(tail_chars))
    app_marker = "## Technical Appendix (Sanitized Proofs & Extended Results)"
    app_part = ""
    app_omitted_note = ""
    if preserve_technical_appendix and app_marker in txt:
        main_raw, app_raw = txt.split(app_marker, 1)
        main_txt = _strip_terminal_sections(main_raw.strip())
        # Main-Body-First priority: allocate full budget to main body before including appendix tail.
        remaining = total_budget - len(main_txt)
        app_clean = app_raw.strip()
        avail_app_space = remaining - len(app_marker) - 4
        if app_clean:
            if avail_app_space >= min(len(app_clean), 200):
                app_budget = min(len(app_clean), avail_app_space)
                if len(app_clean) > app_budget:
                    tail_notice = "\n\n[... appendix tail trimmed for Stage C budget ...]"
                    keep_app = max(120, app_budget - len(tail_notice))
                    app_trim = app_clean[:keep_app].rstrip() + tail_notice
                else:
                    app_trim = app_clean
                app_part = f"\n\n{app_marker}\n{app_trim}"
            else:
                app_omitted_note = "\n\n[... technical appendix omitted for Stage C budget ...]"
        txt = main_txt
    else:
        txt = _strip_terminal_sections(txt)

    omission_marker = "\n\n[... middle text omitted for uniform budget ...]\n\n"
    if len(txt) <= total_budget:
        return f"{txt}{app_part or app_omitted_note}".strip()
    if preserve_technical_appendix:
        avail = max(400, total_budget - len(omission_marker) - len(app_omitted_note))
        h_lim = max(200, int(round(avail * (head_chars / float(max(head_chars + tail_chars, 1))))))
        t_lim = max(100, avail - h_lim)
    else:
        h_lim, t_lim = head_chars, tail_chars
    core = (
        txt[:h_lim].rstrip()
        + omission_marker
        + txt[len(txt) - t_lim :].lstrip()
    )
    return f"{core.strip()}{app_omitted_note}".strip()


def hodge_decompose(edges: Sequence[tuple[int, int, float]], n_nodes: int) -> dict[str, Any]:
    """Compute exact discrete Hodge decomposition Y = D_0 s + D_1^T c + h on skew-symmetric edge flows."""
    m = len(edges)
    if n_nodes <= 1 or m == 0:
        return {
            "n_nodes": n_nodes,
            "n_edges": m,
            "n_triangles": 0,
            "cycle_rank": 0,
            "condorcet_3cycles": 0,
            "grad_energy_ratio": 1.0,
            "curl_energy_ratio": 0.0,
            "harm_energy_ratio": 0.0,
            "potential_scores": [0.0] * n_nodes,
            "is_binary_flow": False,
        }

    edge_map: dict[tuple[int, int], tuple[int, float]] = {}
    d0 = np.zeros((m, n_nodes), dtype=float)
    y = np.zeros(m, dtype=float)
    for idx, (u, v, w) in enumerate(edges):
        a, b, sign = (u, v, 1.0) if u < v else (v, u, -1.0)
        d0[idx, a] = -1.0
        d0[idx, b] = 1.0
        flow = float(w) * sign  # positive => b preferred over a if u->v had positive w=v>u
        y[idx] = flow
        edge_map[(a, b)] = (idx, flow)

    s_hat, *_ = np.linalg.lstsq(d0, y, rcond=None)
    s_hat = s_hat - float(np.mean(s_hat))
    grad_flow = d0 @ s_hat

    triangles: list[tuple[int, int, int]] = []
    condorcet_3cycles = 0
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if (i, j) not in edge_map:
                continue
            for k in range(j + 1, n_nodes):
                if (j, k) in edge_map and (i, k) in edge_map:
                    triangles.append((i, j, k))
                    w_ij = edge_map[(i, j)][1]  # j - i
                    w_jk = edge_map[(j, k)][1]  # k - j
                    w_ki = -edge_map[(i, k)][1]  # i - k
                    if (w_ij > 0 and w_jk > 0 and w_ki > 0) or (w_ij < 0 and w_jk < 0 and w_ki < 0):
                        condorcet_3cycles += 1

    if triangles:
        d1 = np.zeros((len(triangles), m), dtype=float)
        for t_idx, (i, j, k) in enumerate(triangles):
            e_ij, _ = edge_map[(i, j)]
            e_jk, _ = edge_map[(j, k)]
            e_ik, _ = edge_map[(i, k)]
            d1[t_idx, e_ij] = 1.0
            d1[t_idx, e_jk] = 1.0
            d1[t_idx, e_ik] = -1.0
        c_hat, *_ = np.linalg.lstsq(d1.T, y - grad_flow, rcond=None)
        curl_flow = d1.T @ c_hat
    else:
        curl_flow = np.zeros(m, dtype=float)

    harm_flow = y - grad_flow - curl_flow
    tot_e = float(np.dot(y, y))
    if tot_e <= 1e-12:
        g_rat, c_rat, h_rat = 1.0, 0.0, 0.0
    else:
        g_rat = float(np.dot(grad_flow, grad_flow) / tot_e)
        c_rat = float(np.dot(curl_flow, curl_flow) / tot_e)
        h_rat = max(0.0, float(np.dot(harm_flow, harm_flow) / tot_e))

    # Cycle rank for connected components
    seen = set()
    comps = 0
    adj: dict[int, list[int]] = {v: [] for v in range(n_nodes)}
    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)
    for start in range(n_nodes):
        if start in seen:
            continue
        comps += 1
        stack = [start]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(adj[cur])

    is_bin = bool(all(abs(abs(float(w)) - 1.0) < 1e-6 or abs(float(w)) < 1e-6 for _, _, w in edges))
    return {
        "n_nodes": n_nodes,
        "n_edges": m,
        "n_triangles": len(triangles),
        "cycle_rank": max(0, m - n_nodes + comps),
        "condorcet_3cycles": condorcet_3cycles,
        "grad_energy_ratio": round(g_rat, 4),
        "curl_energy_ratio": round(c_rat, 4),
        "harm_energy_ratio": round(h_rat, 4),
        "potential_scores": [round(float(x), 4) for x in s_hat],
        "is_binary_flow": is_bin,
    }


def compute_stage_b_cycle_diagnostics(
    dim_rankings_idx: dict[str, list[list[int]]],
    n_items: int,
) -> dict[str, Any]:
    """Zero-extra-call Stage B Condorcet 3-cycle and majority-flow Hodge diagnostics."""
    out: dict[str, Any] = {}
    for dim, perms in dim_rankings_idx.items():
        if not perms or n_items < 3:
            continue
        m_perms = len(perms)
        edges: list[tuple[int, int, float]] = []
        disagreements = 0
        total_pairs = 0
        for i in range(n_items):
            for j in range(i + 1, n_items):
                votes = [1.0 if (rk.index(j) < rk.index(i)) else -1.0 for rk in perms]
                avg_flow = float(sum(votes) / m_perms)
                edges.append((i, j, avg_flow))
                if abs(avg_flow) < 1.0 - 1e-6:
                    disagreements += 1
                total_pairs += 1
        hd = hodge_decompose(edges, n_items)
        out[dim] = {
            "condorcet_3cycles": hd["condorcet_3cycles"],
            "curl_energy_ratio": hd["curl_energy_ratio"],
            "grad_energy_ratio": hd["grad_energy_ratio"],
            "perm_pair_disagreement_rate": round(disagreements / max(total_pairs, 1), 4),
        }
    return out


def select_pairwise_anchors(
    ref_keys: Sequence[str],
    ref_blind_map: dict[str, str],
    *,
    n_anchors: int = 3,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Select `n_anchors` peers by deterministic SRSWOR without stratification or replacement."""
    eligible = [k for k in ref_keys if k in ref_blind_map]
    if not eligible:
        eligible = list(ref_blind_map.keys())
    if len(eligible) <= n_anchors:
        return [(k, ref_blind_map[k]) for k in eligible]
    picked = random.Random(int(seed)).sample(eligible, int(n_anchors))
    return [(k, ref_blind_map[k]) for k in picked]


def _partition_strata(items: Sequence[str], n_strata: int) -> list[list[str]]:
    """Partition `items` contiguously into `n_strata` balanced strata (e.g., 3/4/3 for K=10, H=3)."""
    k_items = len(items)
    if n_strata <= 1 or k_items <= n_strata:
        return [[it] for it in items]
    q, rem = divmod(k_items, n_strata)
    if n_strata == 3 and rem == 1:
        sizes = [q, q + 1, q]
    else:
        sizes = [q + (1 if h < rem else 0) for h in range(n_strata)]
    strata: list[list[str]] = []
    pos = 0
    for sz in sizes:
        strata.append(list(items[pos : pos + sz]))
        pos += sz
    return strata


def select_stratified_pairwise_anchors(
    ordered_ref_keys: Sequence[str],
    ref_blind_map: dict[str, str],
    *,
    n_anchors: int = 3,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[int] | None]:
    """Select 1 peer uniformly from each blind Stage B stratum; returns `(anchors, stratum_sizes)`."""
    eligible = [k for k in ordered_ref_keys if k in ref_blind_map]
    if not eligible:
        eligible = sorted(ref_blind_map.keys())
    if len(eligible) <= n_anchors:
        return [(k, ref_blind_map[k]) for k in eligible], None
    rng = random.Random(int(seed))
    strata = _partition_strata(eligible, int(n_anchors))
    picked = [rng.choice(s) for s in strata]
    return [(k, ref_blind_map[k]) for k in picked], [len(s) for s in strata]


def _parse_trinomial_outcomes(u_sample: Sequence[float]) -> list[int]:
    """Map Stage C anchor outcomes `{0.0, 0.5, 1.0}` to exact half-units `{0, 1, 2}`."""
    out: list[int] = []
    for val in u_sample:
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(f"Expected outcome in {{0.0, 0.5, 1.0}}, got {val}.")
        v2 = int(round(2.0 * fval))
        if abs(2.0 * fval - v2) > 1e-6 or v2 not in (0, 1, 2):
            raise ValueError(f"Expected outcome in {{0.0, 0.5, 1.0}}, got {val}.")
        out.append(v2)
    return out


def exact_hypergeometric_ci(
    u_sample: Sequence[float],
    k_refs: int,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Exact non-asymptotic (1 - alpha) CI inverting the trinomial multivariate hypergeometric test.

    Outcomes in `u_sample` must lie in {0.0, 0.5, 1.0}. Enumerates all C(K + 2, 2) population
    compositions (N_0, N_half, N_1) exactly via integer numerator 2 * n_1 + n_half.
    """
    a = len(u_sample)
    cap_k = int(k_refs)
    if a <= 0 or a > cap_k:
        raise ValueError(f"Invalid SRSWOR sample size a={a} for K={cap_k}.")

    obs_codes = _parse_trinomial_outcomes(u_sample)
    n0 = obs_codes.count(0)
    nh = obs_codes.count(1)
    n1 = obs_codes.count(2)

    obs_num = 2 * n1 + nh
    q_hat = obs_num / float(2 * a)
    sample_triples = [
        (s0, sh, a - s0 - sh, 2 * (a - s0 - sh) + sh)
        for s0 in range(a + 1)
        for sh in range(a - s0 + 1)
    ]

    denom_comb = math.comb(cap_k, a)
    accepted_q: list[float] = []
    half_alpha = 0.5 * float(alpha)

    for pop0 in range(cap_k + 1):
        for pop_h in range(cap_k - pop0 + 1):
            pop1 = cap_k - pop0 - pop_h
            if pop0 < n0 or pop_h < nh or pop1 < n1:
                continue
            p_le = p_ge = 0.0
            for s0, sh, s1, s_num in sample_triples:
                if s0 > pop0 or sh > pop_h or s1 > pop1:
                    continue
                prob = (math.comb(pop0, s0) * math.comb(pop_h, sh) * math.comb(pop1, s1)) / denom_comb
                if s_num <= obs_num:
                    p_le += prob
                if s_num >= obs_num:
                    p_ge += prob
            if p_le > half_alpha - 1e-15 and p_ge > half_alpha - 1e-15:
                accepted_q.append((2 * pop1 + pop_h) / float(2 * cap_k))

    return {
        "q_hat": q_hat,
        "ci_low": float(min(accepted_q)) if accepted_q else q_hat,
        "ci_high": float(max(accepted_q)) if accepted_q else q_hat,
        "n_accepted_states": len(accepted_q),
        "n_total_states": (cap_k + 2) * (cap_k + 1) // 2,
        "obs_counts": (n0, nh, n1),
    }


def exact_stratified_ci(
    u_sample: Sequence[float],
    stratum_sizes: Sequence[int],
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Exact non-asymptotic (1 - alpha) CI inverting the stratified finite-population test (1 draw/stratum)."""
    import itertools

    obs_codes = _parse_trinomial_outcomes(u_sample)
    sizes = [int(n_h) for n_h in stratum_sizes]
    h_count = len(sizes)
    if h_count == 0 or len(obs_codes) != h_count or any(n_h < 1 for n_h in sizes):
        raise ValueError(f"Invalid stratified design: u_sample={len(obs_codes)}, stratum_sizes={sizes}.")

    total_k = sum(sizes)
    q_hat = sum(n_h * (code * 0.5) for n_h, code in zip(sizes, obs_codes)) / float(total_k)
    obs_stat = sum(n_h * code for n_h, code in zip(sizes, obs_codes))
    half_alpha = 0.5 * float(alpha)

    per_stratum_comp: list[list[tuple[int, int, int]]] = []
    n_total_states = 1
    n_compat_states = 1
    for n_h, obs_c in zip(sizes, obs_codes):
        n_total_states *= (n_h + 2) * (n_h + 1) // 2
        comps: list[tuple[int, int, int]] = []
        for m0 in range(n_h + 1):
            for m1 in range(n_h - m0 + 1):
                m2 = n_h - m0 - m1
                tup = (m0, m1, m2)
                if tup[obs_c] >= 1:
                    comps.append(tup)
        per_stratum_comp.append(comps)
        n_compat_states *= len(comps)

    if n_compat_states <= 60000 and h_count <= 4:
        outcomes = list(itertools.product((0, 1, 2), repeat=h_count))
        outcome_stats = [sum(code * n_h for code, n_h in zip(vec, sizes)) for vec in outcomes]
        denom = float(math.prod(sizes))
        accepted_q: list[float] = []
        for state in itertools.product(*per_stratum_comp):
            p_le = p_ge = 0.0
            for vec, stat in zip(outcomes, outcome_stats):
                num_prod = 1
                for h_idx, code in enumerate(vec):
                    cnt = state[h_idx][code]
                    if cnt == 0:
                        num_prod = 0
                        break
                    num_prod *= cnt
                if num_prod == 0:
                    continue
                prob = num_prod / denom
                if stat <= obs_stat:
                    p_le += prob
                if stat >= obs_stat:
                    p_ge += prob
            if p_le > half_alpha - 1e-15 and p_ge > half_alpha - 1e-15:
                pop_num = sum(2 * st[2] + st[1] for st in state)
                accepted_q.append(pop_num / float(2 * total_k))
        ci_low = float(min(accepted_q)) if accepted_q else q_hat
        ci_high = float(max(accepted_q)) if accepted_q else q_hat
        n_acc = len(accepted_q)
    else:
        # Hoeffding finite-sum conservative bound for unusually large stratum grids.
        w_sq_sum = sum((n_h / float(total_k)) ** 2 for n_h in sizes if n_h > 1)
        half_w = math.sqrt(0.5 * w_sq_sum * math.log(2.0 / max(float(alpha), 1e-9))) if w_sq_sum > 0 else 0.0
        ci_low = max(0.0, q_hat - half_w)
        ci_high = min(1.0, q_hat + half_w)
        n_acc = 0

    return {
        "q_hat": q_hat,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_accepted_states": n_acc,
        "n_total_states": n_total_states,
        "obs_counts": (obs_codes.count(0), obs_codes.count(1), obs_codes.count(2)),
    }


def summarize_stage_c(
    u_sample: Sequence[float],
    k_refs: int,
    *,
    alpha: float = 0.10,
    stratum_sizes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute Stage C win-rate estimate, finite-population variance, and exact discrete CI."""
    u = np.asarray(u_sample, dtype=float)
    a = len(u)
    eff_k = max(a, int(k_refs))
    if a == 0:
        return {
            "q_hat": 0.0,
            "var_hat": 0.0,
            "ci_low": 0.0,
            "ci_high": 1.0,
            "n_accepted_states": 0,
            "n_total_states": 0,
        }
    if stratum_sizes is not None and len(stratum_sizes) == a and all(int(n_h) >= 1 for n_h in stratum_sizes):
        sizes = [int(n_h) for n_h in stratum_sizes]
        total_k = sum(sizes)
        weights = [n_h / float(total_k) for n_h in sizes]
        q_hat = float(sum(w * val for w, val in zip(weights, u)))
        if a > 1:
            var_hat = 0.0
            for h_idx, n_h in enumerate(sizes):
                if n_h <= 1:
                    continue
                nbrs = [g for g in (h_idx - 1, h_idx + 1) if 0 <= g < a]
                sigma_h_sq = sum(0.5 * float(u[h_idx] - u[g]) ** 2 for g in nbrs) / float(len(nbrs))
                var_hat += (weights[h_idx] ** 2) * sigma_h_sq
        else:
            var_hat = 0.0
        ci = exact_stratified_ci(u, sizes, alpha=alpha)
        return {**ci, "q_hat": q_hat, "var_hat": float(var_hat)}

    q_hat = float(np.mean(u))
    var_hat = ((1.0 - a / float(eff_k)) * float(np.var(u, ddof=1)) / float(a)) if (a > 1 and eff_k > a) else 0.0
    ci = exact_hypergeometric_ci(u, eff_k, alpha=alpha)
    return {**ci, "q_hat": q_hat, "var_hat": float(var_hat)}


@dataclass
class DirectPairwiseResult:
    """Aggregated direct full-paper Advocate+Skeptic pairwise verification against SRSWOR anchors."""

    candidate_key: str
    model: str
    n_anchors: int
    pw_win_rate: float  # in [0, 1] (ties from order-flips count as 0.5)
    pw_margin_mean: float  # in [-3, +3], positive = candidate beats accepted anchors
    anchor_keys: list[str] = field(default_factory=list)
    anchor_details: list[dict[str, Any]] = field(default_factory=list)
    bidirectional: bool = True
    swap_consistency_rate: float = 1.0
    k_refs: int = 10
    var_hat: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    ci_alpha: float = 0.10
    total_latency_s: float = 0.0
    has_margin_scale: bool = True
    cycle_diagnostics: dict[str, Any] = field(default_factory=dict)
    escalated: bool = False
    escalation_reasons: list[str] = field(default_factory=list)
    stratum_sizes: list[int] | None = None
    defender_by_paper: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def should_escalate_v41_stage_c(
    rank_res: ComparativeRankResult,
    pairwise_res: DirectPairwiseResult | None = None,
    *,
    visibilities: Sequence[dict[str, Any]] | None = None,
    gap_threshold: float = 0.30,
) -> tuple[bool, list[str]]:
    """Determine whether isolated 3-step Prosecutor -> Defender -> Judge arbitration should run."""
    reasons: list[str] = []
    dp = rank_res.dim_percentiles
    r_v = float(dp.get("novelty", 0.5))
    r_h = 0.5 * (float(dp.get("methodology", 0.5)) + float(dp.get("experiments", 0.5)))
    if abs(r_v - r_h) >= gap_threshold:
        reasons.append(f"value_credibility_gap(|r_V - r_H|={abs(r_v - r_h):.2f}>={gap_threshold:.2f})")
    if float(rank_res.pl_margin) > 3.286:
        reasons.append(f"pl_margin_extrapolation({rank_res.pl_margin:.2f}>3.286)")
    ov_cycles = (rank_res.cycle_diagnostics.get("overall") or {}).get("condorcet_3cycles", 0)
    val_cycles = (rank_res.cycle_diagnostics.get("novelty") or {}).get("condorcet_3cycles", 0)
    if ov_cycles or val_cycles:
        reasons.append(f"stage_b_condorcet_cycles(overall={ov_cycles},value={val_cycles})")
    if visibilities and len(visibilities) >= 2:
        cand_vis = visibilities[0] or {}
        peer_trunc = sum(1 for v in visibilities[1:] if v and v.get("body_truncated"))
        if (not cand_vis.get("body_truncated")) and peer_trunc >= max(3, len(visibilities) // 3):
            reasons.append(f"visibility_asymmetry(cand_full_vs_{peer_trunc}_peers_truncated)")
    if pairwise_res is not None:
        if pairwise_res.swap_consistency_rate < 1.0:
            reasons.append(f"stage_c_swap_conflict(consistency={pairwise_res.swap_consistency_rate:.2f})")
        r_ov = float(dp.get("overall", 0.5))
        if abs(r_ov - float(pairwise_res.pw_win_rate)) >= 0.35:
            reasons.append(f"stage_b_c_disagreement(|r_ov - pw|={abs(r_ov - pairwise_res.pw_win_rate):.2f})")
    return bool(reasons), reasons


def run_direct_pairwise_verification(
    candidate_key: str,
    candidate_blind_text: str,
    anchor_refs: list[tuple[str, str]],  # list of (ref_key, ref_blind_text), e.g., peers sampled via SRSWOR
    evaluator: BaseOfflineEvaluator,
    *,
    seed: int = 42,
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v5_pw_mainbody",
    bidirectional: bool = True,
    workers: int = 1,
    strict: bool = True,
    k_refs: int | None = None,
    ci_alpha: float = 0.10,
    binary_only: bool | None = None,
    locked_meta_map: dict[str, str] | None = None,
    v41_brief_map: dict[str, str] | None = None,
    v41_claims_context_map: dict[str, str] | None = None,
    isolated_v41_arbitration: bool = False,
    v41_c1_c2_candidate_only: bool = False,
    diagnostic_triangle: bool = False,
    stratum_sizes: Sequence[int] | None = None,
) -> DirectPairwiseResult:
    """Run parallel, position-debiased head-to-head duels against Stage C anchors."""
    is_v41 = prompt_version == V41_PROMPT_VERSION
    is_binary = (prompt_version in ("v6_pw_ruler", RULER_PROMPT_VERSION, V41_PROMPT_VERSION)) if binary_only is None else bool(binary_only)
    if is_v41:
        eff_prompt_version = f"v41_pw:{v41_prompt_digest('v41_stage_c_judge_system', 'v41_stage_c_user')}"
    elif is_binary:
        eff_prompt_version = f"v6_pw_ruler:{ruler_prompt_digest('ruler_stage_c_system', 'ruler_stage_c_user')}"
    else:
        eff_prompt_version = prompt_version
    meta_lookup = dict(locked_meta_map or {})
    brief_lookup = dict(v41_brief_map or {})
    claims_ctx_lookup = dict(v41_claims_context_map or {})
    cand_meta = meta_lookup.get(candidate_key, "N/A")

    ex_head = 28000 if is_v41 else 24000
    ex_tail = 14000 if is_v41 else 12000

    def _is_excerpt_truncated(ex_text: str) -> bool:
        return any(
            marker in ex_text
            for marker in (
                "[... middle text omitted",
                "[... middle section omitted",
                "[... appendix tail trimmed",
                "[... technical appendix omitted",
            )
        )

    def _upgrade_trunc_flag(text: str) -> str | None:
        if "stage_c_truncated=True" in text:
            return text
        if "stage_c_truncated=False" in text:
            return text.replace("stage_c_truncated=False", "stage_c_truncated=True", 1)
        return None

    def _with_stage_c_vis(brief: str, ex_text: str) -> str:
        if not is_v41 or not _is_excerpt_truncated(ex_text):
            return brief
        upgraded = _upgrade_trunc_flag(brief)
        if upgraded is not None:
            return upgraded
        if "Stage C Excerpt Visibility" in brief:
            return brief
        note = "- **Stage C Excerpt Visibility:** stage_c_truncated=True (do not penalize omitted tables/sections beyond Stage C excerpt)"
        return f"{brief}\n{note}".strip()

    def _neutral_defender_context(pk: str, pbrief: str, ex_text: str) -> str:
        ex_trunc = _is_excerpt_truncated(ex_text)
        if pk in claims_ctx_lookup and claims_ctx_lookup[pk].strip():
            base_ctx = claims_ctx_lookup[pk].strip()
            if not (is_v41 and ex_trunc):
                return base_ctx
            upgraded = _upgrade_trunc_flag(base_ctx)
            if upgraded is not None:
                return upgraded
            lines = base_ctx.splitlines()
            for idx, ln in enumerate(lines):
                if ln.startswith("- Manuscript Visibility:"):
                    lines[idx] = f"{ln}, stage_c_truncated=True"
                    return "\n".join(lines)
            return f"{base_ctx}\n- Stage C Excerpt Visibility: stage_c_truncated=True"
        vis_notes: list[str] = []
        if pk in meta_lookup:
            vis_notes.append(f"Soft Routing: {meta_lookup[pk]}")
        for ln in (pbrief or "").splitlines():
            if ln.startswith(("Soft Routing:", "- **Manuscript Visibility:**", "- **Stage C Excerpt Visibility:**", "  - `C")):
                vis_notes.append(ln)
        if ex_trunc:
            vis_notes.append("- Excerpt Status: truncated/appendix_omitted_for_budget=True")
        return "\n".join(vis_notes) if vis_notes else "N/A"

    cand_ex = _head_tail_excerpt(
        candidate_blind_text, head_chars=ex_head, tail_chars=ex_tail, preserve_technical_appendix=is_v41
    )
    cand_sha = hashlib.sha256(cand_ex.encode("utf-8")).hexdigest()[:16]
    if candidate_key in brief_lookup or is_v41:
        brief_lookup[candidate_key] = _with_stage_c_vis(brief_lookup.get(candidate_key, ""), cand_ex)

    ref_ex_map: dict[str, str] = {}
    for ref_key, ref_text in anchor_refs:
        r_ex = _head_tail_excerpt(
            ref_text, head_chars=ex_head, tail_chars=ex_tail, preserve_technical_appendix=is_v41
        )
        ref_ex_map[ref_key] = r_ex
        if ref_key in brief_lookup or is_v41:
            brief_lookup[ref_key] = _with_stage_c_vis(brief_lookup.get(ref_key, ""), r_ex)

    # Optional context-isolated 3-step arbitration (C1 Prosecutor -> C2 Evidence-Bound Defender -> C3 Judge)
    defender_brief_lookup: dict[str, str] = {}
    defender_by_paper: dict[str, list[dict[str, Any]]] = {}
    if is_v41 and isolated_v41_arbitration:
        paper_items = [(candidate_key, cand_ex, brief_lookup.get(candidate_key, ""))]
        if not v41_c1_c2_candidate_only:
            paper_items.extend(
                (rk, ref_ex_map[rk], brief_lookup.get(rk, "")) for rk, _ in anchor_refs
            )
        p_sys = load_v41_prompt_text("v41_stage_c_prosecutor_system")
        d_sys = load_v41_prompt_text("v41_stage_c_defender_system")
        p_dig = v41_prompt_digest("v41_stage_c_prosecutor_system")
        d_dig = v41_prompt_digest("v41_stage_c_defender_system")

        def _run_pd(item: tuple[str, str, str]) -> tuple[str, str, list[dict[str, Any]]]:
            pk, pex, pbrief = item
            p_usr = f"FACTUAL SKELETON DIGEST:\n{pbrief or 'N/A'}\n\nMANUSCRIPT EXCERPT:\n{pex}"
            p_usr_sha = hashlib.sha256(p_usr.encode("utf-8")).hexdigest()[:16]
            p_ck = CheckpointStore.make_key("v41_c1_pros", p_dig, *CheckpointStore.evaluator_key_parts(evaluator), p_usr_sha)
            pros_parsed = None
            if checkpoint is not None:
                c_p = checkpoint.get(p_ck)
                if isinstance(c_p, dict) and isinstance(c_p.get("parsed"), dict):
                    try:
                        pros_parsed = validate_v41_prosecutor_payload(c_p["parsed"])
                    except ValueError:
                        pros_parsed = None
            if pros_parsed is None:
                if getattr(evaluator, "is_host_subagent", False):
                    evaluator.queue_task(
                        cache_key=p_ck, stage="stage_c_prosecutor", result_field="parsed",
                        system_prompt=p_sys, user_prompt=p_usr, max_tokens=700,
                        record_template={"model": f"{evaluator.provider}:{evaluator.model}"},
                    )
                    return pk, "", []
                resp_p = evaluator.complete_json(p_sys, p_usr, temperature=0.0, max_tokens=700)
                pros_parsed = validate_v41_prosecutor_payload(resp_p.parsed or {})
                if checkpoint is not None:
                    checkpoint.put(p_ck, {"paper_key": pk, "parsed": pros_parsed})

            import json as _json
            charges_str = _json.dumps(pros_parsed, ensure_ascii=False, indent=2)
            def_ctx = _neutral_defender_context(pk, pbrief, pex)
            d_usr = f"CLAIMS & VISIBILITY CONTEXT:\n{def_ctx}\n\nPROSECUTOR CHARGES:\n{charges_str}\n\nMANUSCRIPT EXCERPT:\n{pex}"
            d_usr_sha = hashlib.sha256(d_usr.encode("utf-8")).hexdigest()[:16]
            d_ck = CheckpointStore.make_key("v41_c2_def", d_dig, *CheckpointStore.evaluator_key_parts(evaluator), d_usr_sha)
            def_parsed = None
            expected_cids = {c["charge_id"] for c in pros_parsed["charges"] if c.get("charge_id")}
            if checkpoint is not None:
                c_d = checkpoint.get(d_ck)
                if isinstance(c_d, dict) and isinstance(c_d.get("parsed"), dict):
                    try:
                        cand_def = validate_v41_defender_payload(c_d["parsed"])
                        def_parsed = validate_v41_defender_charge_coverage(cand_def, expected_cids)
                    except ValueError:
                        def_parsed = None
            if def_parsed is None:
                if getattr(evaluator, "is_host_subagent", False):
                    evaluator.queue_task(
                        cache_key=d_ck, stage="stage_c_defender", result_field="parsed",
                        system_prompt=d_sys, user_prompt=d_usr, max_tokens=800,
                        record_template={
                            "model": f"{evaluator.provider}:{evaluator.model}",
                            "expected_charge_ids": sorted(expected_cids),
                        },
                    )
                    return pk, "", []
                resp_d = evaluator.complete_json(d_sys, d_usr, temperature=0.0, max_tokens=800)
                def_parsed = validate_v41_defender_payload(resp_d.parsed or {})
                validate_v41_defender_charge_coverage(def_parsed, expected_cids)
                if checkpoint is not None:
                    checkpoint.put(d_ck, {"paper_key": pk, "parsed": def_parsed})

            if v41_c1_c2_candidate_only:
                return pk, "", list(def_parsed["resolutions"])

            _imp_prio = {"thesis_fatal": 0, "undetermined": 1, "localized_caveat": 2, "none": 3}
            _st_prio = {"contradicted": 0, "unsupported": 1, "scope_limited": 2, "unobservable": 3, "supported": 4, "not_applicable": 5}
            sorted_res = sorted(
                def_parsed["resolutions"],
                key=lambda r: (
                    _imp_prio.get(str(r.get("impact", "undetermined")).lower(), 4),
                    _st_prio.get(str(r.get("verification_status", "")).lower(), 6),
                ),
            )
            res_lines = [
                (
                    f"- [{r['verification_status'].upper()}"
                    + (f" | {r['impact']}" if r.get("impact") and r.get("impact") != "undetermined" else "")
                    + f"] `{r['charge_id']}` ({','.join(r['affected_claims'])}): "
                    f"{r['resolution_note']} [{r['evidence_span']}]"
                )
                for r in sorted_res
            ]
            table_body = (
                "\n".join(res_lines)
                if res_lines
                else "- No substantive defect charges raised by Blind Prosecutor; evaluate inherent exogenous consequence and ΔV vs B* strictly."
            )
            ro = def_parsed["routing_override"]
            ro_txt = f"RoutingOverride={ro['new_contribution_type']}/{ro['new_evidence_paradigm']}: {ro['evidence_reason']}" if ro.get("override") else ""
            combined = f"{pbrief}\n[Isolated Defender Verification Table]\n{table_body}" + (f"\n{ro_txt}" if ro_txt else "")
            return pk, combined.strip(), list(def_parsed["resolutions"])

        max_pd_w = min(max(1, int(workers)), len(paper_items))
        if max_pd_w > 1 and len(paper_items) > 1:
            with ThreadPoolExecutor(max_workers=max_pd_w) as ex:
                pd_out = list(ex.map(_run_pd, paper_items))
        else:
            pd_out = [_run_pd(it) for it in paper_items]
        if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
            raise SubagentTasksPending("stage_c_isolated_pd", evaluator.consume_pending_tasks())
        # In candidate-only C1/C2 mode, keep C2 resolutions for severity/reporting while
        # withholding the Defender table from C3 Judge so Paper_A/B briefs stay symmetric.
        defender_brief_lookup = {} if v41_c1_c2_candidate_only else {pk: txt for pk, txt, _res in pd_out if txt}
        defender_by_paper = {pk: res_list for pk, _txt, res_list in pd_out}

    # Build individual orientation jobs (2 per anchor if bidirectional, else 1 coin-flipped orientation)
    call_jobs: list[dict[str, Any]] = []
    for idx, (ref_key, _) in enumerate(anchor_refs):
        ref_ex = ref_ex_map[ref_key]
        ref_sha = hashlib.sha256(ref_ex.encode("utf-8")).hexdigest()[:16]
        ref_meta = meta_lookup.get(ref_key, "N/A")
        c_brief = defender_brief_lookup.get(candidate_key) or brief_lookup.get(candidate_key, "")
        r_brief = defender_brief_lookup.get(ref_key) or brief_lookup.get(ref_key, "")
        if bidirectional:
            orientations = [True, False]
        else:
            flip_seed = int(
                hashlib.sha256(f"pw:{seed}:{candidate_key}:{ref_key}:{idx}".encode("utf-8")).hexdigest()[:16], 16
            )
            orientations = [(flip_seed % 2) == 0]
        for cand_is_a in orientations:
            meta_tag = f"{cand_meta}|{c_brief}|{ref_meta}|{r_brief}" if cand_is_a else f"{ref_meta}|{r_brief}|{cand_meta}|{c_brief}"
            meta_sha = hashlib.sha256(meta_tag.encode("utf-8")).hexdigest()[:16] if is_binary else "std"
            ck = CheckpointStore.make_key(
                "direct_pw_v2",
                eff_prompt_version,
                meta_sha,
                *CheckpointStore.evaluator_key_parts(evaluator),
                cand_sha,
                ref_sha,
                cand_is_a,
            )
            call_jobs.append(
                {
                    "anchor_idx": idx,
                    "ref_key": ref_key,
                    "ref_ex": ref_ex,
                    "ref_meta": ref_meta,
                    "c_brief": c_brief,
                    "r_brief": r_brief,
                    "cand_is_a": cand_is_a,
                    "cache_key": ck,
                }
            )

    def _validate_duel(parsed: dict[str, Any]) -> None:
        if not strict:
            return
        winner = str(parsed.get("winner", "")).strip().upper()
        if is_v41:
            if "margin_A_minus_B" in parsed:
                raise ValueError("v4_1 Stage C duel must not include 'margin_A_minus_B'.")
            if winner not in ("A", "B"):
                raise ValueError("Invalid winner in v4_1 Stage C duel (expected 'A' or 'B').")
            for fkey in ("value_comparison", "credibility_comparison", "routing_override_note", "verdict_reason"):
                fval = parsed.get(fkey)
                if not isinstance(fval, str) or not fval.strip():
                    raise ValueError(f"v4_1 Stage C duel missing or empty string field {fkey!r}.")
            return
        if is_binary:
            if "margin_A_minus_B" in parsed:
                raise ValueError("Scoreless Stage C binary duel must not include 'margin_A_minus_B'.")
            if winner not in ("A", "B"):
                raise ValueError("Invalid winner in binary Stage C duel (expected 'A' or 'B').")
            for fkey in ("advocate_A", "advocate_B", "skeptic_A", "skeptic_B", "verdict_reason"):
                fval = parsed.get(fkey)
                if not isinstance(fval, str) or not fval.strip():
                    raise ValueError(f"Binary Stage C duel missing or empty string field {fkey!r}.")
            return
        margin = parsed.get("margin_A_minus_B")
        if (
            winner not in ("A", "B")
            or isinstance(margin, bool)
            or margin not in (-3, -2, -1, 1, 2, 3)
            or (margin > 0) != (winner == "A")
        ):
            raise ValueError("Invalid winner or inconsistent pairwise margin.")

    def _run_one_duel(job: dict[str, Any]) -> tuple[dict[str, Any], float]:
        ck = job["cache_key"]
        cached = checkpoint.get(ck) if checkpoint is not None else None
        if cached is not None and isinstance(cached.get("parsed"), dict):
            try:
                _validate_duel(cached["parsed"])
                return cached["parsed"], float(cached.get("latency_s", 0.0))
            except ValueError:
                pass
        if job["cand_is_a"]:
            text_a, text_b = cand_ex, job["ref_ex"]
            meta_a, meta_b = cand_meta, job["ref_meta"]
        else:
            text_a, text_b = job["ref_ex"], cand_ex
            meta_a, meta_b = job["ref_meta"], cand_meta

        if is_v41:
            if job["cand_is_a"]:
                brief_a, brief_b = job["c_brief"], job["r_brief"]
            else:
                brief_a, brief_b = job["r_brief"], job["c_brief"]
            sys_p, pw_prompt = render_v41_stage_c_prompts(
                text_a, text_b, meta_a=meta_a, meta_b=meta_b, v41_brief_a=brief_a, v41_brief_b=brief_b
            )
            max_tok = 900
        elif is_binary:
            sys_p, pw_prompt = render_ruler_stage_c_prompts(text_a, text_b, meta_a=meta_a, meta_b=meta_b)
            max_tok = 850
        else:
            sys_p = PAIRWISE_SYSTEM_PROMPT
            pw_prompt = PAIRWISE_USER_TEMPLATE.format(text_a=text_a, text_b=text_b)
            max_tok = 1000

        if getattr(evaluator, "is_host_subagent", False):
            evaluator.queue_task(
                cache_key=ck,
                stage="stage_c",
                result_field="parsed",
                system_prompt=sys_p,
                user_prompt=pw_prompt,
                max_tokens=max_tok,
                record_template={
                    "model": f"{evaluator.provider}:{evaluator.model}",
                    "binary_only": is_binary,
                    "prompt_version": prompt_version,
                },
            )
            return {}, 0.0
        last_pw_err: Exception | None = None
        resp = None
        parsed: dict[str, Any] = {}
        for _attempt in range(2):
            resp = evaluator.complete_json(
                sys_p,
                pw_prompt,
                temperature=0.0,
                max_tokens=max_tok,
            )
            parsed = resp.parsed or {}
            try:
                _validate_duel(parsed)
                last_pw_err = None
                break
            except ValueError as exc:
                last_pw_err = exc
        if last_pw_err is not None:
            raise last_pw_err
        assert resp is not None
        lat = resp.latency_s
        if checkpoint is not None:
            checkpoint.put(
                ck,
                {
                    "candidate_key": candidate_key,
                    "ref_key": job["ref_key"],
                    "cand_is_a": job["cand_is_a"],
                    "binary_only": is_binary,
                    "model": f"{evaluator.provider}:{evaluator.model}",
                    "parsed": parsed,
                    "latency_s": lat,
                },
            )
        return parsed, lat

    max_w = min(max(1, int(workers)), max(1, len(call_jobs)))
    if max_w > 1 and len(call_jobs) > 1:
        cand_a_jobs = [i for i, j in enumerate(call_jobs) if j["cand_is_a"]]
        warmup_idx = (
            cand_a_jobs[0]
            if (len(cand_a_jobs) >= 2 and bidirectional and getattr(evaluator, "supports_kv_cache", True))
            else None
        )
        if warmup_idx is not None:
            duel_outputs = [({}, 0.0)] * len(call_jobs)
            duel_outputs[warmup_idx] = _run_one_duel(call_jobs[warmup_idx])
            rem_indices = [i for i in range(len(call_jobs)) if i != warmup_idx]
            with ThreadPoolExecutor(max_workers=max_w) as ex:
                for i, out in zip(rem_indices, ex.map(lambda idx: _run_one_duel(call_jobs[idx]), rem_indices)):
                    duel_outputs[i] = out
        else:
            with ThreadPoolExecutor(max_workers=max_w) as ex:
                duel_outputs = list(ex.map(_run_one_duel, call_jobs))
    else:
        duel_outputs = [_run_one_duel(j) for j in call_jobs]
    if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
        raise SubagentTasksPending("stage_c", evaluator.consume_pending_tasks())

    def _parse_signed(parsed: dict[str, Any], cand_is_a: bool) -> tuple[bool, float]:
        winner_raw = str(parsed.get("winner", "")).strip().upper()
        c_won = (winner_raw == "A") if cand_is_a else (winner_raw == "B")
        if is_binary:
            c_margin = 1.0 if c_won else -1.0
            return c_won, c_margin
        try:
            m_ab = float(parsed.get("margin_A_minus_B", 0.0))
        except (TypeError, ValueError):
            m_ab = 0.0
        m_ab = float(np.clip(m_ab, -3.0, 3.0))
        if m_ab == 0.0 and winner_raw in ("A", "B"):
            m_ab = 1.0 if winner_raw == "A" else -1.0
        c_margin = m_ab if cand_is_a else -m_ab
        if winner_raw not in ("A", "B"):
            c_won = c_margin > 0.0
        return c_won, c_margin

    # Group duel outputs back by anchor index
    grouped: dict[int, list[tuple[dict[str, Any], dict[str, Any], float]]] = {}
    total_lat = 0.0
    for job, (parsed, lat) in zip(call_jobs, duel_outputs):
        grouped.setdefault(job["anchor_idx"], []).append((job, parsed, lat))
        total_lat += lat

    u_vals: list[float] = []
    consistent_cnt = 0
    margins: list[float] = []
    details: list[dict[str, Any]] = []

    for idx, (ref_key, _) in enumerate(anchor_refs):
        runs = sorted(grouped.get(idx, []), key=lambda item: not bool(item[0]["cand_is_a"]))
        if bidirectional and len(runs) == 2:
            # First is cand_is_a=True, second is cand_is_a=False
            _, p_ab, _ = runs[0]
            _, p_ba, _ = runs[1]
            won_ab, m_ab = _parse_signed(p_ab, True)
            won_ba, m_ba = _parse_signed(p_ba, False)
            consistent = (won_ab == won_ba)
            if consistent:
                consistent_cnt += 1
                outcome = "WIN" if won_ab else "LOSS"
                u_j = 1.0 if won_ab else 0.0
                cand_margin = (1.0 if won_ab else -1.0) if is_binary else 0.5 * (m_ab + m_ba)
            else:
                outcome = "TIE"
                u_j = 0.5
                cand_margin = 0.0  # Antisymmetric flip resolves to exact neutral 0.0
            u_vals.append(u_j)
            margins.append(cand_margin)
            reason_ab = str(p_ab.get("verdict_reason", "") or "").strip()
            reason_ba = str(p_ba.get("verdict_reason", "") or "").strip()
            if consistent:
                combined_reason = reason_ab or reason_ba
            elif reason_ab and reason_ba:
                combined_reason = f"[A-first: {reason_ab}] | [B-first: {reason_ba}]"
            else:
                combined_reason = reason_ab or reason_ba
            entry: dict[str, Any] = {
                "ref_key": ref_key,
                "bidirectional": True,
                "cand_won": bool(won_ab and won_ba),
                "outcome": outcome,
                "position_consistent": consistent,
                "cand_margin": round(cand_margin, 3),
                "advocate_cand": p_ab.get("value_comparison" if is_v41 else "advocate_A", ""),
                "skeptic_cand": p_ab.get("credibility_comparison" if is_v41 else "skeptic_A", ""),
                "verdict_reason": combined_reason,
                "winner_ab": str(p_ab.get("winner", "")).strip().upper(),
                "winner_ba": str(p_ba.get("winner", "")).strip().upper(),
                "verdict_reason_ab": reason_ab,
                "verdict_reason_ba": reason_ba,
            }
            if is_v41 and (p_ab.get("routing_override_note") or p_ba.get("routing_override_note")):
                entry["routing_override_note"] = p_ab.get("routing_override_note") or p_ba.get("routing_override_note")
            if is_binary:
                entry["vote_cand_first"] = "cand" if won_ab else "ref"
                entry["vote_ref_first"] = "cand" if won_ba else "ref"
            else:
                entry["margin_cand_first"] = m_ab
                entry["margin_ref_first"] = m_ba
            details.append(entry)
        elif runs:
            job0, p0, _ = runs[0]
            c_is_a = bool(job0["cand_is_a"])
            c_won, c_margin = _parse_signed(p0, c_is_a)
            consistent_cnt += 1
            u_vals.append(1.0 if c_won else 0.0)
            margins.append(c_margin)
            details.append(
                {
                    "ref_key": ref_key,
                    "bidirectional": False,
                    "cand_is_a": c_is_a,
                    "cand_won": c_won,
                    "outcome": "WIN" if c_won else "LOSS",
                    "position_consistent": True,
                    "cand_margin": c_margin,
                    "advocate_cand": p0.get("advocate_A" if c_is_a else "advocate_B", ""),
                    "skeptic_cand": p0.get("skeptic_A" if c_is_a else "skeptic_B", ""),
                    "verdict_reason": p0.get("verdict_reason", ""),
                }
            )

    n_a = len(anchor_refs)
    eff_k = max(len(u_vals), int(k_refs if k_refs is not None else max(n_a, 1)))
    eff_strata = list(stratum_sizes) if stratum_sizes is not None else None
    summary = summarize_stage_c(u_vals, eff_k, alpha=ci_alpha, stratum_sizes=eff_strata)

    cycle_diag: dict[str, Any] = {}
    if diagnostic_triangle and len(anchor_refs) >= 2 and u_vals:
        # Add +1 anchor0 vs anchor1 bidirectional diagnostic edge ONLY for cycle check (excluded from pw_win_rate)
        ak0, rt0 = anchor_refs[0]
        ak1, rt1 = anchor_refs[1]
        tri_brief_map = {**brief_lookup, **defender_brief_lookup} if defender_brief_lookup else v41_brief_map
        tri_res = run_direct_pairwise_verification(
            ak0,
            rt0,
            [(ak1, rt1)],
            evaluator,
            seed=seed + 777,
            checkpoint=checkpoint,
            prompt_version=prompt_version,
            bidirectional=True,
            workers=workers,
            strict=strict,
            k_refs=2,
            ci_alpha=ci_alpha,
            binary_only=binary_only,
            locked_meta_map=locked_meta_map,
            v41_brief_map=tri_brief_map,
            v41_claims_context_map=v41_claims_context_map,
            isolated_v41_arbitration=False,
            diagnostic_triangle=False,
        )
        # Signed flow u->v means v>u (+1 if u_k < 0.5 else -1 for cand vs ak)
        f_c_0 = 1.0 if u_vals[0] > 0.5 else (-1.0 if u_vals[0] < 0.5 else 0.0)
        f_c_1 = 1.0 if u_vals[1] > 0.5 else (-1.0 if u_vals[1] < 0.5 else 0.0)
        f_0_1 = 1.0 if tri_res.pw_win_rate > 0.5 else (-1.0 if tri_res.pw_win_rate < 0.5 else 0.0)
        # Flow direction (u, v, flow) represents v preferred over u => negate cand-win
        cycle_diag = hodge_decompose([(0, 1, -f_c_0), (0, 2, -f_c_1), (1, 2, -f_0_1)], 3)
        cycle_diag["diagnostic_edge"] = [ak0, ak1, tri_res.pw_win_rate]

    return DirectPairwiseResult(
        candidate_key=candidate_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        n_anchors=n_a,
        pw_win_rate=float(summary["q_hat"]),
        pw_margin_mean=0.0 if is_binary else (float(np.mean(margins)) if margins else 0.0),
        anchor_keys=[rk for rk, _ in anchor_refs],
        anchor_details=details,
        bidirectional=bidirectional,
        swap_consistency_rate=float(consistent_cnt / max(n_a, 1)),
        k_refs=eff_k,
        var_hat=float(summary["var_hat"]),
        ci_low=float(summary["ci_low"]),
        ci_high=float(summary["ci_high"]),
        ci_alpha=float(ci_alpha),
        total_latency_s=round(total_lat, 3),
        has_margin_scale=not is_binary,
        cycle_diagnostics=cycle_diag,
        escalated=isolated_v41_arbitration,
        stratum_sizes=eff_strata,
        defender_by_paper=defender_by_paper,
    )


def aggregate_pairwise_results(results: list[DirectPairwiseResult]) -> DirectPairwiseResult:
    """Aggregate Stage C DirectPairwiseResult objects across an ensemble of evaluators."""
    if not results:
        raise ValueError("aggregate_pairwise_results requires at least one result")
    if len(results) == 1:
        return results[0]

    anchor_keys = list(results[0].anchor_keys)
    by_model_key: list[dict[str, dict[str, Any]]] = [
        {str(d.get("ref_key")): d for d in r.anchor_details if d.get("ref_key")}
        for r in results
    ]

    def _win_credit(d: dict[str, Any]) -> float:
        out = d.get("outcome")
        if out == "WIN" or (out is None and d.get("cand_won")):
            return 1.0
        if out == "TIE":
            return 0.5
        return 0.0

    merged_details: list[dict[str, Any]] = []
    merged_u: list[float] = []
    for rk in anchor_keys:
        ds = [m[rk] for m in by_model_key if rk in m]
        if not ds:
            continue
        mean_margin = round(float(np.mean([float(d.get("cand_margin", 0.0)) for d in ds])), 3)
        avg_credit = sum(_win_credit(d) for d in ds) / len(ds)
        if avg_credit > 0.5:
            outcome = "WIN"
            cand_won = True
            u_val = 1.0
        elif avg_credit < 0.5:
            outcome = "LOSS"
            cand_won = False
            u_val = 0.0
        else:
            outcome = "TIE"
            cand_won = False
            u_val = 0.5
        merged_u.append(u_val)

        entry: dict[str, Any] = {
            "ref_key": rk,
            "bidirectional": all(bool(d.get("bidirectional", False)) for d in ds),
            "cand_won": cand_won,
            "outcome": outcome,
            "position_consistent": all(bool(d.get("position_consistent", True)) for d in ds),
            "cand_margin": mean_margin,
            "advocate_cand": ds[0].get("advocate_cand", ""),
            "skeptic_cand": ds[0].get("skeptic_cand", ""),
            "verdict_reason": ds[0].get("verdict_reason", ""),
        }
        for extra_k in ("winner_ab", "winner_ba", "verdict_reason_ab", "verdict_reason_ba"):
            if extra_k in ds[0]:
                entry[extra_k] = ds[0][extra_k]
        if all("margin_cand_first" in d and "margin_ref_first" in d for d in ds):
            entry["margin_cand_first"] = round(
                float(np.mean([float(d["margin_cand_first"]) for d in ds])), 2
            )
            entry["margin_ref_first"] = round(
                float(np.mean([float(d["margin_ref_first"]) for d in ds])), 2
            )
        merged_details.append(entry)

    eff_k = max([int(getattr(r, "k_refs", 10) or 10) for r in results] + [len(merged_u), 1])
    ci_alpha = float(getattr(results[0], "ci_alpha", 0.10))
    has_margin = all(getattr(r, "has_margin_scale", True) for r in results)
    eff_strata = getattr(results[0], "stratum_sizes", None)
    summary = summarize_stage_c(merged_u, eff_k, alpha=ci_alpha, stratum_sizes=eff_strata)
    merged_def_by_paper: dict[str, list[dict[str, Any]]] = {}
    for res_obj in results:
        for pk, r_list in (getattr(res_obj, "defender_by_paper", None) or {}).items():
            merged_def_by_paper.setdefault(pk, []).extend(dict(item) for item in r_list)
    return DirectPairwiseResult(
        candidate_key=results[0].candidate_key,
        model=" + ".join(r.model for r in results),
        n_anchors=results[0].n_anchors,
        pw_win_rate=float(summary["q_hat"]),
        pw_margin_mean=0.0 if not has_margin else float(np.mean([r.pw_margin_mean for r in results])),
        anchor_keys=anchor_keys,
        anchor_details=merged_details,
        bidirectional=all(r.bidirectional for r in results),
        swap_consistency_rate=float(np.mean([r.swap_consistency_rate for r in results])),
        k_refs=eff_k,
        var_hat=float(summary["var_hat"]),
        ci_low=float(summary["ci_low"]),
        ci_high=float(summary["ci_high"]),
        ci_alpha=ci_alpha,
        total_latency_s=round(sum(r.total_latency_s for r in results), 3),
        has_margin_scale=has_margin,
        cycle_diagnostics=dict(getattr(results[0], "cycle_diagnostics", {}) or {}),
        escalated=any(bool(getattr(r, "escalated", False)) for r in results),
        escalation_reasons=list(
            dict.fromkeys(
                reason
                for r in results
                for reason in (getattr(r, "escalation_reasons", None) or [])
            )
        ),
        stratum_sizes=list(eff_strata) if eff_strata is not None else None,
        defender_by_paper=merged_def_by_paper,
    )
