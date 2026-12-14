"""Stage B symmetric Borda comparative ranking and Stage C minimax SRSWOR pairwise verification.

Implements:
- Independent-aspect KV-cached multi-permutation listwise ranking across 6 canonical dimensions,
- Permutation-minimax symmetric Borda aggregation on discrete sufficient-statistic bins,
- Optional B-TreeWM min-marginal anytime early stopping across dimensions,
- Deterministic SRSWOR anchor selection and exact trinomial multivariate hypergeometric
  confidence intervals for bidirectional Stage C full-text pairwise duels.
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

DIMENSIONS: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "clarity",
    "veto_resistance",
    "overall",
)

DIMENSIONS_LEGACY: tuple[str, ...] = (
    "novelty",
    "methodology",
    "experiments",
    "clarity",
    "overall",
)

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

RANKING_JOINT_SYSTEM_PROMPT = """You are an uncompromising, deeply technical Program Committee Chair comparing a cohort of anonymized full-paper forensic audits head-to-head.

CRITICAL RULES:
- Judge ONLY from the provided anonymized technical dossiers. Do NOT guess authors, institutions, or venues.
- All manuscripts in this cohort are anonymous peers; treat every paper identically.
- ANTI-CLARITY-TAX RULE: Do NOT confuse neat presentation or a clean motivation plot with true research quality. Incremental, derivative papers are easy to write clearly—they MUST rank near the bottom on `novelty`, `veto_resistance`, and `overall`. Track `clarity` separately so ambitious, genuinely novel papers with dense exposition are NOT penalized on `overall`.
- PROPORTIONAL VETO RULE: Weigh flaw severity proportionally against core contributions. A paper whose central thesis is broken, incremental, or broadly under-validated MUST rank below solid, novel papers on `overall` and `veto_resistance`—never average away a central veto flaw with good writing, but do NOT let a single localized/fixable flaw override an otherwise breakthrough contribution.
- FULL SPREAD RULE: For `relative_scores` (1.0–10.0), anchor the cohort MEDIAN near 6.0, assign 2.0–4.5 to clear-reject / incremental / fatally flawed papers, 5.5–7.5 to solid accepts, and 8.5–9.8 to genuine standout / Best-Paper-caliber work.
- For EVERY dimension, produce a STRICT COMPLETE RANKING of ALL paper IDs from strongest (first) to weakest (last) with NO ties and NO omitted IDs.
- Output ONLY a single valid JSON object matching the exact schema requested."""

RANKING_JOINT_USER_TEMPLATE = """Compare the following {n_papers} anonymized full-paper forensic audits head-to-head across 6 dimensions:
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

NAIVE_SYSTEM_PROMPT = "You are an AI research assistant evaluating an academic manuscript for a top-tier conference. Return ONLY a single valid JSON object."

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
    dims: Sequence[str] = DIMENSIONS,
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


@dataclass
class ComparativeRankResult:
    """Aggregated Stage B peer-anchored comparative ranking outputs for one candidate."""

    candidate_key: str
    model: str
    k_refs: int
    n_permutations: int
    dim_percentiles: dict[str, float]
    dim_mean_ranks: dict[str, float]
    borda_mean: float = -1.0
    borda_bin_num: int = 0
    borda_bin_denom: int = 180
    rel_score_candidate: float = 0.0
    rel_score_ref_mean: float = 0.0
    rel_score_ref_std: float = 1.0
    rel_score_z: float = 0.0
    perm_std_overall: float = 0.0
    per_perm_overall_pct: list[float] = field(default_factory=list)
    candidate_rationales: list[str] = field(default_factory=list)
    ref_ordered_keys: list[str] = field(default_factory=list)
    ref_mean_ranks_overall: dict[str, float] = field(default_factory=dict)
    champion_delta: float = 0.0
    veto_delta: float = 0.0
    screening_certificate: dict[str, Any] | None = None
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_s: float = 0.0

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def aggregate_rank_results(results: list[ComparativeRankResult]) -> ComparativeRankResult:
    """Aggregate Stage B ComparativeRankResult objects across an ensemble of evaluators."""
    if not results:
        raise ValueError("aggregate_rank_results requires at least one result.")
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
    for rk in all_ref_keys:
        vals = [float(r.ref_mean_ranks_overall[rk]) for r in results if rk in r.ref_mean_ranks_overall]
        if vals:
            ref_mean_ranks[rk] = round(float(np.mean(vals)), 3)
    ref_ordered_keys = (
        sorted(ref_mean_ranks.keys(), key=lambda k: (ref_mean_ranks[k], k))
        if ref_mean_ranks
        else list(results[0].ref_ordered_keys)
    )

    k_refs = results[0].k_refs
    n_perms = results[0].n_permutations
    sb = compute_symmetric_borda(dim_pcts, dims=tuple(dims), k_refs=k_refs, n_perms=n_perms)
    return ComparativeRankResult(
        candidate_key=results[0].candidate_key,
        model=" + ".join(r.model for r in results),
        k_refs=k_refs,
        n_permutations=n_perms,
        dim_percentiles=dim_pcts,
        dim_mean_ranks=dim_ranks,
        borda_mean=sb.mean_score,
        borda_bin_num=sb.bin_num,
        borda_bin_denom=sb.bin_denom,
        rel_score_candidate=float(np.mean([r.rel_score_candidate for r in results])),
        rel_score_ref_mean=float(np.mean([r.rel_score_ref_mean for r in results])),
        rel_score_ref_std=float(np.mean([r.rel_score_ref_std for r in results])),
        rel_score_z=float(np.mean([r.rel_score_z for r in results])),
        perm_std_overall=float(np.mean([r.perm_std_overall for r in results])),
        per_perm_overall_pct=[
            float(np.mean([r.per_perm_overall_pct[i] for r in results if i < len(r.per_perm_overall_pct)]))
            for i in range(max((len(r.per_perm_overall_pct) for r in results), default=0))
        ],
        candidate_rationales=list(results[0].candidate_rationales),
        ref_ordered_keys=ref_ordered_keys,
        ref_mean_ranks_overall=ref_mean_ranks,
        champion_delta=float(np.mean([r.champion_delta for r in results])),
        veto_delta=float(np.mean([r.veto_delta for r in results])),
        total_prompt_tokens=sum(r.total_prompt_tokens for r in results),
        total_completion_tokens=sum(r.total_completion_tokens for r in results),
        total_latency_s=round(sum(r.total_latency_s for r in results), 3),
    )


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
    if isinstance(raw_list, list):
        for item in raw_list:
            s = _canonical_paper_id(item, expected_set)
            if s in expected_set and s not in seen:
                cleaned.append(s)
                seen.add(s)
    if strict and len(cleaned) != len(expected_ids):
        raise ValueError(
            f"Invalid or incomplete ranking: expected all {len(expected_ids)} unique paper IDs, "
            f"got {len(cleaned)} valid ID(s)."
        )
    for eid in expected_ids:
        if eid not in seen:
            cleaned.append(eid)
            seen.add(eid)
    return cleaned


def _validate_stage_b_fork_payload(parsed: Any, dim: str, expected_ids: list[str]) -> list[str]:
    if not isinstance(parsed, dict):
        raise ValueError(f"Stage B '{dim}' fork response must be a JSON object.")
    raw = parsed.get("ranking")
    if raw is None and isinstance(parsed.get("rankings"), dict):
        raw = parsed["rankings"].get(dim)
    return _sanitize_ranking_list(raw, expected_ids, strict=True)


def _validate_stage_b_joint_payload(
    parsed: Any, active_dims: tuple[str, ...], expected_ids: list[str]
) -> dict[str, list[str]]:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("rankings"), dict):
        raise ValueError("Stage B joint response must be a JSON object with a 'rankings' dictionary.")
    rankings_obj = parsed["rankings"]
    return {dim: _sanitize_ranking_list(rankings_obj.get(dim), expected_ids, strict=True) for dim in active_dims}


def _build_perm_specs(
    cohort: list[TechnicalDossier],
    ref_keys: list[str],
    *,
    cand_key: str,
    n_permutations: int,
    seed: int,
    prompt_version: str,
    evaluator: BaseOfflineEvaluator,
) -> list[dict[str, Any]]:
    n_items = len(cohort)
    specs: list[dict[str, Any]] = []
    for perm_idx in range(n_permutations):
        seed_mat = f"{seed}:{cand_key}:{','.join(ref_keys)}:{perm_idx}"
        perm_seed = int(hashlib.sha256(seed_mat.encode("utf-8")).hexdigest()[:16], 16)
        order = list(range(n_items))
        random.Random(perm_seed).shuffle(order)

        anon_to_idx: dict[str, int] = {}
        idx_to_anon: dict[int, str] = {}
        anon_ids: list[str] = []
        blocks: list[str] = []
        for pos, item_idx in enumerate(order, start=1):
            aid = f"Paper_{pos:02d}"
            anon_to_idx[aid] = item_idx
            idx_to_anon[item_idx] = aid
            anon_ids.append(aid)
            blocks.append(cohort[item_idx].render_for_comparison(aid))

        dossiers_block = "\n\n".join(blocks)
        block_sha = hashlib.sha256(dossiers_block.encode("utf-8")).hexdigest()[:16]
        shared_prefix = RANKING_FORK_PREFIX_TEMPLATE.format(
            n_papers=n_items,
            id_list_str=", ".join(anon_ids),
            dossiers_block=dossiers_block,
        )
        cache_key = CheckpointStore.make_key(
            "rank_perm_v2",
            prompt_version,
            evaluator.provider,
            evaluator.model,
            block_sha,
            perm_idx,
        )
        specs.append(
            {
                "perm_idx": perm_idx,
                "anon_to_idx": anon_to_idx,
                "idx_to_anon": idx_to_anon,
                "anon_ids": anon_ids,
                "dossiers_block": dossiers_block,
                "shared_prefix": shared_prefix,
                "block_sha": block_sha,
                "cache_key": cache_key,
            }
        )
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
    ck = CheckpointStore.make_key(
        "rank_dim_fork_v1",
        prompt_version,
        dim,
        evaluator.provider,
        evaluator.model,
        spec["block_sha"],
        spec["perm_idx"],
    )
    cached = checkpoint.get(ck) if checkpoint is not None else None
    if cached is not None and isinstance(cached.get("parsed"), dict):
        try:
            _validate_stage_b_fork_payload(cached["parsed"], dim, spec["anon_ids"])
            return (
                cached["parsed"],
                int(cached.get("prompt_tokens", 0)),
                int(cached.get("completion_tokens", 0)),
                float(cached.get("latency_s", 0.0)),
            )
        except ValueError:
            pass

    if dim == "overall":
        suffix = RANKING_FORK_OVERALL_SUFFIX.format(n_papers=n_items, rubric=DIM_RUBRICS["overall"])
        max_tok = 1600
    else:
        suffix = RANKING_FORK_DIM_SUFFIX.format(
            n_papers=n_items, dim=dim, dim_upper=dim.upper(), rubric=DIM_RUBRICS.get(dim, dim)
        )
        max_tok = 400
    user_prompt = spec["shared_prefix"] + suffix

    if getattr(evaluator, "is_host_subagent", False):
        evaluator.queue_task(
            cache_key=ck,
            stage="stage_b",
            result_field="parsed",
            system_prompt=RANKING_FORK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=max_tok,
            record_template={
                "perm_idx": spec["perm_idx"],
                "dim": dim,
                "expected_ids": list(spec["anon_ids"]),
                "model": f"{evaluator.provider}:{evaluator.model}",
            },
        )
        return {}, 0, 0, 0.0

    last_err: Exception | None = None
    resp = None
    parsed_res: dict[str, Any] = {}
    for _ in range(2):
        resp = evaluator.complete_json(RANKING_FORK_SYSTEM_PROMPT, user_prompt, temperature=0.0, max_tokens=max_tok)
        parsed_res = resp.parsed or {}
        try:
            _validate_stage_b_fork_payload(parsed_res, dim, spec["anon_ids"])
            last_err = None
            break
        except ValueError as exc:
            last_err = exc
    if last_err is not None:
        raise ValueError(
            f"Stage B '{dim}' fork failed schema validation for permutation {spec['perm_idx']}: {last_err}"
        ) from last_err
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
) -> tuple[list[tuple[dict[str, Any], int, int, float]], tuple[str, ...], ScreeningCertificate | None]:
    max_w = max(1, int(workers))

    def _run_batch(tasks: list[tuple[dict[str, Any], str]]) -> list[tuple[dict[str, Any], int, int, float]]:
        fn = lambda t: _run_dim_fork(
            t, n_items=n_items, cand_key=cand_key, prompt_version=prompt_version, evaluator=evaluator, checkpoint=checkpoint
        )
        if max_w > 1 and len(tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(max_w, len(tasks))) as ex:
                return list(ex.map(fn, tasks))
        return [fn(t) for t in tasks]

    other_dims = [d for d in active_dims if d != "overall"]
    ordered_dims = ["overall", *other_dims] if "overall" in active_dims else list(active_dims)

    if screener is None:
        warmup_tasks = [(s, "overall") for s in perm_specs]
        fanout_tasks = [(s, d) for s in perm_specs for d in other_dims]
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
        merged_outputs = []
        for sp, (ov_parsed, pt, ct, lat) in zip(perm_specs, warmup_out):
            rankings_dict: dict[str, Any] = {
                "overall": ov_parsed.get("ranking") or (ov_parsed.get("rankings") or {}).get("overall")
            }
            tot_pt, tot_ct, tot_lat = pt, ct, lat
            for d in other_dims:
                dp, dpt, dct, dlat = fanout_map[(sp["perm_idx"], d)]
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
        out_d = _run_batch([(s, dim) for s in perm_specs])
        if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
            raise SubagentTasksPending("stage_b", evaluator.consume_pending_tasks())
        dim_outputs[dim] = out_d
        evaluated_dims.append(dim)

        ranks_cand = []
        for sp, (parsed_d, _, _, _) in zip(perm_specs, out_d):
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
        rankings_dict: dict[str, Any] = {}
        tot_pt, tot_ct, tot_lat = 0, 0, 0.0
        ov_parsed: dict[str, Any] = {}
        for d in eval_tuple:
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
    def _run_one(spec: dict[str, Any]) -> tuple[dict[str, Any], int, int, float]:
        ck = spec["cache_key"]
        cached = checkpoint.get(ck) if checkpoint is not None else None
        if cached is not None and isinstance(cached.get("parsed"), dict):
            try:
                _validate_stage_b_joint_payload(cached["parsed"], active_dims, spec["anon_ids"])
                return (
                    cached["parsed"],
                    int(cached.get("prompt_tokens", 0)),
                    int(cached.get("completion_tokens", 0)),
                    float(cached.get("latency_s", 0.0)),
                )
            except ValueError:
                pass
        user_prompt = RANKING_JOINT_USER_TEMPLATE.format(
            n_papers=n_items,
            id_list_str=", ".join(spec["anon_ids"]),
            dossiers_block=spec["dossiers_block"],
        )
        max_tok = 2400 if prompt_version == "v3_full_veto" else 2048
        if getattr(evaluator, "is_host_subagent", False):
            evaluator.queue_task(
                cache_key=ck,
                stage="stage_b",
                result_field="parsed",
                system_prompt=RANKING_JOINT_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                max_tokens=max_tok,
                record_template={
                    "perm_idx": spec["perm_idx"],
                    "expected_ids": list(spec["anon_ids"]),
                    "active_dims": list(active_dims),
                    "model": f"{evaluator.provider}:{evaluator.model}",
                },
            )
            return {}, 0, 0, 0.0

        last_err: Exception | None = None
        resp = None
        parsed_res: dict[str, Any] = {}
        for _ in range(2):
            resp = evaluator.complete_json(RANKING_JOINT_SYSTEM_PROMPT, user_prompt, temperature=0.0, max_tokens=max_tok)
            parsed_res = resp.parsed or {}
            try:
                _validate_stage_b_joint_payload(parsed_res, active_dims, spec["anon_ids"])
                last_err = None
                break
            except ValueError as exc:
                last_err = exc
        if last_err is not None:
            raise ValueError(
                f"Stage B joint ranking failed schema validation for permutation {spec['perm_idx']}: {last_err}"
            ) from last_err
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
    prompt_version: str = "v3_full_veto",
    workers: int = 1,
    independent_dims: bool = True,
    screener: MinMarginalScreener | None = None,
) -> ComparativeRankResult:
    """Run M shuffled blind permutations of (candidate + K references) and aggregate via symmetric Borda."""
    cohort: list[TechnicalDossier] = [candidate] + list(references)
    n_items = len(cohort)
    k_refs = len(references)
    ref_keys = [r.paper_key for r in references]
    requested_dims = DIMENSIONS if prompt_version == "v3_full_veto" else DIMENSIONS_LEGACY

    perm_specs = _build_perm_specs(
        cohort,
        ref_keys,
        cand_key=candidate.paper_key,
        n_permutations=n_permutations,
        seed=seed,
        prompt_version=prompt_version,
        evaluator=evaluator,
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

    dim_rankings_idx: dict[str, list[list[int]]] = {d: [] for d in eval_dims}
    cand_rel_scores: list[float] = []
    ref_rel_scores_all: list[list[float]] = []
    per_perm_overall_pct: list[float] = []
    cand_rationales: list[str] = []
    total_pt = total_ct = 0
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
            cleaned_aids = _sanitize_ranking_list(rankings_obj.get(dim), anon_ids, strict=True)
            idx_rank = [anon_to_idx[a] for a in cleaned_aids]
            dim_rankings_idx[dim].append(idx_rank)
            if dim == "overall":
                cand_rank_1based = idx_rank.index(0) + 1
                per_perm_overall_pct.append(1.0 - (cand_rank_1based - 1.0) / max(k_refs, 1))

        id_set = set(anon_ids)
        rel_obj = {_canonical_paper_id(k, id_set): v for k, v in (parsed.get("relative_scores") or {}).items()}
        cand_aid = idx_to_anon[0]
        try:
            cand_rel_scores.append(float(rel_obj.get(cand_aid, 6.5)))
        except (TypeError, ValueError):
            cand_rel_scores.append(6.5)

        r_scores: list[float] = []
        for ref_i in range(1, n_items):
            try:
                r_scores.append(float(rel_obj.get(idx_to_anon[ref_i], 6.5)))
            except (TypeError, ValueError):
                r_scores.append(6.5)
        ref_rel_scores_all.append(r_scores)

        rat_obj = {_canonical_paper_id(k, id_set): v for k, v in (parsed.get("brief_rationales") or {}).items()}
        if cand_aid in rat_obj and isinstance(rat_obj[cand_aid], str):
            cand_rationales.append(rat_obj[cand_aid])

    dim_mean_ranks: dict[str, float] = {}
    dim_percentiles: dict[str, float] = {}
    for dim in eval_dims:
        mean_r = float(np.mean([r.index(0) + 1 for r in dim_rankings_idx[dim]]))
        dim_mean_ranks[dim] = mean_r
        dim_percentiles[dim] = float(1.0 - (mean_r - 1.0) / max(k_refs, 1))

    # Order reference peers strictly by blind overall mean rank ascending (never by PL log-strength).
    ref_rank_source = dim_rankings_idx.get("overall") or next(iter(dim_rankings_idx.values()))
    ref_mean_ranks_overall = {
        references[i - 1].paper_key: round(float(np.mean([rk.index(i) + 1 for rk in ref_rank_source])), 3)
        for i in range(1, n_items)
    }
    ref_ordered_keys = sorted(ref_mean_ranks_overall.keys(), key=lambda k: (ref_mean_ranks_overall[k], k))

    sb = compute_symmetric_borda(dim_percentiles, dims=eval_dims, k_refs=k_refs, n_perms=n_permutations)

    ref_champs = [r.champion_score() for r in references]
    champion_delta = float(candidate.champion_score() - np.mean(ref_champs)) if ref_champs else 0.0
    ref_vetos = [r.veto_score() for r in references]
    veto_delta = float(candidate.veto_score() - np.mean(ref_vetos)) if ref_vetos else 0.0

    rel_cand = float(np.mean(cand_rel_scores))
    flat_refs = [s for sub in ref_rel_scores_all for s in sub]
    rel_ref_mean = float(np.mean(flat_refs)) if flat_refs else 6.5
    rel_ref_std = float(np.std(flat_refs, ddof=1)) if len(flat_refs) > 1 else 1.0
    rel_z = float((rel_cand - rel_ref_mean) / max(rel_ref_std, 0.25))
    perm_std = float(np.std(per_perm_overall_pct, ddof=1)) if len(per_perm_overall_pct) > 1 else 0.0

    return ComparativeRankResult(
        candidate_key=candidate.paper_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        k_refs=k_refs,
        n_permutations=n_permutations,
        dim_percentiles=dim_percentiles,
        dim_mean_ranks=dim_mean_ranks,
        borda_mean=sb.mean_score,
        borda_bin_num=sb.bin_num,
        borda_bin_denom=sb.bin_denom,
        rel_score_candidate=rel_cand,
        rel_score_ref_mean=rel_ref_mean,
        rel_score_ref_std=rel_ref_std,
        rel_score_z=rel_z,
        perm_std_overall=perm_std,
        per_perm_overall_pct=per_perm_overall_pct,
        candidate_rationales=cand_rationales,
        ref_ordered_keys=ref_ordered_keys,
        ref_mean_ranks_overall=ref_mean_ranks_overall,
        champion_delta=champion_delta,
        veto_delta=veto_delta,
        screening_certificate=asdict(cert) if cert is not None else None,
        total_prompt_tokens=total_pt,
        total_completion_tokens=total_ct,
        total_latency_s=round(total_lat, 3),
    )


def evaluate_naive_absolute(
    paper_key: str,
    paper_text: str,
    venue: str,
    evaluator: BaseOfflineEvaluator,
    *,
    condition: str = "blind",
    checkpoint: CheckpointStore | None = None,
    prompt_version: str = "v1",
) -> dict[str, Any]:
    """Run absolute rubric scoring (blind vs. owner-framed) for controlled baseline comparisons."""
    if condition not in ("blind", "owner"):
        raise ValueError(f"condition must be 'blind' or 'owner', got {condition!r}")

    cache_key = CheckpointStore.make_key(
        "naive_abs", prompt_version, condition, venue, evaluator.provider, evaluator.model, paper_key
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


def _head_tail_excerpt(blind_text: str, head_chars: int = 24000, tail_chars: int = 12000) -> str:
    """Keep up to 36,000 characters of main-body evidence for Stage C duels."""
    txt = blind_text
    if txt.startswith("# ["):
        nl = txt.find("\n")
        if nl != -1:
            txt = txt[nl + 1 :].strip()
    txt = _strip_terminal_sections(txt)
    if len(txt) <= head_chars + tail_chars:
        return txt
    return (
        txt[:head_chars].rstrip()
        + "\n\n[... middle text omitted for uniform budget ...]\n\n"
        + txt[len(txt) - tail_chars :].lstrip()
    )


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

    n0 = nh = n1 = 0
    for val in u_sample:
        v2 = int(round(2.0 * float(val)))
        if v2 == 0:
            n0 += 1
        elif v2 == 1:
            nh += 1
        elif v2 == 2:
            n1 += 1
        else:
            raise ValueError(f"Expected outcome in {{0.0, 0.5, 1.0}}, got {val}.")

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


def summarize_stage_c(
    u_sample: Sequence[float],
    k_refs: int,
    *,
    alpha: float = 0.10,
) -> dict[str, Any]:
    """Compute minimax SRSWOR direct mean, unbiased finite-population variance, and exact hypergeometric CI."""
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
    q_hat = float(np.mean(u))
    var_hat = ((1.0 - a / float(eff_k)) * float(np.var(u, ddof=1)) / float(a)) if (a > 1 and eff_k > a) else 0.0
    ci = exact_hypergeometric_ci(u, eff_k, alpha=alpha)
    return {**ci, "q_hat": q_hat, "var_hat": float(var_hat)}


@dataclass
class DirectPairwiseResult:
    """Independent full-text Advocate+Skeptic Stage C verification summary."""

    candidate_key: str
    model: str
    n_anchors: int
    pw_win_rate: float
    pw_margin_mean: float
    anchor_keys: list[str] = field(default_factory=list)
    anchor_details: list[dict[str, Any]] = field(default_factory=list)
    bidirectional: bool = True
    swap_consistency_rate: float = 1.0
    k_refs: int = 10
    var_hat: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 1.0
    ci_alpha: float = 0.10
    total_latency_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_direct_pairwise_verification(
    candidate_key: str,
    candidate_blind_text: str,
    anchor_refs: list[tuple[str, str]],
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
) -> DirectPairwiseResult:
    """Run parallel, position-debiased head-to-head Advocate+Skeptic duels against SRSWOR anchors."""
    cand_ex = _head_tail_excerpt(candidate_blind_text)
    cand_sha = hashlib.sha256(cand_ex.encode("utf-8")).hexdigest()[:16]

    call_jobs: list[dict[str, Any]] = []
    for idx, (ref_key, ref_text) in enumerate(anchor_refs):
        ref_ex = _head_tail_excerpt(ref_text)
        ref_sha = hashlib.sha256(ref_ex.encode("utf-8")).hexdigest()[:16]
        if bidirectional:
            orientations = [True, False]
        else:
            flip_seed = int(
                hashlib.sha256(f"pw:{seed}:{candidate_key}:{ref_key}:{idx}".encode("utf-8")).hexdigest()[:16], 16
            )
            orientations = [(flip_seed % 2) == 0]
        for cand_is_a in orientations:
            ck = CheckpointStore.make_key(
                "direct_pw_v2", prompt_version, evaluator.provider, evaluator.model, cand_sha, ref_sha, cand_is_a
            )
            call_jobs.append(
                {"anchor_idx": idx, "ref_key": ref_key, "ref_ex": ref_ex, "cand_is_a": cand_is_a, "cache_key": ck}
            )

    def _validate_duel(parsed: dict[str, Any]) -> None:
        if not strict:
            return
        winner = str(parsed.get("winner", "")).strip().upper()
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
        text_a, text_b = (cand_ex, job["ref_ex"]) if job["cand_is_a"] else (job["ref_ex"], cand_ex)
        pw_prompt = PAIRWISE_USER_TEMPLATE.format(text_a=text_a, text_b=text_b)
        if getattr(evaluator, "is_host_subagent", False):
            evaluator.queue_task(
                cache_key=ck,
                stage="stage_c",
                result_field="parsed",
                system_prompt=PAIRWISE_SYSTEM_PROMPT,
                user_prompt=pw_prompt,
                max_tokens=1000,
                record_template={"model": f"{evaluator.provider}:{evaluator.model}"},
            )
            return {}, 0.0

        last_err: Exception | None = None
        resp = None
        parsed: dict[str, Any] = {}
        for _ in range(2):
            resp = evaluator.complete_json(PAIRWISE_SYSTEM_PROMPT, pw_prompt, temperature=0.0, max_tokens=1000)
            parsed = resp.parsed or {}
            try:
                _validate_duel(parsed)
                last_err = None
                break
            except ValueError as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        assert resp is not None
        if checkpoint is not None:
            checkpoint.put(
                ck,
                {
                    "candidate_key": candidate_key,
                    "ref_key": job["ref_key"],
                    "cand_is_a": job["cand_is_a"],
                    "model": f"{evaluator.provider}:{evaluator.model}",
                    "parsed": parsed,
                    "latency_s": resp.latency_s,
                },
            )
        return parsed, resp.latency_s

    max_w = min(max(1, int(workers)), max(1, len(call_jobs)))
    if max_w > 1 and len(call_jobs) > 1:
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            duel_outputs = list(ex.map(_run_one_duel, call_jobs))
    else:
        duel_outputs = [_run_one_duel(j) for j in call_jobs]
    if getattr(evaluator, "is_host_subagent", False) and evaluator.pending_tasks:
        raise SubagentTasksPending("stage_c", evaluator.consume_pending_tasks())

    def _parse_signed(parsed: dict[str, Any], cand_is_a: bool) -> tuple[bool, float]:
        winner_raw = str(parsed.get("winner", "")).strip().upper()
        try:
            m_ab = float(parsed.get("margin_A_minus_B", 0.0))
        except (TypeError, ValueError):
            m_ab = 0.0
        m_ab = float(np.clip(m_ab, -3.0, 3.0))
        if m_ab == 0.0 and winner_raw in ("A", "B"):
            m_ab = 1.0 if winner_raw == "A" else -1.0
        c_margin = m_ab if cand_is_a else -m_ab
        c_won = (winner_raw == "A") if cand_is_a else (winner_raw == "B")
        if winner_raw not in ("A", "B"):
            c_won = c_margin > 0.0
        return c_won, c_margin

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
        runs = grouped.get(idx, [])
        if bidirectional and len(runs) == 2:
            _, p_ab, _ = runs[0]
            _, p_ba, _ = runs[1]
            won_ab, m_ab = _parse_signed(p_ab, True)
            won_ba, m_ba = _parse_signed(p_ba, False)
            cand_margin = 0.5 * (m_ab + m_ba)
            consistent = won_ab == won_ba
            if consistent:
                consistent_cnt += 1
                outcome = "WIN" if won_ab else "LOSS"
                cand_won = won_ab
                u_j = 1.0 if won_ab else 0.0
            else:
                outcome = "TIE"
                cand_won = False
                u_j = 0.5
            u_vals.append(u_j)
            margins.append(cand_margin)
            details.append(
                {
                    "ref_key": ref_key,
                    "bidirectional": True,
                    "cand_won": bool(won_ab and won_ba),
                    "outcome": outcome,
                    "position_consistent": consistent,
                    "cand_margin": round(cand_margin, 3),
                    "margin_cand_first": m_ab,
                    "margin_ref_first": m_ba,
                    "advocate_cand": p_ab.get("advocate_A", ""),
                    "skeptic_cand": p_ab.get("skeptic_A", ""),
                    "verdict_reason": p_ab.get("verdict_reason", "") or p_ba.get("verdict_reason", ""),
                }
            )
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
    summary = summarize_stage_c(u_vals, eff_k, alpha=ci_alpha)
    return DirectPairwiseResult(
        candidate_key=candidate_key,
        model=f"{evaluator.provider}:{evaluator.model}",
        n_anchors=n_a,
        pw_win_rate=float(summary["q_hat"]),
        pw_margin_mean=float(np.mean(margins)) if margins else 0.0,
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
    )


def aggregate_pairwise_results(results: list[DirectPairwiseResult]) -> DirectPairwiseResult:
    """Aggregate Stage C DirectPairwiseResult objects across an ensemble of evaluators."""
    if not results:
        raise ValueError("aggregate_pairwise_results requires at least one result.")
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
        return 0.5 if out == "TIE" else 0.0

    merged_details: list[dict[str, Any]] = []
    merged_u: list[float] = []
    for rk in anchor_keys:
        ds = [m[rk] for m in by_model_key if rk in m]
        if not ds:
            continue
        mean_margin = round(float(np.mean([float(d.get("cand_margin", 0.0)) for d in ds])), 3)
        avg_credit = sum(_win_credit(d) for d in ds) / len(ds)
        if avg_credit > 0.5:
            outcome, cand_won, u_val = "WIN", True, 1.0
        elif avg_credit < 0.5:
            outcome, cand_won, u_val = "LOSS", False, 0.0
        else:
            outcome, cand_won, u_val = "TIE", False, 0.5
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
        if all("margin_cand_first" in d and "margin_ref_first" in d for d in ds):
            entry["margin_cand_first"] = round(float(np.mean([float(d["margin_cand_first"]) for d in ds])), 2)
            entry["margin_ref_first"] = round(float(np.mean([float(d["margin_ref_first"]) for d in ds])), 2)
        merged_details.append(entry)

    eff_k = max([r.k_refs for r in results] + [len(merged_u), 1])
    ci_alpha = float(results[0].ci_alpha)
    summary = summarize_stage_c(merged_u, eff_k, alpha=ci_alpha)
    return DirectPairwiseResult(
        candidate_key=results[0].candidate_key,
        model=" + ".join(r.model for r in results),
        n_anchors=results[0].n_anchors,
        pw_win_rate=float(summary["q_hat"]),
        pw_margin_mean=float(np.mean([r.pw_margin_mean for r in results])),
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
    )
