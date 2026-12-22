"""Model capability gate (Sanity Check) and peer-tier alignment diagnostics.

Provides two complementary checks on evaluator discrimination:
1. Pre-flight Model Capability Gate: blocks known lightweight, distilled,
   or small open-weight evaluators (*-mini, *-nano, *-flash, *-haiku, *-lite,
   *-distill, <30B tags) before inference, requiring explicit `--allow-weak-model`
   to override. Opaque aliases (`host:subagent`, `claude:default`) and
   uncatalogued models proceed as `unverified` for runtime peer-tier auditing.
2. Runtime Peer-Tier Alignment & Sanity Check: after blind Stage B Plackett-Luce
   ranking, measures pairwise concordance (c-index) and Somers' D across known
   reference peer tiers (Award > Oral > Spotlight > Poster/Main), computes a
   permutation p-value, and adds a truncated-normal concordance expectation
   when venue review-noise parameters are available.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any

import numpy as np
from scipy import stats

from p_accept.presets import (
    PROVISIONAL_TOP,
    load_preset_papers,
    resolve_preset,
    title_jaccard,
    title_tokens,
)

# Canonical ordinal ranks for known peer tiers (higher = stronger accepted tier).
TIER_ORDINAL: dict[str, int] = {
    "poster": 0,
    "main": 0,
    "accept": 0,
    "accepted": 0,
    "regular": 0,
    "spotlight": 1,
    "oral": 2,
    "award": 3,
}

_TIER_DISPLAY_NAMES: dict[int, str] = {
    0: "Poster/Main",
    1: "Spotlight",
    2: "Oral",
    3: "Award",
}

EXACT_ORBIT_MAX: int = 25200
DEFAULT_SANITY_ALPHA: float = 0.05

# Known frontier / full-capacity models explicitly verified or recommended.
_FRONTIER_SUBSTRINGS: tuple[str, ...] = (
    "gpt-6.3",
    "gpt-6.2",
    "gpt-6",
    "gpt-5",
    "gpt-4.1",
    "o1",
    "o3",
    "o4",
    "gemini-4",
    "gemini-3-pro",
    "gemini-2.5-pro",
    "opus-5",
    "claude-opus",
    "claude-sonnet-4",
    "claude-3.7-sonnet",
    "claude-3-5-sonnet",
    "fable-5.2",
    "deepseek-r1",
    "deepseek-v3",
    "deepseek-v4",
    "deepseek-reasoner",
)

# Unambiguously lightweight / distilled / weak model identifiers.
_WEAK_TOKEN_RE = re.compile(
    r"(?:^|[-_/:.@,\[\]])(?:mini|nano|lite|flash|haiku|tiny|small|micro|instant|distill|distilled|gpt-3\.5|gpt-35)(?=$|[-_/:.@,\[\]])",
    re.IGNORECASE,
)
_WEAK_LEGACY_RE = re.compile(
    r"(?:^|[-_/:.@,\[\]])(?:llama-?2|llama-?3(?:\.0)?-8b|gemma-?2b|phi-?[123](?![0-9])|qwen1\.5)(?=$|[-_/:.@,\[\]])",
    re.IGNORECASE,
)
# Match explicit parameter-count tags (e.g., ":7b", "-8b", "14b"), avoiding active-MoE suffixes like "-a3b".
_PARAM_SIZE_RE = re.compile(r"(?<![a-z0-9.])(\d+(?:\.\d+)?)b(?![a-z0-9])", re.IGNORECASE)
_MIN_OPEN_WEIGHT_PARAMS_B = 30.0

# Exact opaque aliases where the underlying model name is hidden behind a harness/CLI alias.
_OPAQUE_EXACT_MODELS: frozenset[str] = frozenset({"subagent", "default", "auto"})

MIN_SANITY_PAIRS_WARN = 4
MIN_SANITY_PAIRS_FAIL = 6
PASS_CONCORDANCE_THRESHOLD = 0.55
FAIL_CONCORDANCE_THRESHOLD = 0.35


def normalize_peer_tier(tier: str | None) -> str | None:
    """Normalize diverse catalog/OpenReview tier labels into canonical tier names."""
    if not tier or not isinstance(tier, str):
        return None
    words = " ".join(re.findall(r"[a-z0-9]+", tier.strip().lower()))
    if not words or words in {"unknown", "none", "null", "n a", "na"}:
        return None
    toks = set(words.split())
    if toks & {"award", "best", "outstanding", "distinguished", "honorable", "nominee"}:
        return "award"
    if "oral" in toks:
        return "oral"
    if "spotlight" in toks:
        return "spotlight"
    if "poster" in toks:
        return "poster"
    if toks & {"main", "accept", "accepted", "regular"}:
        return "main"
    return None


def tier_ordinal(tier: str | None) -> int | None:
    """Return ordinal level (0=Poster/Main, 1=Spotlight, 2=Oral, 3=Award) or None."""
    norm = normalize_peer_tier(tier)
    if norm is None:
        return None
    return TIER_ORDINAL.get(norm)


def classify_evaluator_model(spec: str | None) -> dict[str, Any]:
    """Classify an evaluator spec (`provider:model`) into capability gate tiers.

    Returns dict with keys:
      - `spec`: normalized input spec
      - `tier`: 'frontier' | 'unverified' | 'weak'
      - `blocked`: bool (True only for known weak/lightweight/distilled models)
      - `reason`: concise human-readable explanation
    """
    raw = (spec or "").strip()
    low = raw.lower()
    if not raw or low == "auto":
        return {
            "spec": raw or "auto",
            "tier": "unverified",
            "blocked": False,
            "reason": "unresolved model spec; runtime peer-tier sanity check will inspect discrimination when tier labels exist",
        }

    model_part = low.split(":", 1)[1] if ":" in low else low
    # Evaluate weak/distilled/small-parameter rules BEFORE alias or frontier checks
    # so decorated IDs (e.g. `openrouter:openai/gpt-4o-mini:auto`, `gpt-4o-mini@latest`,
    # or `deepseek-r1-distill-qwen-32b`) can never slip past via suffixes or family prefixes.
    if _WEAK_TOKEN_RE.search(model_part) or _WEAK_LEGACY_RE.search(model_part):
        return {
            "spec": raw,
            "tier": "weak",
            "blocked": True,
            "reason": (
                f"'{raw}' matches a lightweight/distilled model tier (mini/nano/flash/lite/haiku/tiny/small/distill) "
                "which is blocked by the pre-flight capability gate"
            ),
        }

    param_sizes = [float(m.group(1)) for m in _PARAM_SIZE_RE.finditer(model_part)]
    if param_sizes and max(param_sizes) < _MIN_OPEN_WEIGHT_PARAMS_B:
        max_b = max(param_sizes)
        b_str = f"{int(max_b)}B" if max_b.is_integer() else f"{max_b:g}B"
        return {
            "spec": raw,
            "tier": "weak",
            "blocked": True,
            "reason": (
                f"'{raw}' indicates a small open-weight model ({b_str} < {int(_MIN_OPEN_WEIGHT_PARAMS_B)}B), "
                "which is blocked by the pre-flight capability gate"
            ),
        }

    # Ollama's `deepseek-r1` tags (latest, 1.5b-70b) are DeepSeek-R1-Distill models; only `671b` is the full model.
    ollama_name, _, ollama_tag = model_part.partition(":")
    if low.startswith("ollama:") and ollama_name == "deepseek-r1" and not ollama_tag.startswith("671b"):
        return {
            "spec": raw,
            "tier": "weak",
            "blocked": True,
            "reason": (
                f"'{raw}' matches a lightweight/distilled model tier (Ollama deepseek-r1 tags other than 671b "
                "are DeepSeek-R1-Distill models) which is blocked by the pre-flight capability gate"
            ),
        }

    if model_part in _OPAQUE_EXACT_MODELS:
        return {
            "spec": raw,
            "tier": "unverified",
            "blocked": False,
            "reason": (
                f"opaque host/CLI alias '{raw}' does not expose the underlying model; "
                "runtime peer-tier sanity check will inspect discrimination when tier labels exist"
            ),
        }

    if any(tok in model_part for tok in _FRONTIER_SUBSTRINGS):
        return {
            "spec": raw,
            "tier": "frontier",
            "blocked": False,
            "reason": f"'{raw}' matches a recommended frontier evaluation model family",
        }

    return {
        "spec": raw,
        "tier": "unverified",
        "blocked": False,
        "reason": f"'{raw}' is uncatalogued and unverified; runtime peer-tier sanity check will inspect discrimination when tier labels exist",
    }


def validate_model_gate(models: list[str] | tuple[str, ...]) -> list[str]:
    """Return pre-flight gate violations for any known weak/lightweight evaluator model."""
    violations: list[str] = []
    seen: set[str] = set()
    for spec in models:
        if not spec or spec in seen:
            continue
        seen.add(spec)
        info = classify_evaluator_model(spec)
        if info["blocked"]:
            violations.append(f"--model {spec}: {info['reason']}")
    return violations


def enrich_peer_tiers_from_presets(
    peer_audits: list[Any],
    venue: str,
    *,
    ref_year: int | None = None,
    target_year: int | None = None,
    min_jaccard: float = 0.85,
) -> int:
    """Offline-match untagged local peer audits against the exact-year preset catalog to recover `tier` and `award_name`.

    Requires an exact year match when `ref_year` is provided so different conference years
    are never cross-matched. Never modifies paper text or evaluator prompts.
    """
    if not peer_audits or not venue:
        return 0
    missing = [p for p in peer_audits if getattr(p, "tier", None) != PROVISIONAL_TOP
               and normalize_peer_tier(getattr(p, "tier", None)) is None]
    if not missing:
        return 0

    preset = resolve_preset(venue, target_year=target_year, ref_year=ref_year)
    if preset is None:
        return 0
    if ref_year is not None and int(preset["year"]) != int(ref_year):
        return 0
    try:
        records = load_preset_papers(preset)
    except OSError:
        return 0

    catalog: list[tuple[set[str], str, str | None]] = []
    for rec in records:
        norm_t = normalize_peer_tier(rec.get("tier"))
        title = str(rec.get("title") or "").strip()
        if not norm_t or not title:
            continue
        toks = title_tokens(title)
        if toks:
            aw = str(rec.get("award_name") or "").strip() or None
            catalog.append((toks, norm_t, aw))
    if not catalog:
        return 0

    enriched = 0
    for peer in missing:
        ptoks = title_tokens(str(getattr(peer, "title", "") or ""))
        if len(ptoks) < 3:
            continue
        best_score = 0.0
        best_tier: str | None = None
        best_aw: str | None = None
        for ctoks, ctier, caw in catalog:
            if not (ptoks & ctoks):
                continue
            sc = title_jaccard(ptoks, ctoks)
            if sc > best_score:
                best_score = sc
                best_tier = ctier
                best_aw = caw
        if best_score >= min_jaccard and best_tier is not None:
            peer.tier = best_tier
            if best_aw and not getattr(peer, "award_name", None):
                peer.award_name = best_aw
            enriched += 1
    return enriched


def expected_tier_concordance(
    tier_levels: list[int],
    *,
    venue_accept_rate: float = 0.25,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    ai_noise_var: float = 0.80,
) -> float | None:
    """Compute an illustrative truncated-normal pairwise concordance benchmark under venue noise.

    Models human decision scores as z_h = (s* + e_bar) / sqrt(1 + v_v / m_v) ~ N(0, 1) truncated
    to tier acceptance quantiles [1 - pi_v, 1] (Poster/Main: lower 65% of accepted mass, Spotlight:
    next 20%, Oral: next 11%, Award: top 4%), and AI verifier scores as s_hat = s* + eps_ai with
    Var(eps_ai) = ai_noise_var. Returns None when venue noise parameters are unavailable.
    """
    levels = sorted(set(tier_levels))
    if len(levels) < 2 or venue_noise_ratio is None or venue_n_reviewers is None:
        return None

    comm_var = max(0.0, float(venue_noise_ratio)) / max(float(venue_n_reviewers), 1.0)
    sig_ai2 = max(1e-4, float(ai_noise_var))
    pi_v = float(np.clip(venue_accept_rate, 0.05, 0.60))

    # Quantile intervals in standard normal human-score space inside accepted pool [1 - pi_v, 1]
    q_bounds = {
        0: (1.0 - pi_v, 1.0 - 0.35 * pi_v),         # Poster / Main
        1: (1.0 - 0.35 * pi_v, 1.0 - 0.15 * pi_v),  # Spotlight
        2: (1.0 - 0.15 * pi_v, 1.0 - 0.04 * pi_v),  # Oral
        3: (1.0 - 0.04 * pi_v, 0.9995),             # Award
    }
    tier_z_human: dict[int, float] = {}
    for lvl, (q_lo, q_hi) in q_bounds.items():
        a = float(stats.norm.ppf(q_lo))
        b = float(stats.norm.ppf(q_hi))
        tier_z_human[lvl] = float(stats.truncnorm.mean(a, b))

    human_sd = math.sqrt(1.0 + comm_var)
    pair_sd = math.sqrt(2.0 * (sig_ai2 + comm_var / (1.0 + comm_var)))

    probs: list[float] = []
    for i, li in enumerate(tier_levels):
        for j, lj in enumerate(tier_levels):
            if li > lj:
                delta_mean = (tier_z_human[li] - tier_z_human[lj]) / human_sd
                probs.append(float(stats.norm.cdf(delta_mean / pair_sd)))
    return round(sum(probs) / len(probs), 4) if probs else None


def _concordance_stats(ords: list[int], scores: list[float]) -> tuple[int, int, int, int, float]:
    n_pairs = 0
    concordant = 0
    tied = 0
    discordant = 0
    for i in range(len(ords)):
        for j in range(len(ords)):
            if ords[i] <= ords[j]:
                continue
            n_pairs += 1
            diff = scores[i] - scores[j]
            if abs(diff) <= 1e-9:
                tied += 1
            elif diff > 0:
                concordant += 1
            else:
                discordant += 1
    conc = (concordant + 0.5 * tied) / n_pairs if n_pairs > 0 else 0.0
    return n_pairs, concordant, tied, discordant, conc


def _unique_multiset_permutations(counts: list[tuple[int, int]], length: int) -> list[list[int]]:
    """Generate all distinct permutations of a small multiset without duplicates."""
    results: list[list[int]] = []
    buf = [0] * length
    rem = [[val, cnt] for val, cnt in counts]

    def _backtrack(pos: int) -> None:
        if pos == length:
            results.append(buf.copy())
            return
        for item in rem:
            if item[1] > 0:
                item[1] -= 1
                buf[pos] = item[0]
                _backtrack(pos + 1)
                item[1] += 1

    _backtrack(0)
    return results


def _tier_permutation_pvalues(
    ords: list[int],
    scores: list[float],
    obs_conc: float,
    *,
    n_mc: int = 2000,
) -> tuple[float | None, float | None, bool, int]:
    """Compute (p_upper, p_lower, exact_flag, n_evals) under exact multiset-orbit or MC randomization."""
    n = len(ords)
    if n < 3 or len(set(ords)) < 2:
        return None, None, False, 0

    freq = sorted(Counter(ords).items())
    n_orbits = math.factorial(n)
    for _, cnt in freq:
        n_orbits //= math.factorial(cnt)

    # Precompute pairwise score ordering signs for O(n^2) evaluation without float overhead.
    pair_signs = [
        [0 if abs(scores[i] - scores[j]) <= 1e-9 else (1 if scores[i] > scores[j] else -1) for j in range(n)]
        for i in range(n)
    ]
    n_pairs = sum(1 for i in range(n) for j in range(n) if ords[i] > ords[j])
    obs_sum2 = int(round(obs_conc * 2.0 * n_pairs))

    def _conc_num2(perm: list[int]) -> int:
        total2 = 0
        for i in range(n):
            pi = perm[i]
            row_s = pair_signs[i]
            for j in range(n):
                if pi > perm[j]:
                    s_ij = row_s[j]
                    if s_ij > 0:
                        total2 += 2
                    elif s_ij == 0:
                        total2 += 1
        return total2

    if n_orbits <= EXACT_ORBIT_MAX:
        ge_cnt = le_cnt = 0
        for perm in _unique_multiset_permutations(freq, n):
            c2 = _conc_num2(perm)
            if c2 >= obs_sum2:
                ge_cnt += 1
            if c2 <= obs_sum2:
                le_cnt += 1
        return ge_cnt / float(n_orbits), le_cnt / float(n_orbits), True, n_orbits

    rng = np.random.default_rng(42)
    arr_ords = np.array(ords, dtype=int)
    ge_cnt = le_cnt = 0
    for _ in range(n_mc):
        c2 = _conc_num2(rng.permutation(arr_ords).tolist())
        if c2 >= obs_sum2:
            ge_cnt += 1
        if c2 <= obs_sum2:
            le_cnt += 1
    # Count the observed labelling as one of the permutations, so a Monte Carlo p-value is never 0.
    return (ge_cnt + 1) / float(n_mc + 1), (le_cnt + 1) / float(n_mc + 1), False, n_mc


def compute_peer_alignment(
    peer_entries: list[dict[str, Any]],
    *,
    venue_accept_rate: float = 0.25,
    venue_noise_ratio: float | None = None,
    venue_n_reviewers: float | None = None,
    ai_noise_var: float = 0.80,
) -> dict[str, Any]:
    """Compute tie-aware pairwise concordance (c-index) and Somers' D between blind rankings and known peer tiers.

    Requires unique paper_ids and finite numeric scores; falls back uniformly if needed.
    """
    scored: list[dict[str, Any]] = []
    tier_counts: dict[str, int] = {}
    ranks_by_tier: dict[str, list[float]] = {}
    seen_ids: set[str] = set()

    for idx, entry in enumerate(peer_entries):
        pid = str(entry.get("paper_id") or f"peer_{idx}")
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        norm_t = normalize_peer_tier(entry.get("tier"))
        ord_v = tier_ordinal(norm_t)
        raw_score = entry.get("blind_score")
        raw_rank = entry.get("blind_rank")

        rank_val: float | None = None
        if raw_rank is not None:
            try:
                rv = float(raw_rank)
                if math.isfinite(rv):
                    rank_val = rv
            except (TypeError, ValueError):
                rank_val = None

        score_val: float | None = None
        if raw_score is not None:
            try:
                sv = float(raw_score)
                if math.isfinite(sv):
                    score_val = sv
            except (TypeError, ValueError):
                score_val = None
        elif rank_val is not None:
            score_val = -rank_val

        if norm_t is not None:
            tier_counts[norm_t] = tier_counts.get(norm_t, 0) + 1
            if rank_val is not None:
                ranks_by_tier.setdefault(norm_t, []).append(rank_val)
        if ord_v is not None and score_val is not None:
            scored.append(
                {
                    "paper_id": pid,
                    "tier": norm_t,
                    "ord": ord_v,
                    "score": score_val,
                    "rank": rank_val,
                }
            )

    tier_mean_ranks = {
        t: round(sum(vals) / len(vals), 2)
        for t, vals in sorted(ranks_by_tier.items(), key=lambda kv: -TIER_ORDINAL.get(kv[0], -1))
        if vals
    }

    ords_list = [s["ord"] for s in scored]
    scores_list = [s["score"] for s in scored]
    n_pairs, concordant, tied, discordant, concordance = _concordance_stats(ords_list, scores_list)

    if n_pairs == 0:
        return {
            "available": False,
            "n_scored_peers": len(scored),
            "n_pairs": 0,
            "concordant_pairs": 0,
            "tied_pairs": 0,
            "discordant_pairs": 0,
            "concordance": None,
            "somers_d": None,
            "p_value_upper": None,
            "p_value_lower": None,
            "exact_permutation": False,
            "n_permutations_evaluated": 0,
            "expected_concordance": None,
            "noise_adjusted_ratio": None,
            "noise_benchmark_source": "unavailable",
            "tier_counts": tier_counts,
            "tier_mean_ranks": tier_mean_ranks,
            "rank_gap": None,
            "contrast_label": None,
            "min_group_size": 0,
        }

    somers_d = 2.0 * concordance - 1.0
    p_upper, p_lower, exact_perm, n_eval = _tier_permutation_pvalues(ords_list, scores_list, concordance)
    exp_conc = expected_tier_concordance(
        ords_list,
        venue_accept_rate=venue_accept_rate,
        venue_noise_ratio=venue_noise_ratio,
        venue_n_reviewers=venue_n_reviewers,
        ai_noise_var=ai_noise_var,
    )
    noise_ratio = round(concordance / exp_conc, 3) if exp_conc and exp_conc > 0 else None

    ords_present = sorted({s["ord"] for s in scored})
    rank_gap: float | None = None
    contrast_label: str | None = None
    min_group_size = 0
    if len(ords_present) >= 2:
        hi_ord, lo_ord = ords_present[-1], ords_present[0]
        hi_items = [s for s in scored if s["ord"] == hi_ord]
        lo_items = [s for s in scored if s["ord"] == lo_ord]
        min_group_size = min(
            sum(1 for s in scored if s["ord"] > lo_ord),
            sum(1 for s in scored if s["ord"] < hi_ord),
        )
        hi_names = " / ".join(_TIER_DISPLAY_NAMES.get(o, "Higher") for o in reversed(ords_present[1:]))
        lo_name = _TIER_DISPLAY_NAMES.get(lo_ord, "Lower")
        contrast_label = f"{hi_names} vs. {lo_name}"
        hi_ranks = [s["rank"] for s in hi_items if s["rank"] is not None]
        lo_ranks = [s["rank"] for s in lo_items if s["rank"] is not None]
        if hi_ranks and lo_ranks:
            rank_gap = round((sum(lo_ranks) / len(lo_ranks)) - (sum(hi_ranks) / len(hi_ranks)), 2)

    return {
        "available": True,
        "n_scored_peers": len(scored),
        "n_pairs": n_pairs,
        "concordant_pairs": concordant,
        "tied_pairs": tied,
        "discordant_pairs": discordant,
        "concordance": round(concordance, 4),
        "somers_d": round(somers_d, 4),
        "p_value_upper": p_upper,
        "p_value_lower": p_lower,
        "exact_permutation": exact_perm,
        "n_permutations_evaluated": n_eval,
        "expected_concordance": exp_conc,
        "noise_adjusted_ratio": noise_ratio,
        "noise_benchmark_source": "venue_noise_gaussian_approx" if exp_conc is not None else "unavailable",
        "tier_counts": tier_counts,
        "tier_mean_ranks": tier_mean_ranks,
        "rank_gap": rank_gap,
        "contrast_label": contrast_label,
        "min_group_size": min_group_size,
    }


def evaluate_peer_sanity_check(
    alignment: dict[str, Any],
    *,
    model_specs: list[str] | tuple[str, ...] = (),
    strict_gate: bool = True,
    alpha: float = DEFAULT_SANITY_ALPHA,
) -> dict[str, Any]:
    """Evaluate significance-calibrated runtime peer-tier sanity check status."""
    model_infos = [classify_evaluator_model(m) for m in model_specs if m]
    n_pairs = int(alignment.get("n_pairs") or 0)
    conc = alignment.get("concordance")
    somers_d = alignment.get("somers_d")
    p_low = alignment.get("p_value_lower")
    p_up = alignment.get("p_value_upper")
    contrast_lbl = str(alignment.get("contrast_label") or "higher-tier vs. base-tier peers")
    tied = int(alignment.get("tied_pairs") or 0)
    pair_desc = (
        f"{alignment['concordant_pairs']}/{n_pairs} concordant, {tied} ties"
        if tied > 0
        else f"{alignment.get('concordant_pairs', 0)}/{n_pairs} pairs"
    )
    perm_tag = "exact perm" if alignment.get("exact_permutation") else "MC perm"

    if not alignment.get("available") or n_pairs == 0 or conc is None or p_low is None or p_up is None:
        return {
            "status": "insufficient_tiers",
            "verdict": "UNIDENTIFIABLE",
            "passed": None,
            "verified": False,
            "blocked": False,
            "strict_gate": strict_gate,
            "alpha": float(alpha),
            "model_classification": model_infos,
            "alignment": alignment,
            "summary": f"Peer alignment unavailable ({n_pairs} contrasted pair(s)); tier discrimination is UNIDENTIFIABLE.",
            "summary_zh": f"参考池层级对比不足（{n_pairs} 对），无法识别层级分辨力（UNIDENTIFIABLE）。",
        }

    conc_f = float(conc)
    d_f = float(somers_d)

    if float(p_low) <= float(alpha):
        return {
            "status": "fail",
            "verdict": "INVERSION_DETECTED",
            "passed": False,
            "verified": False,
            "blocked": bool(strict_gate),
            "strict_gate": strict_gate,
            "alpha": float(alpha),
            "model_classification": model_infos,
            "alignment": alignment,
            "summary": (
                f"Sanity check FAILED ({contrast_lbl}): statistically significant tier inversion at "
                f"{conc_f * 100:.1f}% concordance ({pair_desc}, Somers' D={d_f:+.2f}, {perm_tag} p_lower={p_low:.4f})."
            ),
            "summary_zh": (
                f"分辨力门禁未通过（{contrast_lbl}）：盲审排序出现统计显著层级倒挂，一致率 {conc_f * 100:.1f}%"
                f"（{pair_desc}，Somers' D={d_f:+.2f}，{perm_tag} p_lower={p_low:.4f}）。"
            ),
        }

    if float(p_up) <= float(alpha):
        return {
            "status": "pass",
            "verdict": "POSITIVE_ALIGNMENT",
            "passed": True,
            "verified": True,
            "blocked": False,
            "strict_gate": strict_gate,
            "alpha": float(alpha),
            "model_classification": model_infos,
            "alignment": alignment,
            "summary": (
                f"Sanity check PASSED ({contrast_lbl}): significant positive alignment at "
                f"{conc_f * 100:.1f}% concordance ({pair_desc}, Somers' D={d_f:+.2f}, {perm_tag} p_upper={p_up:.4f})."
            ),
            "summary_zh": (
                f"分辨力门禁通过（{contrast_lbl}）：盲审排序呈显著正对齐，一致率 {conc_f * 100:.1f}%"
                f"（{pair_desc}，Somers' D={d_f:+.2f}，{perm_tag} p_upper={p_up:.4f}）。"
            ),
        }

    is_neg = d_f < 0.0
    return {
        "status": "warn" if is_neg else "pass",
        "verdict": "INCONCLUSIVE",
        "passed": True,
        "verified": False,
        "blocked": False,
        "strict_gate": strict_gate,
        "alpha": float(alpha),
        "model_classification": model_infos,
        "alignment": alignment,
        "summary": (
            f"Peer alignment inconclusive ({contrast_lbl}): {conc_f * 100:.1f}% concordance "
            f"({pair_desc}, Somers' D={d_f:+.2f}, {perm_tag} p_upper={p_up:.4f}, p_lower={p_low:.4f})."
        ),
        "summary_zh": (
            f"Peer 层级对齐未达显著（{contrast_lbl}）：一致率 {conc_f * 100:.1f}%"
            f"（{pair_desc}，Somers' D={d_f:+.2f}，{perm_tag} p_upper={p_up:.4f}，p_lower={p_low:.4f}）。"
        ),
    }


def build_peer_entries_from_stage(
    references: list[Any],
    peer_audits: list[Any] | None,
    rank_res: Any,
) -> list[dict[str, Any]]:
    """Combine audited peer tier metadata with a single uniform `-ref_mean_ranks_overall` score scale."""
    audits_by_id = {
        str(getattr(a, "paper_id", "")): a
        for a in (peer_audits or [])
        if getattr(a, "paper_id", None)
    }
    ranks = getattr(rank_res, "ref_mean_ranks_overall", None) or {}
    ordered = list(getattr(rank_res, "ref_ordered_keys", None) or [])
    order_fallback = {pid: float(len(ordered) - idx) for idx, pid in enumerate(ordered)}

    entries_raw: list[tuple[str, str | None, float | None]] = []
    for idx, ref in enumerate(references):
        if isinstance(ref, dict):
            pid = str(ref.get("paper_id") or "")
            raw_tier = ref.get("tier") or (ref.get("metadata") or {}).get("tier")
            r_val = ref.get("blind_mean_rank", ranks.get(pid))
        else:
            pid = str(getattr(ref, "paper_id", "") or "")
            audit = audits_by_id.get(pid) or (
                peer_audits[idx] if peer_audits and idx < len(peer_audits) else None
            )
            raw_tier = (
                (getattr(audit, "tier", None) if audit is not None else None)
                or (getattr(ref, "metadata", {}) or {}).get("tier")
                or (getattr(ref, "label", None) if normalize_peer_tier(getattr(ref, "label", None)) else None)
            )
            r_val = ranks.get(pid)
        try:
            rv = float(r_val) if r_val is not None else None
            rv = rv if (rv is not None and math.isfinite(rv)) else None
        except (TypeError, ValueError):
            rv = None
        entries_raw.append((pid, normalize_peer_tier(raw_tier), rv))

    use_ranks = bool(entries_raw) and all(rv is not None for _, _, rv in entries_raw)
    return [
        {
            "paper_id": pid,
            "tier": tier_v,
            "blind_score": (-rv if (use_ranks and rv is not None) else order_fallback.get(pid)),
            "blind_rank": rv,
        }
        for pid, tier_v, rv in entries_raw
    ]
