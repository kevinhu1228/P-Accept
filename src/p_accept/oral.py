"""Stage 2 top-tier (Best Paper / Award + Oral / Spotlight) blind cohort benchmarking.

Triggered only after Stage 1 yields an Accept or Strong Accept verdict (post-veto).
Reuses the exact Stage-1 blind cohort methodology (Stage A parallel forensic dossiers,
Stage B KV-cached 6-aspect Plackett-Luce ranking across M permutations, and Stage C
stratified #2/#5/#8 bidirectional A/B+B/A duels) against K=10 disjoint top-tier peers:
a stratified basket reserving up to 3 official Best/Outstanding/Award papers plus
7 same-field Oral (or Spotlight fallback) peers.

Stage 2 assesses standing *within* accepted papers without recalibrating or altering
Stage 1's headline P(Accept) (Oracle Consensus Merit) or Positioning Verdict.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import re
from typing import Any
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.blind import RawPaper, _strip_preamble_keep_from_abstract, blind_pdf_file
from p_accept.presets import (
    PROVISIONAL_TOP,
    download_preset_peers,
    is_valid_pdf,
    min_pages_for_venue,
    normalize_venue_name,
    paper_identity_keys,
    provisional_preset,
    read_peer_provenance,
    search_preset_peers,
    title_jaccard,
    title_tokens,
)
from p_accept.protocol import PoolAuditResult, _paper_content_hash, audit_reference_pool

ORAL_K = 10
AWARD_QUOTA = 3
AWARD_ONLY_VENUE_QUOTA = 10
STAGE2_RECENCY_MULTIPLIER = 1.75
AWARD_TIERS = frozenset({"award"})
ORAL_ONLY_TIERS = frozenset({"oral"})
ORAL_TIERS = frozenset({"oral", "award"})
TOP_TIER_FALLBACK = frozenset({"oral", "award", "spotlight"})
MAIN_TIERS = frozenset({"main", "poster", "accept", "accepted"})
PROVISIONAL_TIERS = frozenset({PROVISIONAL_TOP})

# Nearest sister venues used to fill remaining Stage-2 Best Paper / Oral slots when a target venue
# (e.g., ISCA, MICRO, ASPLOS, HPCA, OSDI, SOSP) has fewer than K native top-tier peers.
SISTER_VENUES: dict[str, tuple[str, ...]] = {
    "isca": ("MICRO", "ASPLOS", "HPCA"),
    "micro": ("ISCA", "HPCA", "ASPLOS"),
    "asplos": ("ISCA", "MICRO", "HPCA", "OSDI"),
    "hpca": ("ISCA", "MICRO", "ASPLOS"),
    "osdi": ("SOSP", "ASPLOS"),
    "sosp": ("OSDI", "ASPLOS"),
    "iclr": ("NeurIPS", "ICML"),
    "icml": ("NeurIPS", "ICLR"),
    "neurips": ("ICLR", "ICML"),
    "cvpr": ("ICCV", "ECCV"),
    "iccv": ("CVPR", "ECCV"),
    "eccv": ("CVPR", "ICCV"),
    "acl": ("EMNLP",),
    "emnlp": ("ACL",),
}


def eligible(positioning: dict[str, Any]) -> bool:
    """Use Stage 1's final veto-aware positioning tier, never rounded percentages."""
    return str(positioning.get("tier_key") or "").lower() in {"accept", "strong_accept"}


def ordinal(n: int) -> str:
    """Format an integer as an English ordinal (e.g., 73 -> '73rd', 81 -> '81st')."""
    v = int(n)
    if 11 <= (v % 100) <= 13:
        return f"{v}th"
    return f"{v}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(v % 10, 'th') }"


def recency_adjusted_score(
    raw_percentile: float,
    recency_logit_offset: float = 0.0,
    *,
    stage2_multiplier: float = STAGE2_RECENCY_MULTIPLIER,
) -> float:
    """Apply a stronger prior-year recency-drift logit penalty to Stage 2's raw top-tier percentile.

    Top-tier acceptance bars inflate faster year-over-year than the venue median, so Stage 2 scales
    Stage 1's prior-year recency offset by `stage2_multiplier` (default 1.75x: -0.45 -> -0.79).
    When `recency_logit_offset == 0.0` (same-year pools), no penalty is applied.
    """
    p = max(0.0, min(1.0, float(raw_percentile)))
    off = float(recency_logit_offset or 0.0) * float(stage2_multiplier)
    if abs(off) < 1e-9:
        return p
    p_clip = max(0.02, min(0.98, p))
    z = math.log(p_clip / (1.0 - p_clip)) + off
    return 1.0 / (1.0 + math.exp(-z))


def cohort_tier_summary(tiers: list[str]) -> tuple[str, str, str]:
    """Return (cohort_tier_key, en_label, zh_label) honestly reflecting the peer tiers."""
    norm = {str(t or "").lower() for t in tiers if t}
    if norm == PROVISIONAL_TIERS:
        return PROVISIONAL_TOP, "Provisional Best Paper / Oral proxies", "暂定最佳论文 / 口头报告参照组"
    if norm <= {"award"} and norm:
        return "award", "Best / Award", "最佳 / 获奖"
    if norm <= {"oral"} and norm:
        return "oral", "Oral", "口头报告"
    if norm <= ORAL_TIERS and norm:
        return "award_and_oral", "Best Paper & Oral", "最佳论文与口头报告"
    if norm <= {"spotlight"} and norm:
        return "spotlight", "Spotlight", "Spotlight 亮点"
    if "award" in norm and "spotlight" in norm and "oral" not in norm:
        return "award_and_spotlight", "Best Paper & Spotlight", "最佳论文与 Spotlight"
    if "award" in norm and not (norm & {"oral", "spotlight"}):
        return "award_and_main", "Best Paper & Nominees", "最佳论文与提名"
    if norm <= TOP_TIER_FALLBACK and norm:
        if "award" not in norm:
            return "oral_and_spotlight", "Oral & Spotlight", "口头报告与 Spotlight"
        return "oral_and_spotlight", "Best Paper, Oral & Spotlight", "最佳论文与高分录用"
    return "top_tier", "Top-Tier Accepted", "高分录用"


def format_basket_mix(tier_counts: dict[str, int], *, zh: bool = False) -> str:
    """Format a concise human-readable tier mix, e.g. '3 Best/Award + 7 Oral' or '5 Best/Nominee + 5 Accepted'."""
    parts: list[str] = []
    n_proxy = tier_counts.get(PROVISIONAL_TOP, 0)
    if n_proxy:
        parts.append(f"{n_proxy} 篇全满分暂定参照论文" if zh else f"{n_proxy} provisional 4/4 peers")
    n_aw = int(tier_counts.get("award", 0))
    n_or = int(tier_counts.get("oral", 0))
    n_sp = int(tier_counts.get("spotlight", 0))
    n_main = sum(int(tier_counts.get(t, 0)) for t in ("main", "poster", "accept", "accepted"))
    if n_aw:
        if n_main and not n_or and not n_sp:
            parts.append(f"{n_aw} 篇最佳/提名" if zh else f"{n_aw} Best/Nominee")
        else:
            parts.append(f"{n_aw} 篇最佳/获奖" if zh else f"{n_aw} Best/Award")
    if n_or:
        parts.append(f"{n_or} 篇口头报告" if zh else f"{n_or} Oral")
    if n_sp:
        parts.append(f"{n_sp} 篇 Spotlight" if zh else f"{n_sp} Spotlight")
    if n_main:
        parts.append(f"{n_main} 篇录用" if zh else f"{n_main} Accepted")
    return " + ".join(parts)


def classify_oral_standing(overall_percentile: float, cohort_tier: str = "oral") -> dict[str, str]:
    """Return a clean, non-recalibrated standing label for Stage 2."""
    if overall_percentile >= 0.70:
        return {
            "key": "top_quartile",
            "label_en": "Top Quartile of Accepted Cohort",
            "label_zh": "高分录用前列",
        }
    if overall_percentile >= 0.45:
        return {
            "key": "competitive",
            "label_en": "Strong Top-Tier Standing",
            "label_zh": "高分录用中上游",
        }
    if overall_percentile >= 0.25:
        return {
            "key": "borderline_top",
            "label_en": "Above-Bar Accepted Standing",
            "label_zh": "稳健录用中游",
        }
    return {
        "key": "solid_accept",
        "label_en": "Solid Accepted Paper",
        "label_zh": "稳健录用水平",
    }


def _identity(record: dict[str, Any]) -> set[tuple[str, str]]:
    fields = {k: v for k, v in record.items() if isinstance(v, str)}
    if fields.get("source_url"):
        fields["download_url"] = fields["source_url"]
    keys = paper_identity_keys(fields)
    for key in ("id", "paper_id", "openreview_id"):
        if record.get(key):
            keys.add(("id", str(record[key]).casefold()))
    return keys


def _text_hash(paper: RawPaper) -> str:
    """Catch renamed or re-encoded copies even when PDF metadata differs."""
    text = "".join(paper.raw_text.casefold().split())
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compact(text: str) -> str:
    return "".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def _matches_heading(title: str, openings: list[tuple[str, str]]) -> bool:
    """Match a full catalog title across line breaks/hyphenation near the start of page 1.

    Each opening comes with its paper's own compact title, and the catalog title must cover more than
    half of it, so "Navigation World Models" does not match "Scaling Navigation World Models to ...".
    """
    key = _compact(title)
    return len(key) >= 18 and any(key in opening and 2 * len(key) > len(own) for opening, own in openings)


def _topic(paper: RawPaper) -> str:
    """Extract a clean title + abstract query, recovering misplaced PDF abstracts."""
    abstract = (paper.abstract or "").strip()
    if not abstract:
        abstract = _strip_preamble_keep_from_abstract(paper.raw_text, title=paper.title)[0]
        opening = paper.raw_text[:4500]
        misplaced = re.search(r"(?i)\bintroduction\s+abstract\b", opening)
        caption = re.compile(r"(?i)^(figure|table|fig\.)\s*\d")
        if misplaced or len(abstract.split()) < 20 or caption.match(abstract):
            paragraphs = re.split(r"\n\s*\n", opening[: misplaced.start()] if misplaced else opening)
            abstract = next(
                (p for p in paragraphs if len(p.split()) >= 35 and not caption.match(p) and "@" not in p),
                opening[:1600],
            )
    return f"{paper.title}\n{paper.title}\n{abstract or paper.raw_text[:1600]}"


def search_oral_peers(
    candidate: RawPaper,
    venue: str,
    *,
    ref_year: int | None,
    target_year: int | None = None,
    top_k: int = 25,
    allow_spotlight_fallback: bool = True,
    min_required: int = ORAL_K,
    allowed_tiers: frozenset[str] | None = None,
) -> tuple[dict | None, list[dict], frozenset[str]]:
    """Search the local preset catalog for top-tier Award/Oral peers (with optional Spotlight fallback)."""
    expected_year = ref_year if ref_year is not None else (target_year - 1 if target_year else None)
    opening = [(_compact(candidate.raw_text[:550]), _compact(candidate.title))]

    def _query(tiers: frozenset[str]) -> tuple[dict | None, list[dict]]:
        preset, matches = search_preset_peers(
            _topic(candidate),
            venue,
            ref_year=ref_year,
            target_year=target_year,
            top_k=top_k + 2,
            candidate_title=candidate.title,
            balanced_tiers=False,
            allowed_tiers=tiers,
        )
        if preset is None or (expected_year is not None and int(preset["year"]) != expected_year):
            return None, []
        filtered = [p for p in matches if not _matches_heading(str(p.get("title") or ""), opening)][:top_k]
        return preset, filtered

    if allowed_tiers is not None:
        preset, matches = _query(allowed_tiers)
        return preset, matches, allowed_tiers

    if provisional_preset(venue, expected_year):
        preset, matches = _query(PROVISIONAL_TIERS)
        return preset, matches, PROVISIONAL_TIERS

    preset, matches = _query(ORAL_TIERS)
    if preset is not None and len(matches) >= min_required:
        return preset, matches, ORAL_TIERS
    if allow_spotlight_fallback:
        fb_preset, fb_matches = _query(TOP_TIER_FALLBACK)
        if fb_preset is not None and len(fb_matches) > len(matches):
            return fb_preset, fb_matches, TOP_TIER_FALLBACK
    return preset, matches, ORAL_TIERS


def closest_pool(
    candidate: RawPaper,
    peers: list[RawPaper],
    *,
    k: int,
    provenance: dict[str, dict] | None = None,
    min_pages: int = 5,
) -> PoolAuditResult:
    """Rank eligible peers by content similarity and audit the exact top-k pool."""
    pool = audit_reference_pool(
        candidate, peers, required_k=k, min_pages=min_pages, peer_provenance=provenance
    )
    if len(pool.valid_refs) <= k:
        return pool
    corpus = [_topic(p) for p in [candidate, *pool.valid_refs]]
    try:
        vectors = TfidfVectorizer(
            stop_words="english",
            token_pattern=r"(?u)\b[^\W\d_][\w-]{2,}\b",
            sublinear_tf=True,
        ).fit_transform(corpus)
    except ValueError:
        return audit_reference_pool(candidate, [], required_k=k, min_pages=min_pages)
    scores = (vectors[0] @ vectors[1:].T).toarray().ravel()
    area = candidate.metadata.get("area")
    terms: set[str] = set()
    if not area:
        terms = {
            term
            for term in re.findall(r"\(([A-Z][A-Z0-9]{1,6})\)", corpus[0])
            if len(re.findall(rf"\b{term}\b", corpus[0])) >= 3
        }
    for i, paper in enumerate(pool.valid_refs):
        if (area and area == paper.metadata.get("area")) or any(
            re.search(rf"\b{term}\b", corpus[i + 1]) for term in terms
        ):
            scores[i] += 0.08
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])

    def _check(indices: list[int]) -> PoolAuditResult:
        return audit_reference_pool(
            candidate,
            [pool.valid_refs[i] for i in indices[:k]],
            required_k=k,
            min_pages=min_pages,
            peer_provenance=provenance,
        )

    best = _check(ranked)
    if best.low_relevance:
        return _check(sorted(ranked[: 2 * k], key=lambda i: -pool.peer_audits[i].topic_similarity))
    return best


def oral_references(
    candidate: RawPaper,
    first_refs: list[RawPaper],
    venue: str,
    year: int,
    *,
    directory: Path,
    fetch: bool,
    k: int = ORAL_K,
    award_quota: int = AWARD_QUOTA,
    allow_spotlight_fallback: bool = True,
) -> tuple[PoolAuditResult, str]:
    """Assemble K disjoint top-tier peers: up to `award_quota` official Best/Award papers
    plus the closest same-field Oral (or Spotlight fallback) peers.

    Never fills shortages with regular posters. Runs relevance gating on the same-field
    non-award slots so domain-adjacent Best Paper ceiling anchors never cause false blocks.
    """
    seen: set[tuple[str, str]] = set()
    hashes: set[str] = set()
    forbidden_titles: list[set[str]] = []
    openings: list[tuple[str, str]] = []
    for paper in [candidate, *first_refs]:
        if paper.source_path:
            path = Path(paper.source_path)
            meta = read_peer_provenance(path.parent).get(path.name, {})
        else:
            meta = {}
        seen.update(_identity(meta))
        seen.update(_identity({"paper_id": paper.paper_id, "title": paper.title}))
        hashes.update((_paper_content_hash(paper), _text_hash(paper)))
        openings.append((_compact(paper.raw_text[:550]), _compact(paper.title)))
        forbidden_titles.extend(
            title_tokens(s) for s in (paper.title, meta.get("title")) if isinstance(s, str) and s
        )

    def _distinct(record: dict[str, Any]) -> bool:
        title = str(record.get("title") or "")
        if _matches_heading(title, openings):
            return False
        tokens = title_tokens(title)
        return not (_identity(record) & seen) and not any(
            title_jaccard(tokens, prior) >= 0.8 for prior in forbidden_titles
        )

    def _register_loaded(paper: RawPaper, meta: dict[str, Any]) -> None:
        seen.update(_identity(meta))
        seen.update(_identity({"paper_id": paper.paper_id, "title": paper.title}))
        hashes.update((_paper_content_hash(paper), _text_hash(paper)))
        openings.append((_compact(paper.raw_text[:550]), _compact(paper.title)))
        for s in (paper.title, meta.get("title")):
            if isinstance(s, str) and s:
                forbidden_titles.append(title_tokens(s))

    min_pages = min_pages_for_venue(venue) if fetch else 5
    norm_venue = normalize_venue_name(venue)
    target_awards = max(0, min(int(award_quota), k))

    def _load_paths(
        paths: list[Path],
        provenance: dict[str, dict],
        allowed: frozenset[str],
        *,
        allowed_years: set[int],
        allowed_venues: set[str] | None = None,
        limit: int | None = None,
    ) -> list[RawPaper]:
        loaded: list[RawPaper] = []
        valid_venues = allowed_venues if allowed_venues is not None else {norm_venue}
        for path in paths:
            if limit is not None and len(loaded) >= limit:
                break
            meta = provenance.get(path.name, {})
            tier = str(meta.get("tier") or "").lower()
            if provenance:
                if tier not in allowed:
                    continue
                if meta.get("venue") and normalize_venue_name(str(meta["venue"])) not in valid_venues:
                    continue
                if meta.get("year") and int(meta["year"]) not in allowed_years:
                    continue
            elif fetch:
                continue
            if meta and not _distinct(meta):
                continue
            try:
                raw_bytes = path.read_bytes()
            except OSError:
                continue
            if not is_valid_pdf(raw_bytes, min_pages=min_pages):
                continue
            try:
                paper = blind_pdf_file(path, venue=str(meta.get("venue") or venue), label=tier or "oral")
            except Exception:
                continue
            if _paper_content_hash(paper) in hashes or _text_hash(paper) in hashes:
                continue
            if not _distinct({"paper_id": paper.paper_id, "title": paper.title}):
                continue
            if _matches_heading(paper.title, openings):
                continue
            if meta.get("title"):
                paper.title = str(meta["title"]).strip()
            if meta.get("paper_id"):
                paper.paper_id = str(meta["paper_id"]).strip()
            if meta.get("award_name"):
                paper.metadata["award_name"] = str(meta["award_name"])
            if meta.get("venue"):
                paper.metadata["source_venue"] = str(meta["venue"])
            if meta.get("year"):
                paper.metadata["ref_year"] = int(meta["year"])
            paper.label = tier or "oral"
            if not provenance:
                paper.metadata["tier_unverified"] = True
            _register_loaded(paper, meta)
            loaded.append(paper)
        return loaded

    award_refs: list[RawPaper] = []
    other_refs: list[RawPaper] = []
    allowed_award_years = {int(year), int(year) - 1}

    # A temporary cohort has no official tiers. Never fill it with other
    # years, sister venues, or ordinary accepts, even if some PDFs are missing.
    provisional = provisional_preset(venue, year)
    if provisional:
        _, matches, _ = search_oral_peers(
            candidate, venue, ref_year=year, allowed_tiers=PROVISIONAL_TIERS,
            top_k=provisional["tiers"][PROVISIONAL_TOP],
        )
        matches = [m for m in matches if _distinct(m)]
        if fetch and matches:
            paths = download_preset_peers(
                provisional, matches, k=k + 3, cache_dir=directory,
                max_attempts=len(matches), timeout=15,
            )["pdf_paths"]
        else:
            paths = sorted(directory.glob("*.pdf"))
        provenance = read_peer_provenance(directory)
        # With local PDFs, require a catalog match even when a sidecar is absent.
        by_title = {_compact(m["title"]): m for m in matches}
        verified = {}
        for path in paths:
            record = provenance.get(path.name, {})
            title = record.get("title")
            if not title:
                try:
                    title = blind_pdf_file(path).title
                except (OSError, ValueError, RuntimeError):
                    continue
            match = by_title.get(_compact(title))
            if not match or (record.get("paper_id") and record["paper_id"] != match["id"]):
                continue
            verified[path.name] = {
                **record, "paper_id": match["id"], "title": match["title"],
                "venue": norm_venue, "year": year, "tier": PROVISIONAL_TOP,
                "award_name": None,
            }
        peers = _load_paths(
            [path for path in paths if path.name in verified], verified,
            PROVISIONAL_TIERS, allowed_years={year},
        )
        return closest_pool(candidate, peers, k=k, provenance=verified, min_pages=min_pages), PROVISIONAL_TOP

    if fetch:
        def _fetch_awards_up_to(quota: int, *, include_sisters: bool = False) -> None:
            venue_list = [venue] + (list(SISTER_VENUES.get(norm_venue.lower(), ())) if include_sisters else [])
            for v_name in venue_list:
                v_norm = normalize_venue_name(v_name)
                for yr in (int(year), int(year) - 1):
                    need_aw = quota - len(award_refs)
                    if need_aw <= 0:
                        return
                    aw_preset, aw_matches, _ = search_oral_peers(
                        candidate,
                        v_name,
                        ref_year=yr,
                        top_k=max(16, need_aw * 3),
                        allow_spotlight_fallback=False,
                        min_required=1,
                        allowed_tiers=AWARD_TIERS,
                    )
                    if aw_preset is None:
                        continue
                    aw_matches = [p for p in aw_matches if _distinct(p)]
                    if not aw_matches:
                        continue
                    aw_res = download_preset_peers(
                        aw_preset,
                        aw_matches,
                        k=need_aw + 2,
                        cache_dir=directory,
                        max_attempts=max(12, len(aw_matches)),
                        timeout=15,
                    )
                    prov_now = read_peer_provenance(directory)
                    award_refs.extend(
                        _load_paths(
                            aw_res["pdf_paths"],
                            prov_now,
                            AWARD_TIERS,
                            allowed_years={yr},
                            allowed_venues={v_norm},
                            limit=need_aw,
                        )
                    )

        # 1. Guaranteed Best / Award / Nominee ceiling anchors (target venue ref_year, then ref_year - 1)
        if target_awards > 0:
            _fetch_awards_up_to(target_awards, include_sisters=False)

        # 2. Fill remaining slots:
        #    (a) same-field Oral peers (ICLR, NeurIPS, ...)
        #    (b) Spotlight fallback (ICML, CVPR, ...)
        #    (c) Nearest sister-venue Best / Oral peers (e.g., ISCA <-> MICRO/ASPLOS/HPCA, OSDI <-> SOSP)
        #    (d) Disjoint same-field accepted main-track peers only if still short after sister venues.
        need_other = max(0, k - len(award_refs))
        if need_other > 0:
            preset, matches, used_tiers = search_oral_peers(
                candidate,
                venue,
                ref_year=year,
                top_k=max(45, need_other * 4),
                allow_spotlight_fallback=False,
                min_required=need_other,
                allowed_tiers=ORAL_ONLY_TIERS,
            )
            matches = [p for p in matches if _distinct(p)]
            if len(matches) < need_other and allow_spotlight_fallback:
                spot_tiers = frozenset({"oral", "spotlight"})
                preset, matches, used_tiers = search_oral_peers(
                    candidate,
                    venue,
                    ref_year=year,
                    top_k=max(45, need_other * 4),
                    allow_spotlight_fallback=False,
                    min_required=need_other,
                    allowed_tiers=spot_tiers,
                )
                matches = [p for p in matches if _distinct(p)]
            if len(matches) < need_other and allow_spotlight_fallback:
                # Target venue lacks enough Oral/Spotlight peers (e.g., ISCA, MICRO, ASPLOS, HPCA, OSDI, SOSP):
                # first expand Best Papers & Nominees across target venue (2 years) + nearest sister venues!
                expanded_quota = min(k, max(target_awards, AWARD_ONLY_VENUE_QUOTA))
                if expanded_quota > len(award_refs):
                    _fetch_awards_up_to(expanded_quota, include_sisters=True)
                    target_awards = max(target_awards, len(award_refs))
                need_other = max(0, k - len(award_refs))
                # If still short, try nearest sister-venue Orals before falling back to main accepted peers
                if need_other > 0:
                    for sis in SISTER_VENUES.get(norm_venue.lower(), ()):
                        if len(other_refs) >= need_other:
                            break
                        s_preset, s_matches, s_tiers = search_oral_peers(
                            candidate, sis, ref_year=year, top_k=max(24, need_other * 3),
                            allow_spotlight_fallback=False, min_required=1, allowed_tiers=ORAL_ONLY_TIERS,
                        )
                        s_matches = [p for p in s_matches if _distinct(p)]
                        if s_preset is not None and s_matches:
                            s_res = download_preset_peers(
                                s_preset, s_matches, k=need_other - len(other_refs) + 2,
                                cache_dir=directory, max_attempts=max(12, len(s_matches)), timeout=15,
                            )
                            prov_now = read_peer_provenance(directory)
                            other_refs.extend(
                                _load_paths(
                                    s_res["pdf_paths"], prov_now, s_tiers,
                                    allowed_years={int(year)}, allowed_venues={normalize_venue_name(sis)},
                                )
                            )
                need_other = max(0, k - len(award_refs))
                # Main-track peers only top up a basket that already has a Best/Award or sister Oral peer;
                # with none, the pool stays empty and Stage 2 reports `unavailable`.
                if len(other_refs) < need_other and (award_refs or other_refs):
                    preset, matches, used_tiers = search_oral_peers(
                        candidate,
                        venue,
                        ref_year=year,
                        top_k=max(45, need_other * 4),
                        allow_spotlight_fallback=False,
                        min_required=need_other - len(other_refs),
                        allowed_tiers=MAIN_TIERS,
                    )
                    matches = [p for p in matches if _distinct(p)]
            if need_other > len(other_refs) and preset is not None and len(matches) >= (need_other - len(other_refs)):
                rem = need_other - len(other_refs)
                res = download_preset_peers(
                    preset,
                    matches,
                    k=rem + 3,
                    cache_dir=directory,
                    max_attempts=max(24, rem * 3),
                    timeout=15,
                )
                prov_now = read_peer_provenance(directory)
                other_refs.extend(
                    _load_paths(
                        res["pdf_paths"],
                        prov_now,
                        used_tiers,
                        allowed_years={int(year)},
                    )
                )
    else:
        paths = sorted(directory.glob("*.pdf")) if directory.is_dir() else []
        prov_local = read_peer_provenance(directory) if directory.is_dir() else {}
        allowed_all = (TOP_TIER_FALLBACK | MAIN_TIERS) if allow_spotlight_fallback else ORAL_TIERS
        local_venues = {norm_venue, *(normalize_venue_name(s) for s in SISTER_VENUES.get(norm_venue.lower(), ()))}
        if target_awards > 0 and prov_local:
            award_refs = _load_paths(
                paths,
                prov_local,
                AWARD_TIERS,
                allowed_years=allowed_award_years,
                allowed_venues=local_venues,
                limit=max(target_awards, AWARD_ONLY_VENUE_QUOTA),
            )
        other_refs = _load_paths(
            paths,
            prov_local,
            allowed_all - AWARD_TIERS if prov_local else allowed_all,
            allowed_years=allowed_award_years,
            allowed_venues=local_venues,
        )
        # Auto-tag local PDFs (e.g., paywalled ISCA/MICRO Best Papers & Nominees dropped into --oral-refs-dir)
        # against our bundled preset award catalog when no sidecar provenance file is present.
        if not prov_local and other_refs:
            known_awards: list[tuple[str, str]] = []
            for yr in (int(year), int(year) - 1):
                _, aw_list, _ = search_oral_peers(
                    candidate, venue, ref_year=yr, top_k=30,
                    allow_spotlight_fallback=False, min_required=1, allowed_tiers=AWARD_TIERS,
                )
                for rec in aw_list:
                    known_awards.append((str(rec.get("title") or ""), str(rec.get("award_name") or "Best Paper")))
            if known_awards:
                re_other: list[RawPaper] = []
                for p in other_refs:
                    matched_aw = next(
                        (an for t, an in known_awards if title_jaccard(title_tokens(p.title), title_tokens(t)) >= 0.72),
                        None,
                    )
                    if matched_aw is not None:
                        p.label = "award"
                        p.metadata["award_name"] = matched_aw
                        p.metadata.pop("tier_unverified", None)
                        award_refs.append(p)
                    else:
                        re_other.append(p)
                if award_refs:
                    other_refs = re_other
        # As in fetch mode, main-track peers only top up a basket that already has a Best/Award,
        # Oral or Spotlight peer; with none, the pool stays empty and Stage 2 reports `unavailable`.
        if not award_refs and not any(p.label in TOP_TIER_FALLBACK for p in other_refs):
            other_refs = []
        # Keep the `target_awards` closest awards when non-award peers can fill the rest of K, and
        # expand toward K only when they cannot (e.g., ISCA).
        target_awards = min(len(award_refs), max(target_awards, k - len(other_refs)))
        award_refs = closest_pool(candidate, award_refs, k=target_awards, min_pages=min_pages).valid_refs

    provenance = read_peer_provenance(directory) if directory.is_dir() else {}
    need_other = max(0, k - len(award_refs))
    other_pool = (
        closest_pool(candidate, other_refs, k=need_other, provenance=provenance, min_pages=min_pages)
        if need_other > 0
        else audit_reference_pool(candidate, [], required_k=0, min_pages=min_pages)
    )
    selected_refs = [*award_refs[:target_awards], *other_pool.valid_refs[:need_other]]
    if not award_refs and not any(p.label in TOP_TIER_FALLBACK for p in selected_refs):
        selected_refs = []
    combined = audit_reference_pool(
        candidate, selected_refs, required_k=k, min_pages=min_pages, peer_provenance=provenance
    )
    # Gate relevance on the same-field non-award slots when awards are present as ceiling anchors,
    # so domain-adjacent Best Papers never cause false low-relevance blocks.
    if award_refs and other_pool.valid_refs:
        combined.low_relevance = other_pool.low_relevance
        if not other_pool.low_relevance:
            combined.issues = [iss for iss in combined.issues if "topic similarity" not in iss.lower()]
    cohort_tier, _, _ = cohort_tier_summary([r.label for r in combined.valid_refs])
    return combined, cohort_tier
