"""Protocol integrity enforcement and reference-pool quality auditing.

Ensures AI agents and automated scripts cannot silently degrade the P-Accept
evaluation flow (e.g., running with <10 peers, skipping topic-matched search,
dropping permutations, or turning off vision/pairwise checks) without explicit
user permission via ``--allow-nonstandard-protocol "<reason>"``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from p_accept.blind import RawPaper

STANDARD_MIN_K = 10
STANDARD_MIN_PERMUTATIONS = 3
STANDARD_REF_SELECTION = "topic_matched"
MIN_PEER_PAGES = 4
MIN_MEAN_TOPIC_SIMILARITY = 0.035
LOW_PEER_SIM_THRESHOLD = 0.015
MAX_LOW_SIM_PEERS = 5
PEER_SOURCE_LABELS = {
    "official_proceedings": ("Official PDF", "官方录用版"),
    "arxiv_venue_verified": ("arXiv Verified", "arXiv 录用核验版"),
    "arxiv_preprint": ("arXiv Preprint", "arXiv 预印本"),
    "local_pdf": ("Local PDF", "本地 PDF"),
}


def format_peer_provenance(counts: dict[str, int], *, lang: str = "en") -> str:
    """Format source counts consistently across report renderers."""
    return " · ".join(
        f"{labels[lang == 'zh']} {counts[source]}"
        for source, labels in PEER_SOURCE_LABELS.items() if counts.get(source)
    )


@dataclass
class ReferencePeerAudit:
    paper_id: str
    title: str
    pages: int
    topic_similarity: float
    sha256_short: str
    source_path: str = ""
    provenance: str = "local_pdf"
    source_url: str | None = None
    tier: str | None = None
    award_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PoolAuditResult:
    valid_refs: list[RawPaper]
    peer_audits: list[ReferencePeerAudit]
    mean_topic_similarity: float
    min_topic_similarity: float
    rejected_duplicates: list[str] = field(default_factory=list)
    rejected_self_matches: list[str] = field(default_factory=list)
    rejected_short_pdfs: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    low_relevance: bool = False


def validate_protocol_args(args: Any) -> list[str]:
    """Return all deviations from the P-Accept Standard Protocol in CLI args."""
    deviations: list[str] = []
    k_val = int(getattr(args, "k", STANDARD_MIN_K))
    if k_val < STANDARD_MIN_K:
        deviations.append(
            f"--k {k_val} < {STANDARD_MIN_K} (Standard Protocol requires at least {STANDARD_MIN_K} prior-year accepted peers)"
        )
    m_val = int(getattr(args, "permutations", STANDARD_MIN_PERMUTATIONS))
    if m_val < STANDARD_MIN_PERMUTATIONS:
        deviations.append(
            f"--permutations {m_val} < {STANDARD_MIN_PERMUTATIONS} (Standard Protocol requires at least {STANDARD_MIN_PERMUTATIONS} blind permutations)"
        )
    ref_sel = str(getattr(args, "ref_selection", STANDARD_REF_SELECTION))
    if ref_sel != STANDARD_REF_SELECTION:
        deviations.append(
            f"--ref-selection {ref_sel} != '{STANDARD_REF_SELECTION}' (skipped same-field peer matching)"
        )
    if bool(getattr(args, "no_vision", False)):
        deviations.append("--no-vision enabled (blind-masked page visual audit disabled)")
    if bool(getattr(args, "no_pairwise", False)):
        deviations.append("--no-pairwise enabled (Stage C direct Advocate+Skeptic duels disabled)")
    if bool(getattr(args, "no_swap_pairwise", False)):
        deviations.append("--no-swap-pairwise enabled (bidirectional A/B+B/A swap de-biasing disabled)")
    if bool(getattr(args, "joint_dims", False)):
        deviations.append("--joint-dims enabled (independent KV-cached aspect forks disabled)")
    from p_accept.sanity import validate_model_gate

    explicit_models = [
        str(m).strip()
        for m in (getattr(args, "model", None), getattr(args, "ensemble_model", None))
        if m and str(m).strip().lower() != "auto"
    ]
    deviations.extend(validate_model_gate(explicit_models))
    return deviations


def _paper_content_hash(paper: RawPaper) -> str:
    if paper.source_path:
        p = Path(paper.source_path)
        if p.exists() and p.is_file():
            return hashlib.sha256(p.read_bytes()).hexdigest()
    norm = " ".join((paper.raw_text or "").lower().split())[:20000]
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def _pdf_page_count(source_path: str) -> int:
    if not source_path:
        return 0
    p = Path(source_path)
    if not p.exists() or p.suffix.lower() != ".pdf":
        return 0
    try:
        import pymupdf

        with pymupdf.open(str(p)) as doc:
            return len(doc)
    except Exception:
        return 0


def _snippet(paper: RawPaper) -> str:
    base = paper.abstract or paper.raw_text[:4000]
    return f"{paper.title}\n{base}".strip()


def audit_reference_pool(
    candidate: RawPaper,
    refs: list[RawPaper],
    *,
    required_k: int = STANDARD_MIN_K,
    ref_selection: str = STANDARD_REF_SELECTION,
    min_pages: int = MIN_PEER_PAGES,
    min_mean_similarity: float = MIN_MEAN_TOPIC_SIMILARITY,
    peer_provenance: dict[str, dict] | None = None,
) -> PoolAuditResult:
    """Audit reference peers for self-leakage, duplicates, page validity, and subfield relevance."""
    cand_hash = _paper_content_hash(candidate)
    cand_snip = _snippet(candidate)

    seen_hashes: set[str] = set()
    valid_refs: list[RawPaper] = []
    rejected_dups: list[str] = []
    rejected_self: list[str] = []
    rejected_short: list[str] = []
    hashes_for_valid: list[str] = []
    pages_for_valid: list[int] = []

    for r in refs:
        rh = _paper_content_hash(r)
        if rh == cand_hash:
            rejected_self.append(r.paper_id)
            continue
        if rh in seen_hashes:
            rejected_dups.append(r.paper_id)
            continue
        n_pages = _pdf_page_count(r.source_path)
        if r.source_path and Path(r.source_path).suffix.lower() == ".pdf" and 0 < n_pages < min_pages:
            rejected_short.append(f"{r.paper_id} ({n_pages}p)")
            continue
        seen_hashes.add(rh)
        valid_refs.append(r)
        hashes_for_valid.append(rh[:12])
        pages_for_valid.append(n_pages)

    # Compute TF-IDF cosine similarity between candidate and every valid peer
    sims: list[float] = []
    peer_sims = np.zeros((len(valid_refs), len(valid_refs)))
    if valid_refs:
        try:
            vec = TfidfVectorizer(max_features=5000, stop_words="english")
            mat = vec.fit_transform([cand_snip] + [_snippet(r) for r in valid_refs])
            sim_arr = (mat[0] @ mat[1:].T).toarray().ravel()
            sims = [float(x) for x in sim_arr]
            peer_sims = (mat[1:] @ mat[1:].T).toarray()
        except Exception:
            sims = [0.0] * len(valid_refs)

    # Guard against near-identical candidate or peer text under a re-encoded PDF.
    # The first copy in input order is kept.
    filtered_refs: list[RawPaper] = []
    kept_idx: list[int] = []
    peer_audits: list[ReferencePeerAudit] = []
    for i, (r, rh_short, n_pages, sim) in enumerate(zip(valid_refs, hashes_for_valid, pages_for_valid, sims)):
        if sim >= 0.96:
            rejected_self.append(f"{r.paper_id} (text-sim={sim:.2f})")
            continue
        dup_of = next((j for j in kept_idx if peer_sims[i, j] >= 0.96), None)
        if dup_of is not None:
            rejected_dups.append(f"{r.paper_id} (text-sim={peer_sims[i, dup_of]:.2f} to {valid_refs[dup_of].paper_id})")
            continue
        kept_idx.append(i)
        filtered_refs.append(r)
        source = (peer_provenance or {}).get(Path(r.source_path).name, {}) if r.source_path else {}
        # Catalog titles are often cleaner than embedded PDF metadata (used for reporting only).
        clean_title = str(source.get("title") or r.title or r.paper_id).strip()
        provenance = source.get("provenance")
        raw_tier = source.get("tier") or r.metadata.get("tier")
        tier_val = str(raw_tier).strip().lower() if isinstance(raw_tier, str) and raw_tier.strip() else None
        raw_award = source.get("award_name") or r.metadata.get("award_name")
        award_val = str(raw_award).strip() if isinstance(raw_award, str) and raw_award.strip() else None
        peer_audits.append(
            ReferencePeerAudit(
                paper_id=r.paper_id,
                title=clean_title,
                pages=n_pages,
                topic_similarity=round(sim, 4),
                sha256_short=rh_short,
                source_path=r.source_path,
                provenance=provenance if isinstance(provenance, str) and provenance in PEER_SOURCE_LABELS else "local_pdf",
                source_url=source["source_url"] if isinstance(source.get("source_url"), str) else None,
                tier=tier_val,
                award_name=award_val,
            )
        )

    final_sims = [p.topic_similarity for p in peer_audits]
    mean_sim = float(np.mean(final_sims)) if final_sims else 0.0
    min_sim = float(np.min(final_sims)) if final_sims else 0.0
    low_sim_count = sum(1 for s in final_sims if s < LOW_PEER_SIM_THRESHOLD)

    issues: list[str] = []
    if rejected_self:
        issues.append(f"Removed candidate self-match(es) from reference pool: {', '.join(rejected_self[:4])}")
    if rejected_dups:
        issues.append(f"Removed {len(rejected_dups)} duplicate peer PDF(s): {', '.join(rejected_dups[:4])}")
    if rejected_short:
        issues.append(f"Removed {len(rejected_short)} non-paper/short PDF(s) (<{min_pages} pages): {', '.join(rejected_short[:4])}")
    if len(filtered_refs) < required_k:
        issues.append(
            f"Only {len(filtered_refs)}/{required_k} unique valid prior-year accepted peers available "
            f"(Standard Protocol requires at least {required_k})"
        )

    low_relevance = False
    if ref_selection == STANDARD_REF_SELECTION and filtered_refs:
        if mean_sim < min_mean_similarity or low_sim_count >= MAX_LOW_SIM_PEERS:
            low_relevance = True
            issues.append(
                f"Reference pool failed same-field relevance check (mean TF-IDF cosine={mean_sim:.3f} < {min_mean_similarity:.3f}, "
                f"{low_sim_count}/{len(filtered_refs)} peers below {LOW_PEER_SIM_THRESHOLD:.3f}). "
                f"Do not evaluate against unrelated/off-topic papers."
            )

    return PoolAuditResult(
        valid_refs=filtered_refs,
        peer_audits=peer_audits,
        mean_topic_similarity=round(mean_sim, 4),
        min_topic_similarity=round(min_sim, 4),
        rejected_duplicates=rejected_dups,
        rejected_self_matches=rejected_self,
        rejected_short_pdfs=rejected_short,
        issues=issues,
        low_relevance=low_relevance,
    )


def build_protocol_receipt(
    *,
    deviations: list[str],
    override_reason: str | None,
    k_refs: int,
    permutations: int,
    ref_selection: str,
    ref_source: str,
    ref_year: int | None,
    vision: bool,
    independent_dims: bool,
    pairwise: bool,
    bidirectional_pairwise: bool,
    blinding_audit_passed: bool,
    pool_audit: PoolAuditResult | None = None,
    offline_isolation_mode: str = "hard_sandbox",
    sanity_check: dict[str, Any] | None = None,
    weak_model_override_reason: str | None = None,
) -> dict[str, Any]:
    """Build a tamper-visible Protocol Compliance Receipt embedded in JSON/MD/PDF reports."""
    all_devs = list(deviations)
    if k_refs < STANDARD_MIN_K and not any("peers" in d for d in all_devs):
        all_devs.append(f"Evaluated with K={k_refs} < {STANDARD_MIN_K} peers")
    if pool_audit is not None and pool_audit.low_relevance:
        all_devs.append(
            f"Low same-field peer similarity (mean TF-IDF={pool_audit.mean_topic_similarity:.3f})"
        )
    if sanity_check is not None and sanity_check.get("status") == "fail":
        all_devs.append(str(sanity_check.get("summary") or "Runtime peer-tier sanity check failed"))

    proto_ov = (override_reason or "").strip() or None
    weak_ov = (weak_model_override_reason or "").strip() or None
    if proto_ov and weak_ov:
        combined_ov: str | None = f"{proto_ov}; Weak-model override: {weak_ov}"
    elif proto_ov:
        combined_ov = proto_ov
    elif weak_ov:
        combined_ov = f"Weak-model override: {weak_ov}"
    else:
        combined_ov = None

    compliant = len(all_devs) == 0 and combined_ov is None
    peers = pool_audit.peer_audits if pool_audit else []
    receipt: dict[str, Any] = {
        "compliant": compliant,
        "status_label": "STANDARD PROTOCOL VERIFIED" if compliant else "NON-STANDARD OVERRIDE",
        "override_reason": combined_ov,
        "protocol_override_reason": proto_ov,
        "weak_model_override_reason": weak_ov,
        "deviations": all_devs,
        "k_refs": int(k_refs),
        "permutations": int(permutations),
        "ref_selection": ref_selection,
        "ref_source": ref_source,
        "ref_year": ref_year,
        "vision": bool(vision),
        "independent_dims": bool(independent_dims),
        "pairwise": bool(pairwise),
        "bidirectional_pairwise": bool(bidirectional_pairwise),
        "blinding_audit_passed": bool(blinding_audit_passed),
        "offline_isolated": True,
        "offline_isolation_mode": offline_isolation_mode,
        "mean_topic_similarity": pool_audit.mean_topic_similarity if pool_audit else None,
        "min_topic_similarity": pool_audit.min_topic_similarity if pool_audit else None,
        "references": [peer.to_dict() for peer in peers],
        "provenance_counts": dict(Counter(peer.provenance for peer in peers)),
    }
    if sanity_check is not None:
        receipt["sanity_check"] = sanity_check
        receipt["peer_alignment"] = sanity_check.get("alignment")
    return receipt


def format_protocol_block_error(
    *,
    title: str,
    violations: list[str],
    next_steps: list[str],
) -> str:
    """Format a clear stderr block instructing AI agents to stop and ask the user."""
    lines = [
        "",
        f"[PROTOCOL GUARD — USER PERMISSION REQUIRED] {title}",
        "-" * 72,
    ]
    for idx, v in enumerate(violations, start=1):
        lines.append(f"  {idx}. {v}")
    lines.append("")
    lines.append("AI AGENT RULE: Do NOT silently modify the P-Accept protocol, reduce K < 10,")
    lines.append("skip same-field peer search, or pass --allow-nonstandard-protocol without")
    lines.append("explicit user permission. Stop and ask the user how they want to proceed:")
    for step in next_steps:
        lines.append(f"  • {step}")
    lines.append("-" * 72)
    return "\n".join(lines)
