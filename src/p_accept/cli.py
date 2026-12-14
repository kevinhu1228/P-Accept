"""Command-line interface for P-Accept: fetch-refs, blind, evaluate, calibrate, report."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import chain, islice
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from p_accept.blind import (
    RawPaper,
    _strip_preamble_keep_from_abstract,
    blind_paper,
    blind_pdf_file,
    compute_equalized_cohort_budget,
    create_sealed_pool,
    render_blind_page_montages,
)
from p_accept.calibration import MonotoneBordaCalibrator
from p_accept.dossier import (
    TechnicalDossier,
    extract_dossier,
)
from p_accept.evaluators import (
    BaseOfflineEvaluator,
    CheckpointStore,
    EXIT_SUBAGENT_PENDING,
    SubagentTasksPending,
    create_evaluator,
    export_subagent_tasks,
    resolve_evaluator_spec,
    submit_subagent_results,
)
from p_accept.fetchers import (
    extract_candidate_topic_query,
    fetch_arxiv_references,
    fetch_openalex_references,
    fetch_venue_references,
    iter_local_pdfs,
    load_local_pdf_dir,
    suggest_same_field_papers,
)
from p_accept.oral import (
    AWARD_QUOTA,
    ORAL_K,
    classify_oral_standing,
    cohort_tier_summary,
    eligible as oral_eligible,
    format_basket_mix,
    oral_references,
    search_oral_peers,
)
from p_accept.presets import (
    download_preset_peers,
    list_presets,
    min_pages_for_venue,
    normalize_venue_name,
    peer_source_priority,
    read_peer_provenance,
    search_preset_peers,
)
from p_accept.ranking import (
    DIMENSIONS,
    DirectPairwiseResult,
    aggregate_pairwise_results,
    aggregate_rank_results,
    compute_symmetric_borda,
    run_comparative_ranking,
    run_direct_pairwise_verification,
    select_pairwise_anchors,
)
from p_accept.protocol import (
    MIN_PEER_PAGES,
    PoolAuditResult,
    STANDARD_MIN_K,
    audit_reference_pool,
    build_protocol_receipt,
    format_protocol_block_error,
    validate_protocol_args,
)
from p_accept.report import format_report_markdown
from p_accept.resources import bundled_path
from p_accept.sanity import (
    build_peer_entries_from_stage,
    classify_evaluator_model,
    compute_peer_alignment,
    enrich_peer_tiers_from_presets,
    evaluate_peer_sanity_check,
    validate_model_gate,
)

DEFAULT_VENUES_YAML = bundled_path("configs", "venues.yaml")
DEFAULT_WEIGHTS_JSON = bundled_path("configs", "calibration_weights.json")


def lookup_venue_params(
    venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML
) -> tuple[float, float | None, float | None]:
    """Resolve (accept_rate pi_v, noise_ratio_v, n_reviewers) from configs/venues.yaml."""
    if not venues_yaml.exists():
        return 0.25, None, None
    cfg = yaml.safe_load(venues_yaml.read_text(encoding="utf-8")) or {}
    venues = cfg.get("venues") or {}
    key_map = {k.lower(): k for k in venues}
    canon = key_map.get(venue.strip().lower())
    if not canon:
        return 0.25, None, None
    vinfo = venues[canon]
    pi_v = float(vinfo.get("default_accept_rate", 0.25))
    noise_v = float(vinfo["noise_ratio_v"]) if "noise_ratio_v" in vinfo else None
    n_rev = float(vinfo["n_reviewers"]) if "n_reviewers" in vinfo else None
    if year is not None and isinstance(vinfo.get("by_year"), dict):
        yinfo = vinfo["by_year"].get(year) or vinfo["by_year"].get(str(year))
        if isinstance(yinfo, dict):
            if "accept_rate" in yinfo:
                pi_v = float(yinfo["accept_rate"])
            if "noise_ratio_v" in yinfo:
                noise_v = float(yinfo["noise_ratio_v"])
            if "n_reviewers" in yinfo:
                n_rev = float(yinfo["n_reviewers"])
    return pi_v, noise_v, n_rev


def lookup_venue_accept_rate(venue: str, year: int | None = None, venues_yaml: Path = DEFAULT_VENUES_YAML) -> float:
    """Resolve historical venue acceptance rate pi_v from configs/venues.yaml."""
    return lookup_venue_params(venue, year=year, venues_yaml=venues_yaml)[0]


def _first_line_title(text: str) -> str:
    return next((line.strip().lstrip("# ").strip() for line in text.splitlines() if line.strip()), "")


def _load_candidate(path: Path) -> RawPaper:
    if path.suffix.lower() == ".pdf":
        return blind_pdf_file(path, paper_id=f"CAND_{path.stem}", label="candidate")
    text = path.read_text(encoding="utf-8")
    title = _first_line_title(text) if path.suffix.lower() in {".txt", ".md"} else ""
    return RawPaper(
        paper_id=f"CAND_{path.stem}",
        title=title or path.stem,
        raw_text=text,
        source_path=str(path),
        label="candidate",
    )


def cmd_presets(args: argparse.Namespace) -> int:
    entries = list_presets()
    if args.venue:
        venue = normalize_venue_name(args.venue).casefold()
        entries = [entry for entry in entries if entry["venue"].casefold() == venue]
    if args.json:
        print(json.dumps(entries, ensure_ascii=False, indent=2))
    else:
        print(f"{'Venue':<10} {'Year':>4}  {'Domain':<28} {'Papers':>7} {'Direct PDFs':>11}")
        for entry in entries:
            print(
                f"{entry['venue']:<10} {entry['year']:>4}  {entry['domain']:<28} "
                f"{entry['count']:>7} {entry['direct_pdf_count']:>11}"
            )
    return 0


def cmd_search_peers(args: argparse.Namespace) -> int:
    path = Path(args.candidate)
    candidate = _load_candidate(path)
    title = candidate.title
    query_text = candidate.abstract or candidate.raw_text
    if path.suffix.lower() == ".pdf" and not candidate.abstract:
        abstract, _, _ = _strip_preamble_keep_from_abstract(candidate.raw_text, title=title)
        query_text = abstract or candidate.raw_text
    elif path.suffix.lower() in {".txt", ".md"}:
        title = _first_line_title(candidate.raw_text)
    if getattr(args, "oral_only", False):
        preset, matches, _ = search_oral_peers(
            candidate,
            args.venue,
            target_year=args.year,
            ref_year=args.ref_year,
            top_k=args.top,
            allow_spotlight_fallback=False,
            min_required=1,
        )
    else:
        preset, matches = search_preset_peers(
            query_text, args.venue, target_year=args.year, ref_year=args.ref_year,
            top_k=args.top, candidate_title=title,
        )
    paths = []
    if preset is not None and matches and args.download_dir is not None:
        result = download_preset_peers(preset, matches, k=args.k, cache_dir=args.download_dir)
        paths = result["pdf_paths"]

    if args.json:
        print(json.dumps({
            "preset": preset, "matches": matches, "pdf_paths": [str(pdf) for pdf in paths],
        }, ensure_ascii=False, indent=2))
    elif preset is None:
        print(f"No preset catalog found for {args.venue}.")
    elif not matches and getattr(args, "oral_only", False):
        print(f"No tagged oral or award peers found for {args.venue} {preset['year']}.")
    else:
        print(f"{preset['venue']} {preset['year']} accepted peers")
        print(f"{'Rank':>4} {'Similarity':>10}  {'Tier':<10}  Title / PDF or DOI")
        for rank, paper in enumerate(matches, start=1):
            link = paper.get("pdf_url") or paper.get("doi") or ""
            print(f"{rank:>4} {paper['similarity']:>10.4f}  {paper.get('tier', ''):<10}  {paper['title']}")
            if link:
                print(f"                             {link}")
        if args.download_dir is not None:
            print(f"Downloaded or reused {len(paths)} PDF(s)")
            for pdf in paths:
                print(pdf)
    return 0


def cmd_fetch_refs(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.source == "auto":
        saved = fetch_venue_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Auto-fetched {len(saved)} verified {args.venue} {args.year} PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "openalex":
        saved = fetch_openalex_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Downloaded {len(saved)} OpenAlex PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "arxiv":
        saved = fetch_arxiv_references(
            venue=args.venue,
            year=args.year,
            out_dir=out_dir,
            count=args.count,
            topic=args.topic or "",
        )
        print(f"Downloaded {len(saved)} arXiv PDFs into {out_dir}")
        for p in saved:
            print(f"  - {p}")
        return 0
    if args.source == "local":
        src = Path(args.local_dir)
        pdfs = sorted(src.glob("*.pdf"))[: args.count]
        out_dir.mkdir(parents=True, exist_ok=True)
        for p in pdfs:
            dest = out_dir / p.name
            if not dest.exists():
                dest.symlink_to(p.resolve())
        print(f"Linked {len(pdfs)} local PDFs into {out_dir}")
        return 0
    print(f"Unsupported source: {args.source}", file=sys.stderr)
    return 1


def cmd_blind(args: argparse.Namespace) -> int:
    cand = _load_candidate(Path(args.candidate))
    refs = load_local_pdf_dir(Path(args.refs_dir), venue=args.venue or "", limit=args.k)
    if not refs:
        print(f"No PDF reference papers found in {args.refs_dir}", file=sys.stderr)
        return 1

    pool = create_sealed_pool(
        cand,
        refs,
        max_body_chars=args.max_chars,
        include_title=False,
        strict=True,
    )
    arena, manifest = pool.save(args.out_dir, args.sealed_dir)
    print(f"Blinded & shuffled {len(pool.papers)} papers (ALL passed automated leakage audit).")
    print(f"  Blind arena (safe for offline evaluator): {arena}")
    print(f"  Sealed key map (DO NOT pass to evaluator): {manifest}")
    return 0


def _run_single_model_stages(
    model_spec: str,
    cand: RawPaper,
    cand_blind_text: str,
    cand_imgs: list[str] | None,
    refs: list[RawPaper],
    ref_blind_texts: list[str],
    ref_imgs_list: list[list[str] | None],
    *,
    prompt_ver: str,
    permutations: int,
    seed: int,
    workers: int,
    ckpt: CheckpointStore | None,
    independent_dims: bool = True,
    evaluator: BaseOfflineEvaluator | None = None,
) -> tuple[TechnicalDossier, Any]:
    """Run parallel Stage A dossiers and Stage B blind multi-permutation ranking for one evaluator."""
    ev = evaluator if evaluator is not None else create_evaluator(model_spec)
    ev_vision = bool(getattr(ev, "supports_vision", True))
    all_jobs: list[tuple[str, str, list[str] | None]] = [
        (cand.paper_id, cand_blind_text, cand_imgs if ev_vision else None)
    ]
    for r, r_txt, r_imgs in zip(refs, ref_blind_texts, ref_imgs_list):
        all_jobs.append((r.paper_id, r_txt, r_imgs if ev_vision else None))

    dossiers_by_id: dict[str, TechnicalDossier] = {}
    if workers <= 1:
        for pid, txt, imgs in all_jobs:
            dossiers_by_id[pid] = extract_dossier(
                pid, txt, ev, checkpoint=ckpt, prompt_version=prompt_ver, image_paths=imgs
            )
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(
                    extract_dossier,
                    pid,
                    txt,
                    ev,
                    checkpoint=ckpt,
                    prompt_version=prompt_ver,
                    image_paths=imgs,
                ): pid
                for pid, txt, imgs in all_jobs
            }
            for fut in as_completed(futs):
                pid = futs[fut]
                dossiers_by_id[pid] = fut.result()

    cand_dossier = dossiers_by_id[cand.paper_id]
    ref_dossiers = [dossiers_by_id[r.paper_id] for r in refs]
    if getattr(ev, "is_host_subagent", False) and ev.pending_tasks:
        raise SubagentTasksPending("stage_a", ev.consume_pending_tasks())
    rank_res = run_comparative_ranking(
        cand_dossier,
        ref_dossiers,
        ev,
        n_permutations=permutations,
        seed=seed,
        checkpoint=ckpt,
        prompt_version=prompt_ver,
        workers=workers,
        independent_dims=independent_dims,
    )
    return cand_dossier, rank_res


def _evaluate_cohort_sanity(
    *,
    references: list[Any],
    peer_audits: list[Any] | None,
    ensemble_rank: Any,
    per_model_results: list[tuple[str, Any, Any]],
    models_to_run: list[str],
    strict_gate: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute pooled and per-model peer alignment and exact-permutation sanity check."""
    pooled_entries = build_peer_entries_from_stage(references, peer_audits, ensemble_rank)
    pooled_align = compute_peer_alignment(pooled_entries)
    pooled_sanity = evaluate_peer_sanity_check(
        pooled_align,
        model_specs=models_to_run,
        strict_gate=strict_gate,
    )

    per_model_checks: list[dict[str, Any]] = []
    if len(per_model_results) > 1:
        for m_spec, _, r_res in per_model_results:
            m_entries = build_peer_entries_from_stage(references, peer_audits, r_res)
            m_align = compute_peer_alignment(m_entries)
            m_sanity = evaluate_peer_sanity_check(
                m_align,
                model_specs=[m_spec],
                strict_gate=strict_gate,
            )
            per_model_checks.append(
                {
                    "model": m_spec,
                    "status": m_sanity["status"],
                    "passed": m_sanity["passed"],
                    "verified": m_sanity["verified"],
                    "blocked": m_sanity["blocked"],
                    "summary": m_sanity["summary"],
                    "summary_zh": m_sanity["summary_zh"],
                    "alignment": m_align,
                }
            )
        pooled_sanity["per_model"] = per_model_checks
        failing = [m for m in per_model_checks if m["status"] == "fail"]
        warning = [m for m in per_model_checks if m["status"] == "warn"]
        if failing and pooled_sanity["status"] != "fail":
            worst = failing[0]
            pooled_sanity.update(
                {
                    "status": "fail",
                    "passed": False,
                    "verified": False,
                    "blocked": bool(strict_gate),
                    "summary": f"Ensemble member '{worst['model']}' failed sanity check: {worst['summary']}",
                    "summary_zh": f"集成成员 '{worst['model']}' 未通过分辨力门禁：{worst['summary_zh']}",
                }
            )
        elif warning and pooled_sanity["status"] == "pass":
            worst = warning[0]
            pooled_sanity.update(
                {
                    "status": "warn",
                    "verified": False,
                    "summary": f"Ensemble member '{worst['model']}' had borderline alignment: {worst['summary']}",
                    "summary_zh": f"集成成员 '{worst['model']}' 的 Peer 对齐度偏低：{worst['summary_zh']}",
                }
            )
    return pooled_align, pooled_sanity


class _SanityGateBlocked(Exception):
    """Internal control-flow signal raised right after Stage B when runtime sanity check fails."""

    def __init__(self, sanity: dict[str, Any]) -> None:
        self.sanity = sanity
        super().__init__(sanity.get("summary") or "Sanity check failed")


def _run_blind_cohort_pipeline(
    *,
    cand: RawPaper,
    cand_path: Path,
    refs: list[RawPaper],
    venue: str,
    models_to_run: list[str],
    primary_model: str,
    prompt_ver: str,
    max_chars: int,
    use_vision: bool,
    use_indep: bool,
    use_pairwise: bool,
    use_bidir: bool,
    permutations: int,
    seed: int,
    workers: int,
    ckpt: CheckpointStore | None,
    stage_prefix: str = "",
    strict_pairwise: bool = True,
    post_stage_b_sanity: dict[str, Any] | None = None,
) -> tuple[TechnicalDossier, Any, list[tuple[str, TechnicalDossier, Any]], DirectPairwiseResult | None]:
    """Run blind Stage A + Stage B + Stage C over (candidate + K reference peers)."""
    import secrets as _secrets

    all_raw_items: list[tuple[bool, RawPaper, Path | None]] = [(True, cand, cand_path)]
    for r in refs:
        all_raw_items.append((False, r, Path(r.source_path) if r.source_path else None))
    _rng_blind = _secrets.SystemRandom()
    _rng_blind.shuffle(all_raw_items)

    evaluators_by_spec: dict[str, BaseOfflineEvaluator] = {}
    for m_spec in models_to_run:
        if m_spec not in evaluators_by_spec:
            evaluators_by_spec[m_spec] = create_evaluator(m_spec)

    want_vision = use_vision and cand_path.suffix.lower() == ".pdf"
    eff_vision = want_vision and any(
        getattr(ev, "supports_vision", True) for ev in evaluators_by_spec.values()
    )
    if want_vision and not eff_vision:
        print(
            f"{stage_prefix}[0.5/4] Vision disabled automatically: selected evaluator(s) do not support image inputs."
        )
    eff_max_chars, eff_max_montages = compute_equalized_cohort_budget(
        refs, max_body_chars=max_chars, max_montages=3
    )
    if eff_max_chars < max_chars or eff_max_montages < 3:
        print(
            f"{stage_prefix}[0.5/4] Equalized cohort budget to {eff_max_chars:,} chars & {eff_max_montages} montage(s) "
            f"to match {venue} reference page format."
        )

    blind_by_pid: dict[str, str] = {}
    slot_by_pid: dict[str, int] = {}
    for slot_idx, (_, raw_p, _) in enumerate(all_raw_items, start=1):
        bp = blind_paper(raw_p, f"Paper_{slot_idx:02d}", max_body_chars=eff_max_chars, include_title=False, strict=True)
        blind_by_pid[raw_p.paper_id] = bp.blind_text
        slot_by_pid[raw_p.paper_id] = slot_idx

    cand_blind_text = blind_by_pid[cand.paper_id]
    ref_blind_texts = [blind_by_pid[r.paper_id] for r in refs]
    ref_blind_map = {r.paper_id: blind_by_pid[r.paper_id] for r in refs}

    print(
        f"{stage_prefix}[1/4] Extracting blind Stage A technical dossiers ({1 + len(refs)} papers, "
        f"vision={eff_vision}, workers={workers})..."
    )
    with tempfile.TemporaryDirectory(prefix="p_accept_montages_") as mdir:
        imgs_by_pid: dict[str, list[str] | None] = {}
        for _, raw_p, src_p in all_raw_items:
            slot_idx = slot_by_pid[raw_p.paper_id]
            if eff_vision and src_p is not None and src_p.suffix.lower() == ".pdf" and src_p.exists():
                m_paths = render_blind_page_montages(
                    src_p, Path(mdir) / f"doc_{slot_idx:02d}", max_montages=eff_max_montages
                )
                imgs_by_pid[raw_p.paper_id] = [str(mp) for mp in m_paths]
            else:
                imgs_by_pid[raw_p.paper_id] = None

        cand_imgs = imgs_by_pid[cand.paper_id]
        ref_imgs_list = [imgs_by_pid[r.paper_id] for r in refs]

        dim_mode = "KV-cached independent aspect forks" if use_indep else "joint 6-dim"
        print(
            f"{stage_prefix}[2/4] Running Stage B blind multi-permutation ranking "
            f"(K={len(refs)}, M={permutations}, {dim_mode}, workers={workers})..."
        )
        per_model_results: list[tuple[str, TechnicalDossier, Any]] = []
        for m_spec in models_to_run:
            c_dos, r_res = _run_single_model_stages(
                m_spec,
                cand,
                cand_blind_text,
                cand_imgs,
                refs,
                ref_blind_texts,
                ref_imgs_list,
                prompt_ver=prompt_ver,
                permutations=permutations,
                seed=seed,
                workers=workers,
                ckpt=ckpt,
                independent_dims=use_indep,
                evaluator=evaluators_by_spec[m_spec],
            )
            per_model_results.append((m_spec, c_dos, r_res))

    primary_dossier = per_model_results[0][1]
    ensemble_rank = aggregate_rank_results([r for _, _, r in per_model_results])

    if post_stage_b_sanity is not None:
        _, pre_c_sanity = _evaluate_cohort_sanity(
            references=refs,
            peer_audits=post_stage_b_sanity.get("peer_audits"),
            ensemble_rank=ensemble_rank,
            per_model_results=per_model_results,
            models_to_run=models_to_run,
            strict_gate=bool(post_stage_b_sanity.get("strict_gate", True)),
        )
        post_stage_b_sanity["result"] = pre_c_sanity
        if (
            pre_c_sanity["status"] == "fail"
            and pre_c_sanity["blocked"]
            and not post_stage_b_sanity.get("weak_override")
        ):
            raise _SanityGateBlocked(pre_c_sanity)

    pairwise_res: DirectPairwiseResult | None = None
    if use_pairwise:
        anchors = select_pairwise_anchors(
            ensemble_rank.ref_ordered_keys or [r.paper_id for r in refs],
            ref_blind_map,
            n_anchors=3,
            seed=seed,
        )
        duel_mode = "bidirectional A/B+B/A" if use_bidir else "single-order"
        print(
            f"{stage_prefix}[3/4] Running Stage C parallel direct Advocate+Skeptic pairwise verification "
            f"({len(anchors)} SRSWOR anchors, {duel_mode}, models={len(models_to_run)}, workers={workers})..."
        )
        pw_results: list[DirectPairwiseResult] = []
        for m_spec in models_to_run:
            pw_results.append(
                run_direct_pairwise_verification(
                    cand.paper_id,
                    cand_blind_text,
                    anchors,
                    evaluators_by_spec[m_spec],
                    seed=seed,
                    checkpoint=ckpt,
                    bidirectional=use_bidir,
                    workers=workers,
                    strict=strict_pairwise,
                    k_refs=len(refs),
                )
            )
        pairwise_res = aggregate_pairwise_results(pw_results)
    else:
        print(f"{stage_prefix}[3/4] Skipping Stage C direct pairwise verification (--no-pairwise).")

    return primary_dossier, ensemble_rank, per_model_results, pairwise_res


def _run_stage2_oral_cohort(
    *,
    args: argparse.Namespace,
    cand: RawPaper,
    cand_path: Path,
    stage1_refs: list[RawPaper],
    refs_dir: Path,
    prior_yr: int,
    cal_pred: dict[str, Any],
    models_to_run: list[str],
    prompt_ver: str,
    max_chars: int,
    use_vision: bool,
    use_indep: bool,
    use_pairwise: bool,
    use_bidir: bool,
    workers: int,
    ckpt: CheckpointStore | None,
) -> dict[str, Any]:
    """Run independent Stage-2 top-tier cohort standing when Stage 1 reaches Accept or Strong Accept."""
    pos = cal_pred.get("positioning") or {}
    if not oral_eligible(pos):
        return {"status": "below_threshold"}
    if getattr(args, "no_oral", False):
        return {"status": "disabled"}

    oral_k = max(3, int(getattr(args, "oral_k", ORAL_K) or ORAL_K))
    award_quota = max(0, int(getattr(args, "oral_awards", AWARD_QUOTA) if getattr(args, "oral_awards", None) is not None else AWARD_QUOTA))
    explicit = getattr(args, "oral_refs_dir", None)
    oral_dir = Path(explicit) if explicit else refs_dir / "oral"
    fetch = not (explicit or getattr(args, "refs_dir", None))

    p_pct = float(cal_pred.get("p_accept", 0.0)) * 100.0
    tier_label = str(pos.get("label") or "Accept")
    print(
        f"\n[Stage 2] Your paper has a strong chance of acceptance ({tier_label}, P(Accept) = {p_pct:.1f}%).\n"
        f"          Taking a little extra time to assess its standing among accepted papers by benchmarking\n"
        f"          it in parallel against {oral_k} disjoint top-tier {args.venue} {prior_yr} peers "
        f"(targeting up to {award_quota} Best/Award + {max(0, oral_k - award_quota)} Oral/Spotlight)..."
    )
    try:
        pool, cohort_tier = oral_references(
            cand,
            stage1_refs,
            args.venue,
            prior_yr,
            directory=oral_dir,
            fetch=fetch,
            k=oral_k,
            award_quota=award_quota,
            allow_spotlight_fallback=True,
        )
        if len(pool.valid_refs) < oral_k or pool.low_relevance:
            print(
                f"[Stage 2] Only {len(pool.valid_refs)}/{oral_k} relevant disjoint top-tier peers available "
                f"for {args.venue} {prior_yr}; keeping Stage 1 report without Stage 2 standing.",
                file=sys.stderr,
            )
            return {
                "status": "unavailable",
                "n_valid": len(pool.valid_refs),
                "required_k": oral_k,
                "issues": pool.issues,
            }

        oral_refs = pool.valid_refs[:oral_k]
        oral_audits = pool.peer_audits[:oral_k]
        tier_counts: dict[str, int] = {}
        for r in oral_refs:
            t = str(r.label or "oral").lower()
            tier_counts[t] = tier_counts.get(t, 0) + 1
        cohort_tier, label_en, label_zh = cohort_tier_summary([r.label for r in oral_refs])
        mix_en = format_basket_mix(tier_counts, zh=False)
        mix_zh = format_basket_mix(tier_counts, zh=True)
        _, oral_rank, oral_per_model, oral_pw = _run_blind_cohort_pipeline(
            cand=cand,
            cand_path=cand_path,
            refs=oral_refs,
            venue=f"{args.venue} {label_en}",
            models_to_run=models_to_run,
            primary_model=models_to_run[0],
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            permutations=int(args.permutations),
            seed=int(args.seed) + 1000,
            workers=workers,
            ckpt=ckpt,
            stage_prefix="[Stage 2] ",
            strict_pairwise=True,
        )
    except SubagentTasksPending:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        print(
            f"[Stage 2] Top-tier cohort assessment failed ({type(exc).__name__}: {exc}). "
            "Keeping Stage 1 report unchanged.",
            file=sys.stderr,
        )
        return {"status": "failed", "error_type": type(exc).__name__}

    overall_pct = float(oral_rank.dim_percentiles.get("overall", 0.5))
    accepted_score = overall_pct
    overall_rank = float(oral_rank.dim_mean_ranks.get("overall", (len(oral_refs) + 2) / 2))
    standing = classify_oral_standing(accepted_score, cohort_tier)
    ref_ranks = getattr(oral_rank, "ref_mean_ranks_overall", None) or {}
    award_ids = [r.paper_id for r in oral_refs if str(r.label or "").lower() == "award"]
    awards_beaten = sum(1 for pid in award_ids if pid in ref_ranks and overall_rank < float(ref_ranks[pid]))
    awards_tied = sum(1 for pid in award_ids if pid in ref_ranks and abs(overall_rank - float(ref_ranks[pid])) < 1e-6)
    award_standing = {
        "n_awards": len(award_ids),
        "beaten": awards_beaten,
        "tied": awards_tied,
    }
    aw_note = f" · outranked {awards_beaten}/{len(award_ids)} Best/Award" if award_ids else ""
    print(
        f"[Stage 2] Complete: #{overall_rank:.1f}/{len(oral_refs) + 1} "
        f"(Accepted Score {accepted_score * 100:.0f}% among {mix_en}{aw_note})."
    )
    s2_refs_payload = [
        {
            **p.to_dict(),
            "tier": None if r.metadata.get("tier_unverified") else r.label,
            **({"award_name": r.metadata["award_name"]} if r.metadata.get("award_name") else {}),
            **({"blind_mean_rank": float(ref_ranks[r.paper_id])} if r.paper_id in ref_ranks else {}),
        }
        for p, r in zip(oral_audits, oral_refs)
    ]
    s2_alignment, s2_sanity = _evaluate_cohort_sanity(
        references=s2_refs_payload,
        peer_audits=None,
        ensemble_rank=oral_rank,
        per_model_results=oral_per_model,
        models_to_run=models_to_run,
        strict_gate=False,
    )
    if s2_alignment.get("available"):
        print(f"[Stage 2 Sanity Check] {s2_sanity['summary']}")
    return {
        "status": "scored",
        "methodology": "stage1_cohort_reuse",
        "cohort_tier": cohort_tier,
        "cohort_label": label_en,
        "cohort_label_zh": label_zh,
        "tier_counts": tier_counts,
        "basket_mix": mix_en,
        "basket_mix_zh": mix_zh,
        "award_standing": award_standing,
        "k_refs": len(oral_refs),
        "ref_year": prior_yr,
        "source": "preset" if fetch else "local_manifest",
        "mean_topic_similarity": pool.mean_topic_similarity,
        "overall_percentile": round(overall_pct, 4),
        "accepted_score": round(accepted_score, 4),
        "overall_mean_rank": round(overall_rank, 3),
        "standing": standing,
        "ranking": oral_rank.to_dict(),
        **({"ensemble_rankings": [r.to_dict() for _, _, r in oral_per_model]} if len(oral_per_model) > 1 else {}),
        "pairwise": oral_pw.to_dict() if oral_pw is not None else None,
        "peer_alignment": s2_alignment,
        "sanity_check": s2_sanity,
        "references": [
            {
                **p.to_dict(),
                "tier": r.label,
                **({"award_name": r.metadata["award_name"]} if r.metadata.get("award_name") else {}),
                **({"blind_mean_rank": float(ref_ranks[r.paper_id])} if r.paper_id in ref_ranks else {}),
            }
            for p, r in zip(oral_audits, oral_refs)
        ],
    }


def _load_stage1_pool(
    candidate: RawPaper,
    refs_dir: Path,
    *,
    venue: str,
    k: int,
    ref_selection: str,
    seed: int,
    auto_fetched: bool,
) -> PoolAuditResult:
    """Use spare papers for selection only, then audit the exact Stage 1 cohort."""
    provenance = read_peer_provenance(refs_dir)
    min_pages = min_pages_for_venue(venue) if auto_fetched else MIN_PEER_PAGES
    query = f"{candidate.title}\n{candidate.abstract or candidate.raw_text[:2500]}".strip()

    def audit(peers: list[RawPaper]) -> PoolAuditResult:
        return audit_reference_pool(
            candidate, peers, required_k=k, ref_selection=ref_selection,
            min_pages=min_pages, peer_provenance=provenance,
        )

    # Start with the usual five spares. Parse more only if rejections exhaust them.
    batch_size = k + 5
    candidates = iter_local_pdfs(
        refs_dir, venue=venue, initial_limit=batch_size, strategy=ref_selection, seed=seed,
        candidate_text=query if ref_selection == "topic_matched" else "",
        prefer_verified=auto_fetched, provenance=provenance,
    )
    shortlist = list(islice(candidates, batch_size))
    pool = audit(shortlist)
    if len(shortlist) <= k:
        return pool
    while len(pool.valid_refs) < k:
        more = list(islice(candidates, len(shortlist)))
        if not more:
            return pool
        shortlist.extend(more)
        pool = audit(shortlist)

    eligible = list(zip(pool.valid_refs, pool.peer_audits))
    if ref_selection == "topic_matched":
        eligible.sort(key=lambda pair: (
            peer_source_priority(pair[1].provenance) if auto_fetched else 0,
            -pair[1].topic_similarity,
            pair[1].sha256_short,
        ))

    # TF-IDF depends on the corpus. Refit on K, replacing any newly detected
    # near-identical copy of the candidate with the next eligible peer.
    ranked = chain((paper for paper, _ in eligible), candidates)
    pool = audit(list(islice(ranked, k)))
    while len(pool.valid_refs) < k:
        replacements = list(islice(ranked, k - len(pool.valid_refs)))
        if not replacements:
            break
        pool = audit(pool.valid_refs + replacements)
    return pool


def cmd_evaluate(args: argparse.Namespace) -> int:
    override_reason = (getattr(args, "allow_nonstandard_protocol", None) or "").strip()
    weak_override_reason = (getattr(args, "allow_weak_model", None) or "").strip()
    arg_deviations = validate_protocol_args(args)
    non_model_devs = [d for d in arg_deviations if not d.startswith("--model ")]
    model_devs = [d for d in arg_deviations if d.startswith("--model ")]
    # Strict scope isolation: --allow-nonstandard-protocol does NOT authorize weak models,
    # and --allow-weak-model does NOT authorize pool/flag shortcuts.
    blocked_non_model = non_model_devs if not override_reason else []
    blocked_model = model_devs if not weak_override_reason else []
    if blocked_non_model or blocked_model:
        next_steps: list[str] = [
            "Run with Standard Protocol defaults (K>=10, M>=3, topic_matched, vision ON, independent aspect forks ON, bidirectional pairwise ON) and a frontier evaluator model.",
        ]
        if blocked_non_model:
            next_steps.append(
                'For protocol flag/pool deviations ONLY after explicit user approval: --allow-nonstandard-protocol "<reason>"'
            )
        if blocked_model:
            next_steps.append(
                'For weak/lightweight model overrides ONLY after explicit user approval: --allow-weak-model "<reason>"'
            )
        print(
            format_protocol_block_error(
                title="Non-standard P-Accept evaluation flags or weak model detected.",
                violations=blocked_non_model + blocked_model,
                next_steps=next_steps,
            ),
            file=sys.stderr,
        )
        return 2

    prompt_ver = "v3_full_veto"
    max_chars = args.max_chars if args.max_chars is not None else 70000
    use_vision = not getattr(args, "no_vision", False)
    use_pairwise = not getattr(args, "no_pairwise", False)
    workers = max(1, int(getattr(args, "workers", 6)))

    cand_path = Path(args.candidate)
    cand = _load_candidate(cand_path)
    ref_selection = getattr(args, "ref_selection", "topic_matched")
    prior_yr = int(getattr(args, "ref_year", None) or ((args.year - 1) if args.year else 2025))
    required_k = max(STANDARD_MIN_K, int(args.k)) if not override_reason else max(3, int(args.k))

    auto_fetched = False
    if args.refs_dir:
        refs_dir = Path(args.refs_dir)
    else:
        auto_fetched = True
        safe_v = "".join(ch if ch.isalnum() else "_" for ch in args.venue.strip()) or "venue"
        refs_dir = Path(f"./refs_{safe_v}_{prior_yr}")
        eff_topic = (getattr(args, "ref_topic", "") or "").strip()
        if not eff_topic and ref_selection == "topic_matched":
            eff_topic = extract_candidate_topic_query(cand, max_terms=5)
        print(
            f"[0/4] Auto-fetching {required_k} same-field prior-year accepted {args.venue} ({prior_yr}) papers "
            f"(subfield: {eff_topic or 'venue-wide'}) via presets, OpenAlex, or arXiv into {refs_dir}..."
        )
        fetch_venue_references(
            venue=args.venue,
            year=prior_yr,
            out_dir=refs_dir,
            count=required_k,
            topic=eff_topic,
            candidate_text=(cand.abstract or cand.raw_text) if ref_selection == "topic_matched" else "",
            candidate_title=cand.title,
            seed=args.seed,
        )

    pool_audit = _load_stage1_pool(
        cand, refs_dir, venue=args.venue, k=max(0, int(args.k)), ref_selection=ref_selection,
        seed=args.seed, auto_fetched=auto_fetched,
    )
    refs = pool_audit.valid_refs
    enrich_peer_tiers_from_presets(
        pool_audit.peer_audits, args.venue, ref_year=prior_yr, target_year=args.year
    )
    tier_by_pid = {pa.paper_id: pa.tier for pa in pool_audit.peer_audits if pa.tier}
    for r in refs:
        if r.paper_id in tier_by_pid and not r.metadata.get("tier"):
            r.metadata["tier"] = tier_by_pid[r.paper_id]

    pool_blocked = (len(refs) < required_k) or (pool_audit.low_relevance and not override_reason)
    if pool_blocked:
        eff_topic = (getattr(args, "ref_topic", "") or "").strip() or extract_candidate_topic_query(cand, max_terms=5)
        suggestions = suggest_same_field_papers(
            args.venue,
            prior_yr,
            topic=eff_topic,
            candidate_text=cand.abstract or cand.raw_text,
            candidate_title=cand.title,
            limit=max(required_k, 10),
        )
        violations = list(pool_audit.issues) or [
            f"Only {len(refs)}/{required_k} valid same-field prior-year accepted peers available for {args.venue} {prior_yr}."
        ]
        next_steps = [
            f"Download at least {required_k} same-field accepted {args.venue} {prior_yr} PDFs into {refs_dir} and re-run with --refs-dir {refs_dir}.",
            'Or, ONLY if the user explicitly approves a smaller or non-same-field reference pool, re-run with --allow-nonstandard-protocol "<user-approved reason>".',
        ]
        print(
            format_protocol_block_error(
                title=f"Reference pool audit failed for {args.venue} {prior_yr} (subfield: '{eff_topic}').",
                violations=violations,
                next_steps=next_steps,
            ),
            file=sys.stderr,
        )
        if suggestions:
            refs_dir.mkdir(parents=True, exist_ok=True)
            sug_md = [f"# Suggested {args.venue} {prior_yr} Same-Field Papers to Download\n"]
            print(f"\nClosest same-field {args.venue} {prior_yr} accepted papers:", file=sys.stderr)
            for idx_s, s in enumerate(suggestions, start=1):
                line = f"  {idx_s}. {s['title']} — {s['url']}"
                print(line, file=sys.stderr)
                sug_md.append(f"{idx_s}. **{s['title']}** — {s['url']}")
            sug_file = refs_dir / "SUGGESTED_PAPERS_TO_DOWNLOAD.md"
            sug_file.write_text("\n".join(sug_md) + "\n", encoding="utf-8")
            print(f"\nSaved download list to: {sug_file}", file=sys.stderr)
        return 2

    out_raw = Path(args.out) if args.out else Path(f"./{cand_path.stem}_p_accept_report.pdf")
    subagent_dir = (
        Path(args.subagent_dir)
        if getattr(args, "subagent_dir", None)
        else (out_raw.parent / ".p_accept_subagent")
    )

    primary_spec, primary_reason = resolve_evaluator_spec(getattr(args, "model", "auto"))
    if str(getattr(args, "model", "auto")).strip().lower() in ("auto", "host", "host:auto", "subagent", "subagent:auto") or primary_spec.lower().startswith(("host", "subagent")):
        print(f"[0/4] Offline evaluator backend: {primary_spec} ({primary_reason}).")

    models_to_run = [primary_spec]
    if getattr(args, "ensemble_model", None):
        ens_spec, _ = resolve_evaluator_spec(args.ensemble_model)
        models_to_run.append(ens_spec)

    resolved_model_devs = validate_model_gate(models_to_run)
    if resolved_model_devs:
        if not weak_override_reason:
            print(
                format_protocol_block_error(
                    title="Evaluator model failed pre-flight capability gate (Sanity Check).",
                    violations=resolved_model_devs,
                    next_steps=[
                        "Use a recommended frontier model (e.g., codex:gpt-6.3-astra, codex:gpt-6.2-sol, gemini:gemini-2.5-pro, or an equivalent frontier reasoning model).",
                        'Or, ONLY after explicit user approval, re-run with: --allow-weak-model "<user-approved reason>"',
                    ],
                ),
                file=sys.stderr,
            )
            return 2
        for d in resolved_model_devs:
            if d not in arg_deviations:
                arg_deviations.append(d)

    for m_spec in models_to_run:
        m_info = classify_evaluator_model(m_spec)
        if m_info["tier"] == "unverified":
            print(f"[0/4] Sanity Check notice: {m_info['reason']}.")

    weights_path = Path(args.weights) if args.weights else DEFAULT_WEIGHTS_JSON
    if not weights_path.exists():
        print(f"Calibration weights not found at {weights_path}. Run calibration first.", file=sys.stderr)
        return 1
    cal = MonotoneBordaCalibrator.load(weights_path)
    pi_v = float(args.accept_rate) if args.accept_rate is not None else lookup_venue_accept_rate(args.venue, year=args.year)

    is_host_subagent_run = any(
        m.lower().startswith(("host:", "host-subagent:", "subagent:")) or m.lower() in ("host", "subagent")
        for m in models_to_run
    )
    if getattr(args, "no_cache", False) and not is_host_subagent_run:
        ckpt = None
    elif args.checkpoint:
        ckpt = CheckpointStore(args.checkpoint)
    elif is_host_subagent_run and getattr(args, "no_cache", False):
        ckpt = CheckpointStore(subagent_dir / "eval_cache.jsonl")
    else:
        ckpt = CheckpointStore(Path.home() / ".cache" / "p-accept" / "eval_cache.jsonl")

    def _handle_pending_subagent(pending: SubagentTasksPending) -> int:
        assert ckpt is not None
        tasks_path = export_subagent_tasks(
            pending.tasks,
            subagent_dir=subagent_dir,
            stage=pending.stage,
            checkpoint_path=ckpt.path,
            model_spec=primary_spec,
        )
        resp_hint = subagent_dir / "responses.json"
        print(
            f"\n[HOST-SUBAGENT PENDING — {pending.stage.upper()}] Exported {len(pending.tasks)} isolated blind task(s) to:\n"
            f"  {tasks_path}\n\n"
            f"Next steps for the host agent (strict anti-leakage):\n"
            f"  1. Spawn ONE fresh, isolated subagent per task in {tasks_path} (no shared history; never pass candidate/reference filenames or sealed manifests).\n"
            f"  2. Save JSON responses keyed by cache_key (or task_id) to {resp_hint}.\n"
            f"  3. Run: p-accept submit-subagent-results --tasks {tasks_path} --responses {resp_hint}\n"
            f"  4. Re-run the exact same `p-accept evaluate ...` command to advance to the next stage."
        )
        return EXIT_SUBAGENT_PENDING

    use_indep = not getattr(args, "joint_dims", False)
    use_bidir = not getattr(args, "no_swap_pairwise", False)
    sanity_ctx: dict[str, Any] = {
        "peer_audits": pool_audit.peer_audits,
        "strict_gate": True,
        "weak_override": bool(weak_override_reason),
    }
    try:
        primary_dossier, primary_rank, per_model_results, pairwise_res = _run_blind_cohort_pipeline(
            cand=cand,
            cand_path=cand_path,
            refs=refs,
            venue=args.venue,
            models_to_run=models_to_run,
            primary_model=primary_spec,
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            permutations=args.permutations,
            seed=args.seed,
            workers=workers,
            ckpt=ckpt,
            stage_prefix="",
            strict_pairwise=True,
            post_stage_b_sanity=sanity_ctx,
        )
    except SubagentTasksPending as pending:
        return _handle_pending_subagent(pending)
    except _SanityGateBlocked as blocked_exc:
        print(
            format_protocol_block_error(
                title="Runtime Peer-Tier Sanity Check FAILED (statistically significant tier inversion).",
                violations=[blocked_exc.sanity["summary"]],
                next_steps=[
                    "Re-run with a stronger frontier evaluator (e.g., GPT 6.3 Astra, GPT 6.2 Sol, Gemini 4 Neon/Carbon, or Opus 5.5).",
                    'Or, ONLY after explicit user approval, pass: --allow-weak-model "<user-approved reason>"',
                ],
            ),
            file=sys.stderr,
        )
        return 2

    print("[4/4] Applying Firth-Jeffreys monotone calibration on symmetric Borda sufficient statistics...")

    if len(per_model_results) == 1:
        borda_mean = float(primary_rank.borda_mean)
        perm_std = float(primary_rank.perm_std_overall)
    else:
        borda_mean = float(np.mean([r.borda_mean for _, _, r in per_model_results]))
        perm_std = float(np.mean([r.perm_std_overall for _, _, r in per_model_results]))

    raw_proto_off = getattr(args, "protocol_offset", None)
    proto_offset = float(raw_proto_off) if raw_proto_off is not None else None
    cal_pred = cal.predict_with_ci(
        borda_mean,
        target_prior=pi_v,
        perm_std=perm_std,
        n_permutations=int(args.permutations),
        protocol_offset=proto_offset,
    )

    actual_vision_used = bool(
        use_vision
        and cand_path.suffix.lower() == ".pdf"
        and any(getattr(d, "vision_used", False) for _, d, _ in per_model_results)
    )
    if "result" in sanity_ctx:
        stage1_sanity = sanity_ctx["result"]
        stage1_alignment = stage1_sanity["alignment"]
    else:
        stage1_alignment, stage1_sanity = _evaluate_cohort_sanity(
            references=refs,
            peer_audits=pool_audit.peer_audits,
            ensemble_rank=primary_rank,
            per_model_results=per_model_results,
            models_to_run=models_to_run,
            strict_gate=True,
        )
        if stage1_sanity["status"] == "fail" and stage1_sanity["blocked"] and not weak_override_reason:
            print(
                format_protocol_block_error(
                    title="Runtime Peer-Tier Sanity Check FAILED (statistically significant tier inversion).",
                    violations=[stage1_sanity["summary"]],
                    next_steps=[
                        "Re-run with a stronger frontier evaluator (e.g., GPT 6.3 Astra, GPT 6.2 Sol, Gemini 4 Neon/Carbon, or Opus 5.5).",
                        'Or, ONLY after explicit user approval, pass: --allow-weak-model "<user-approved reason>"',
                    ],
                ),
                file=sys.stderr,
            )
            return 2
    if stage1_sanity["status"] in {"warn", "fail"}:
        print(f"[Sanity Check] WARNING: {stage1_sanity['summary']}", file=sys.stderr)
    else:
        print(f"[Sanity Check] {stage1_sanity['summary']}")

    protocol_receipt = build_protocol_receipt(
        deviations=arg_deviations,
        override_reason=override_reason or None,
        weak_model_override_reason=weak_override_reason or None,
        k_refs=len(refs),
        permutations=int(args.permutations),
        ref_selection=ref_selection,
        ref_source="auto_openalex_arxiv" if auto_fetched else f"local:{refs_dir.name}",
        ref_year=prior_yr,
        vision=actual_vision_used,
        independent_dims=use_indep,
        pairwise=pairwise_res is not None,
        bidirectional_pairwise=bool(pairwise_res is not None and not getattr(args, "no_swap_pairwise", False)),
        blinding_audit_passed=True,
        pool_audit=pool_audit,
        offline_isolation_mode="host_subagent" if is_host_subagent_run else "hard_sandbox",
        sanity_check=stage1_sanity,
    )

    try:
        oral_comparison = _run_stage2_oral_cohort(
            args=args,
            cand=cand,
            cand_path=cand_path,
            stage1_refs=refs,
            refs_dir=refs_dir,
            prior_yr=prior_yr,
            cal_pred=cal_pred,
            models_to_run=models_to_run,
            prompt_ver=prompt_ver,
            max_chars=max_chars,
            use_vision=use_vision,
            use_indep=use_indep,
            use_pairwise=use_pairwise,
            use_bidir=use_bidir,
            workers=workers,
            ckpt=ckpt,
        )
    except SubagentTasksPending as pending:
        return _handle_pending_subagent(pending)

    display_title = cand.title.strip() if (cand.title and cand.title.strip()) else cand_path.name
    report_md = format_report_markdown(
        display_title,
        args.venue,
        primary_rank,
        cal_pred,
        primary_dossier.dossier,
        pairwise_res=pairwise_res,
        ensemble_models=[r.model for _, _, r in per_model_results] if len(per_model_results) > 1 else None,
        protocol_audit=protocol_receipt,
        oral_comparison=oral_comparison,
    )
    out_raw = Path(args.out) if args.out else Path(f"./{cand_path.stem}_p_accept_report.pdf")
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    md_out = out_raw.with_suffix(".md") if out_raw.suffix.lower() in {".pdf", ".json"} else out_raw
    json_out = md_out.with_suffix(".json")
    pdf_out = out_raw if out_raw.suffix.lower() == ".pdf" else md_out.with_suffix(".pdf")

    md_out.write_text(report_md, encoding="utf-8")
    payload: dict[str, Any] = {
        "candidate": str(cand_path),
        "candidate_title": display_title,
        "venue": args.venue,
        "year": args.year,
        "ref_year": prior_yr,
        "protocol_audit": protocol_receipt,
        "sanity_check": stage1_sanity,
        "peer_alignment": stage1_alignment,
        "reference_pool": protocol_receipt["references"],
        "calibration": cal_pred,
        "ranking": primary_rank.to_dict(),
        "dossier": primary_dossier.dossier,
        "oral_comparison": oral_comparison,
    }
    if pairwise_res is not None:
        payload["pairwise"] = pairwise_res.to_dict()
    if len(per_model_results) > 1:
        payload["ensemble_rankings"] = [r.to_dict() for _, _, r in per_model_results]
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    saved_msg = f"Saved report to {md_out} and JSON to {json_out}"
    if not getattr(args, "no_pdf", False):
        from p_accept.pdf_report import render_report_pdf

        pdf_lang = str(getattr(args, "lang", "en") or "en")
        engine = render_report_pdf(payload, pdf_out, lang=pdf_lang)
        saved_msg += f" and PDF ({engine}, {pdf_lang}) to {pdf_out}"
    print(saved_msg)
    print("\n" + report_md)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.features_json).read_text(encoding="utf-8"))
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    scores = []
    for r in rows:
        if "borda_mean" in r:
            scores.append(float(r["borda_mean"]))
        elif isinstance(r.get("dim_percentiles"), dict):
            scores.append(compute_symmetric_borda(r["dim_percentiles"], dims=DIMENSIONS).mean_score)
        else:
            raise KeyError("Calibration row missing both 'borda_mean' and 'dim_percentiles'.")

    y = np.array([int(r["y_accept"]) for r in rows], dtype=int)
    cal = MonotoneBordaCalibrator.fit(
        scores,
        y,
        denom=int(args.denom),
        mode=str(args.mode),
        protocol_offset=float(args.protocol_offset),
        metadata={"source": args.features_json},
    )
    cal.save(args.out)
    print(
        f"Fitted MonotoneBordaCalibrator (N={len(y)}, mode={cal.mode}, b={cal.b:.4f}, s={cal.s:.4f}, "
        f"prev={cal.train_prevalence:.3f}) -> {args.out}"
    )
    return 0


def cmd_render_pdf(args: argparse.Namespace) -> int:
    from p_accept.pdf_report import render_report_pdf

    in_path = Path(args.input_json)
    if not in_path.exists():
        print(f"Input JSON not found: {in_path}", file=sys.stderr)
        return 1
    payload = json.loads(in_path.read_text(encoding="utf-8"))
    if args.title:
        payload["candidate_title"] = args.title
    out_pdf = Path(args.out) if args.out else in_path.with_suffix(".pdf")
    engine = render_report_pdf(payload, out_pdf, engine=args.engine, lang=args.lang)
    print(f"Rendered editorial PDF ({engine}, {args.lang}) -> {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KB)")
    return 0


def cmd_wizard(args: argparse.Namespace) -> int:
    """Interactive terminal walkthrough for running P-Accept without memorizing flags."""
    print("=== P-Accept Interactive Evaluation Wizard ===\n")
    cand = input("1. Candidate PDF or Markdown path: ").strip()
    if not cand:
        print("Aborted: candidate path is required.", file=sys.stderr)
        return 1
    venue = input("2. Target venue [e.g. ICLR, NeurIPS, ICML, CVPR, ACL, ISCA, ASPLOS] (default: ICLR): ").strip() or "ICLR"
    year_s = input("3. Target year (default: 2026): ").strip() or "2026"
    year = int(year_s) if year_s.isdigit() else None
    ref_choice = input("4. Reference source — [A]uto-fetch from arXiv or [L]ocal PDF folder? (A/l, default: A): ").strip().lower()

    refs_dir: Path | None = None  # None lets `evaluate` fetch peers that match the candidate's topic
    if ref_choice.startswith("l"):
        refs_s = input("   Path to local folder of prior-year accepted PDFs: ").strip()
        refs_dir = Path(refs_s)

    model = input("5. Offline evaluator model (default: auto): ").strip() or "auto"
    ens = input("6. Optional 2nd model for ensemble (press Enter to skip, e.g. codex:gpt-6.2-astra): ").strip() or None
    out_p = input("7. Output report path (default: ./p_accept_report.pdf): ").strip() or "./p_accept_report.pdf"

    ns = argparse.Namespace(
        candidate=cand,
        refs_dir=str(refs_dir) if refs_dir else None,
        venue=venue,
        year=year,
        accept_rate=None,
        k=10,
        permutations=3,
        ref_selection="topic_matched",
        model=model,
        ensemble_model=ens,
        no_vision=False,
        no_pairwise=False,
        protocol_offset=None,
        weights=None,
        max_chars=None,
        workers=6,
        seed=42,
        checkpoint="./p_accept_cache.jsonl",
        out=out_p,
    )
    print("\nStarting blind P-Accept evaluation...\n")
    return cmd_evaluate(ns)


def cmd_install_skill(args: argparse.Namespace) -> int:
    """Install the P-Accept Agent Skill into Codex, Claude Code, Gemini/Antigravity, and/or Cursor."""
    src_skill = bundled_path(".agents", "skills", "p-accept")
    if not src_skill.exists():
        print(f"Skill directory not found at {src_skill}", file=sys.stderr)
        return 1

    home = Path(args.home).expanduser() if args.home else Path.home()
    targets_map: dict[str, list[tuple[str, Path, bool]]] = {
        "codex": [("Codex CLI", home / ".codex" / "skills" / "p-accept", True)],
        "claude": [("Claude Code", home / ".claude" / "skills" / "p-accept", True)],
        "gemini": [
            ("Gemini CLI / Antigravity", home / ".gemini" / "skills" / "p-accept", True),
            ("Open Agent Skills (~/.agents)", home / ".agents" / "skills" / "p-accept", True),
        ],
        "cursor": [("Cursor Rule", home / ".cursor" / "rules" / "p-accept.mdc", False)],
    }
    selected = list(targets_map.keys()) if args.agent == "all" else [args.agent]
    for agent_key in selected:
        for label, dest, is_dir in targets_map[agent_key]:
            if is_dir:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(src_skill, dest)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src_skill / "SKILL.md", dest)
            print(f"Installed P-Accept skill for {label} -> {dest}")
    print("\nDone! In Codex, Claude Code, Gemini, Antigravity, or Cursor, just ask:")
    print('  "Use P-Accept to evaluate my draft paper for ICLR 2026."')
    return 0


def _accept_rate(value: str) -> float:
    rate = float(value)
    if not 0.0 < rate < 1.0:
        raise argparse.ArgumentTypeError(f"must be a fraction in (0,1), e.g. 0.25 for 25%; got {value}")
    return rate


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="p-accept", description="Blind peer-anchored calibrated paper acceptance estimator")
    sub = p.add_subparsers(dest="command", required=True)

    p_presets = sub.add_parser("presets", help="List local accepted-paper catalogs")
    p_presets.add_argument("--venue", help="Filter by conference acronym")
    p_presets.add_argument("--json", action="store_true", help="Print JSON")
    p_presets.set_defaults(func=cmd_presets)

    p_search = sub.add_parser("search-peers", help="Find same-field accepted papers in a local catalog")
    p_search.add_argument("--candidate", required=True, help="Candidate PDF, text, or Markdown file")
    p_search.add_argument("--venue", required=True, help="Target conference acronym")
    p_search.add_argument("--year", type=int, help="Target submission year")
    p_search.add_argument("--ref-year", type=int, help="Preferred reference year")
    p_search.add_argument("--top", type=int, default=15, help="Number of ranked matches")
    p_search.add_argument("--download-dir", type=Path, help="Download verified PDFs into this directory")
    p_search.add_argument("--k", type=int, default=10, help="Maximum number of PDFs to download")
    p_search.add_argument("--oral-only", action="store_true", help="Restrict matches to tagged Oral / Award papers")
    p_search.add_argument("--json", action="store_true", help="Print JSON")
    p_search.set_defaults(func=cmd_search_peers)

    p_fetch = sub.add_parser("fetch-refs", help="Assemble a reference pool of prior-year accepted papers")
    p_fetch.add_argument("--venue", required=True, help="Target conference acronym (e.g., ICLR, ISCA, ASPLOS)")
    p_fetch.add_argument("--year", type=int, required=True, help="Prior year to fetch accepted papers from")
    p_fetch.add_argument("--count", type=int, default=10, help="Number of reference papers (default: 10)")
    p_fetch.add_argument("--source", choices=["auto", "openalex", "arxiv", "local"], default="auto")
    p_fetch.add_argument("--local-dir", help="Local directory of PDFs when --source local")
    p_fetch.add_argument("--topic", default="", help="Optional topic keyword filter for arXiv")
    p_fetch.add_argument("--out-dir", required=True, help="Output folder for reference PDFs")
    p_fetch.set_defaults(func=cmd_fetch_refs)

    p_blind = sub.add_parser("blind", help="Sanitize, shuffle, and audit a candidate + reference pool")
    p_blind.add_argument("--candidate", required=True, help="Path to candidate PDF or Markdown")
    p_blind.add_argument("--refs-dir", required=True, help="Directory of reference accepted PDFs")
    p_blind.add_argument("--venue", default="", help="Venue name")
    p_blind.add_argument("--k", type=int, default=10, help="Number of reference papers")
    p_blind.add_argument("--max-chars", type=int, default=70000)
    p_blind.add_argument("--out-dir", required=True, help="Output directory for blind papers")
    p_blind.add_argument("--sealed-dir", default=None, help="Directory for sealed identity map")
    p_blind.set_defaults(func=cmd_blind)

    p_eval = sub.add_parser("evaluate", help="Run full blind peer-anchored evaluation & calibrated P(Accept)")
    p_eval.add_argument("--candidate", required=True, help="Path to candidate PDF or Markdown")
    p_eval.add_argument("--refs-dir", default=None, help="Directory of prior-year accepted PDFs (if omitted, auto-fetches via presets, OpenAlex, or arXiv!)")
    p_eval.add_argument("--oral-refs-dir", default=None, help="Optional local folder of top-tier Oral/Award PDFs for Stage 2 standing (defaults to <refs-dir>/oral or preset auto-fetch)")
    p_eval.add_argument("--oral-k", type=int, default=ORAL_K, help=f"Number of disjoint top-tier peers for Stage 2 standing (default: {ORAL_K})")
    p_eval.add_argument("--oral-awards", type=int, default=AWARD_QUOTA, help=f"Target number of official Best/Award ceiling peers in Stage 2 basket (default: {AWARD_QUOTA})")
    p_eval.add_argument("--no-oral", action="store_true", help="Skip Stage 2 top-tier Oral/Award cohort standing even when Stage 1 reaches Accept or Strong Accept")
    p_eval.add_argument("--ref-year", type=int, default=None, help="Prior year for auto-fetched references (default: year - 1)")
    p_eval.add_argument("--ref-topic", default="", help="Optional topic keyword override (auto-extracted from draft by default)")
    p_eval.add_argument("--ref-selection", choices=["topic_matched", "random"], default="topic_matched", help="Peer selection strategy: topic_matched (same subfield, default) or random (venue-wide)")
    p_eval.add_argument("--venue", required=True, help="Target venue name (e.g., ICLR, NeurIPS, ICML, CVPR, ISCA, or any custom venue)")
    p_eval.add_argument("--year", type=int, default=None, help="Optional target venue year")
    p_eval.add_argument("--accept-rate", type=_accept_rate, default=None, help="Override historical acceptance rate pi_v in (0,1)")
    p_eval.add_argument("--k", type=int, default=10, help="Reference pool size K (default: 10)")
    p_eval.add_argument("--permutations", type=int, default=3, help="Number of blind permutations M (default: 3)")
    p_eval.add_argument(
        "--model",
        default="auto",
        help="Offline evaluator spec (default: auto — prefers codex/API/claude/ollama, falls back to host:subagent)",
    )
    p_eval.add_argument(
        "--subagent-dir",
        default=None,
        help="Directory for isolated host-subagent tasks/assets (default: <out_dir>/.p_accept_subagent)",
    )
    p_eval.add_argument("--ensemble-model", default=None, help="Optional second offline evaluator for 2-model ensembling (e.g., codex:gpt-6.2-astra)")
    p_eval.add_argument("--no-vision", action="store_true", help="Disable blind-masked PDF page images")
    p_eval.add_argument("--joint-dims", action="store_true", help="Rank all 6 aspects in one joint JSON call instead of default KV-cached independent aspect forks")
    p_eval.add_argument("--no-pairwise", action="store_true", help="Disable Stage C direct full-paper Advocate+Skeptic pairwise verification")
    p_eval.add_argument("--no-swap-pairwise", action="store_true", help="Run single-order instead of bidirectional A/B+B/A swapped pairwise duels in Stage C")
    p_eval.add_argument("--protocol-offset", type=float, default=None, help="Optional paired unlabeled bridge offset delta subtracting target-protocol Borda shift")
    p_eval.add_argument("--weights", default=None, help="Path to calibration_weights.json")
    p_eval.add_argument("--max-chars", type=int, default=None, help="Max body chars per blinded manuscript (default: 70000)")
    p_eval.add_argument("--workers", type=int, default=6, help="Parallel workers for Stage A/B/C calls (default: 6)")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--checkpoint", default=None, help="Optional JSONL cache file (default: ~/.cache/p-accept/eval_cache.jsonl)")
    p_eval.add_argument("--no-cache", action="store_true", help="Disable persistent content-hashed dossier/ranking cache")
    p_eval.add_argument("--no-pdf", action="store_true", help="Skip automatic PDF report generation alongside Markdown/JSON")
    p_eval.add_argument("--lang", choices=["en", "zh"], default="en", help="PDF report language: en (English, default) or zh (Simplified Chinese)")
    p_eval.add_argument(
        "--allow-nonstandard-protocol",
        default=None,
        metavar="REASON",
        help="Explicit user-approved reason required to deviate from Standard Protocol (K>=10, M>=3, topic_matched, vision, independent dims, bidirectional pairwise)",
    )
    p_eval.add_argument(
        "--allow-weak-model",
        default=None,
        metavar="REASON",
        help="Explicit user-approved reason required to use a lightweight/weak evaluator model or bypass a failed runtime peer-tier sanity check",
    )
    p_eval.add_argument("--out", default=None, help="Output report path (.md or .pdf; writes .md, .json, and dashboard .pdf)")
    p_eval.set_defaults(func=cmd_evaluate)

    p_pdf = sub.add_parser("render-pdf", help="Render an existing P-Accept evaluation JSON into a dashboard PDF report")
    p_pdf.add_argument("input_json", help="Path to an evaluation .json report")
    p_pdf.add_argument("--out", default=None, help="Output PDF path (default: <input_json>.pdf)")
    p_pdf.add_argument("--title", default=None, help="Optional display title override")
    p_pdf.add_argument("--engine", choices=["auto", "chrome", "matplotlib"], default="auto", help="PDF rendering engine (default: auto)")
    p_pdf.add_argument("--lang", choices=["en", "zh"], default="en", help="PDF report language: en (English, default) or zh (Simplified Chinese)")
    p_pdf.set_defaults(func=cmd_render_pdf)

    p_cal = sub.add_parser("calibrate", help="Fit two-parameter monotone Firth-Jeffreys calibration weights from Borda results")
    p_cal.add_argument("--features-json", required=True)
    p_cal.add_argument("--mode", choices=["firth", "mle"], default="firth", help="Estimator mode: firth (default) or mle")
    p_cal.add_argument("--denom", type=int, default=180, help="Sufficient-statistic bin grid denominator G (default: 180)")
    p_cal.add_argument("--protocol-offset", type=float, default=0.0, help="Paired unlabeled protocol bridge offset delta (default: 0.0)")
    p_cal.add_argument("--out", required=True)
    p_cal.set_defaults(func=cmd_calibrate)

    p_wiz = sub.add_parser("wizard", help="Interactive terminal wizard for guided P-Accept evaluation")
    p_wiz.set_defaults(func=cmd_wizard)

    p_skill = sub.add_parser("install-skill", help="Install the P-Accept Agent Skill for Codex, Claude, Gemini/Antigravity, or Cursor")
    p_skill.add_argument(
        "--agent",
        choices=["all", "codex", "claude", "gemini", "cursor"],
        default="all",
        help="Target AI coding agent(s) (default: all)",
    )
    p_skill.add_argument("--home", default=None, help="Optional custom home directory override (useful for testing)")
    p_skill.set_defaults(func=cmd_install_skill)

    p_sub = sub.add_parser(
        "submit-subagent-results",
        help="Validate isolated host-subagent JSON responses and import them into CheckpointStore",
    )
    p_sub.add_argument("--tasks", required=True, help="Path to tasks.json exported by host-subagent evaluate")
    p_sub.add_argument("--responses", required=True, help="Path to responses.json keyed by cache_key or task_id")
    p_sub.add_argument("--checkpoint", default=None, help="Optional CheckpointStore JSONL override")
    p_sub.set_defaults(
        func=lambda a: (
            print(
                f"Submitted {submit_subagent_results(a.tasks, a.responses, checkpoint_path=a.checkpoint)} "
                "subagent response(s) to checkpoint."
            )
            or 0
        )
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
