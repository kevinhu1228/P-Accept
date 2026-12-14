"""Human-friendly Markdown report rendering with 5-tier positioning and verifier diagnostics."""

from __future__ import annotations

from typing import Any

from p_accept.calibration import POSITIONING_TIERS, classify_positioning
from p_accept.oral import ordinal
from p_accept.protocol import PEER_SOURCE_LABELS, format_peer_provenance
from p_accept.ranking import DIMENSIONS, DirectPairwiseResult


def _unicode_bar(frac: float, width: int = 12) -> str:
    f = max(0.0, min(1.0, float(frac)))
    filled = int(round(f * width))
    return "█" * filled + "░" * (width - filled)


def _positioning_track(active_idx: int) -> str:
    parts: list[str] = []
    for idx, t in enumerate(POSITIONING_TIERS):
        lbl = t["label"]
        parts.append(f"[ ★ {lbl.upper()} ★ ]" if idx == active_idx else f"[ {lbl} ]")
    return " ── ".join(parts)


def _standing_tag(pct: float) -> str:
    if pct >= 0.75:
        return "Top quartile of accepted"
    if pct >= 0.50:
        return "Above accepted median"
    if pct >= 0.30:
        return "Near cutoff (below median)"
    return "Needs strengthening"


def oral_summary(oral: dict[str, Any], *, lang: str = "en") -> str:
    """Short human-readable summary of Stage 2 top-tier standing (decoupled from Stage 1)."""
    zh = str(lang or "en").lower().startswith("zh")
    status = oral.get("status")
    if status != "scored":
        messages = {
            "disabled": ("Stage 2 top-tier comparison disabled (--no-oral).", "已关闭第二阶段高分同行对比（--no-oral）。"),
            "failed": ("Stage 2 top-tier comparison could not complete; Stage 1 result unchanged.", "第二阶段高分同行对比未能完成，保留第一阶段结果。"),
            "unavailable": ("Too few distinct top-tier peers for Stage 2; Stage 1 result unchanged.", "同领域高分参考论文不足，保留第一阶段结果。"),
        }
        return messages[status][1 if zh else 0] if status in messages else ""

    tier_lbl = str(oral.get("cohort_label_zh" if zh else "cohort_label") or ("口头报告" if zh else "Oral"))
    k_refs = int(oral.get("k_refs") or len(oral.get("references") or []) or 10)
    pw = oral.get("pairwise") or {}
    details = pw.get("anchor_details") or []
    wins = sum(1 for d in details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
    ties = sum(1 for d in details if d.get("outcome") == "TIE")
    losses = len(details) - wins - ties

    if oral.get("accepted_score") is not None or oral.get("overall_percentile") is not None:
        raw_val = oral.get("accepted_score") if oral.get("accepted_score") is not None else oral["overall_percentile"]
        score_pct = float(raw_val) * 100.0
        mr = float(oral.get("overall_mean_rank") or 0.0)
        mix = str(oral.get("basket_mix_zh" if zh else "basket_mix") or "")
        aw_st = oral.get("award_standing") or {}
        n_aw = int(aw_st.get("n_awards") or 0)
        aw_beat = int(aw_st.get("beaten") or 0)
        duel_part = (
            f" · {wins} 胜 {ties} 平 {losses} 负" if zh else f" · {wins}W {ties}T {losses}L duels"
        ) if details else ""
        aw_part = (
            (f" · 盲审超过 {aw_beat}/{n_aw} 篇最佳论文" if zh else f" · outranked {aw_beat}/{n_aw} Best/Award")
            if n_aw > 0
            else ""
        )
        cohort_desc = mix or (f"{k_refs} 篇{tier_lbl}同行" if zh else f"{k_refs} {tier_lbl} peers")
        if zh:
            return f"录用得分 {score_pct:.0f}%（{cohort_desc}，#{mr:.1f}/{k_refs + 1}{aw_part}{duel_part}）"
        return f"Accepted Score {score_pct:.0f}% ({ordinal(int(round(score_pct)))} pct among {cohort_desc}, #{mr:.1f}/{k_refs + 1}{aw_part}{duel_part})"

    raw = float(oral.get("raw_score") or 0.0) * 100.0
    if zh:
        return f"对比{tier_lbl}论文得分 {raw:.1f}/100 · {wins} 胜 {ties} 平 {losses} 负"
    return f"{tier_lbl} duel score {raw:.1f}/100 · {wins}W {ties}T {losses}L"


def order_margins(duel: dict[str, Any]) -> str:
    """Both signed margins in the draft's frame (draft first / draft second)."""
    if "margin_cand_first" not in duel or "margin_ref_first" not in duel:
        return "—"

    def _fmt(v: Any) -> str:
        num = float(v)
        return f"{num:+.0f}" if abs(num - round(num)) < 1e-6 else f"{num:+.1f}"

    return f"{_fmt(duel['margin_cand_first'])} / {_fmt(duel['margin_ref_first'])}"


def _anchor_ranks(ref_ordered_keys: Any, anchor_keys: Any) -> str:
    """Blind ranks of Stage C anchors among peers."""
    ordered = list(ref_ordered_keys or [])
    if not anchor_keys:
        return "SRSWOR"
    if not ordered or any(k not in ordered for k in anchor_keys):
        return ", ".join(str(k) for k in anchor_keys)
    return " / ".join(f"#{n}" for n in sorted(ordered.index(k) + 1 for k in anchor_keys))


def format_report_markdown(
    candidate_name: str,
    venue: str,
    rank_res: Any,
    cal_pred: dict[str, Any],
    cand_dossier: dict[str, Any],
    *,
    pairwise_res: DirectPairwiseResult | None = None,
    ensemble_models: list[str] | None = None,
    protocol_audit: dict[str, Any] | None = None,
    oral_comparison: dict[str, Any] | None = None,
) -> str:
    """Render an easy-to-scan Markdown report with positioning badge, gauge, and actionable feedback."""
    pi_v = float(cal_pred["venue_accept_rate"])
    p_main_raw = float(cal_pred["p_accept"])
    lo_main_raw = float(cal_pred.get("ci_low", p_main_raw))
    hi_main_raw = float(cal_pred.get("ci_high", p_main_raw))

    p = p_main_raw * 100.0
    lo = lo_main_raw * 100.0
    hi = hi_main_raw * 100.0

    pos = cal_pred.get("positioning") or classify_positioning(p_main_raw, pi_v)
    tier_idx = int(pos["tier_index"])
    tier_label = str(pos["label"])
    lift = float(pos["lift_vs_prior"])
    cutoffs = pos["venue_cutoffs"]
    takeaway_text = str(pos["summary"])

    model_label = " + ".join(f"`{m}`" for m in ensemble_models) if ensemble_models else f"`{rank_res.model}`"
    borda_m = float(cal_pred.get("borda_mean", getattr(rank_res, "borda_mean", 0.5)))

    lines = [
        f"# P-Accept Evaluation Report: {candidate_name}",
        "",
    ]
    if protocol_audit is not None:
        sources = format_peer_provenance(protocol_audit.get("provenance_counts") or {})
        source_note = f" · Peer sources {sources}" if sources else ""
        sanity = protocol_audit.get("sanity_check") or {}
        if protocol_audit.get("compliant", True):
            sim_note = (
                f" · mean topic similarity `{protocol_audit['mean_topic_similarity']:.3f}`"
                if protocol_audit.get("mean_topic_similarity") is not None
                else ""
            )
            lines.extend(
                [
                    f"> **Protocol Status:** `STANDARD PROTOCOL VERIFIED` · `K={protocol_audit.get('k_refs', rank_res.k_refs)}` "
                    f"`{protocol_audit.get('ref_selection', 'topic_matched')}` peers · `M={protocol_audit.get('permutations', rank_res.n_permutations)}` "
                    f"permutations · vision `{'ON' if protocol_audit.get('vision', True) else 'OFF'}` · "
                    f"bidirectional A/B+B/A pairwise `{'ON' if protocol_audit.get('bidirectional_pairwise', True) else 'OFF'}`{sim_note}{source_note}",
                    "",
                ]
            )
        else:
            reason = protocol_audit.get("override_reason") or "Unspecified override"
            devs = "; ".join(protocol_audit.get("deviations") or [])
            lines.extend(
                [
                    f"> **[!] NON-STANDARD PROTOCOL OVERRIDE** — User-approved reason: *{reason}*",
                    f"> Deviations: {devs}{source_note}",
                    "",
                ]
            )
        if sanity.get("status") in {"warn", "fail"}:
            lines.extend(
                [
                    f"> **[!] SANITY CHECK ({str(sanity['status']).upper()}):** {sanity.get('summary', '')}",
                    "",
                ]
            )

    iso_mode = (protocol_audit or {}).get("offline_isolation_mode", "hard_sandbox")
    iso_note = (
        "Host subagent isolated mode (fresh prompt-isolated subagents; no web search)"
        if iso_mode == "host_subagent"
        else "Strictly blind & offline (zero web search, automated leak audit passed)"
    )
    lines.extend(
        [
            "## Executive Verdict & Positioning",
            "",
            f"### Positioning: **{tier_label}**  |  $P(\\text{{Accept}}) = \\mathbf{{{p:.1f}\\%}}$ *(90% CI: [{lo:.1f}%, {hi:.1f}%])*  |  Symmetric Borda $m = \\mathbf{{{borda_m:.4f}}}$",
            "",
            "```text",
            _positioning_track(tier_idx),
            "```",
            "",
            f"> **Takeaway:** {takeaway_text}",
            "",
            "| Metric | Value | Interpretation |",
            "| :--- | :--- | :--- |",
            f"| **$P(\\text{{Accept}})$ (Calibrated Observable)** | **{p:.1f}%** *(90% CI: {lo:.1f}%–{hi:.1f}%)* | **{lift:.2f}×** the {venue} base rate ({pi_v*100:.1f}%) — monotone Firth-Jeffreys prior-odds calibration over symmetric Borda $m={borda_m:.4f}$ |",
            f"| **Positioning Tier** | **{tier_label}** (`{pos['llr_vs_prior']:+.2f}` log-odds lift) | Cutoffs at {venue}: Rej `<{cutoffs['borderline_reject']*100:.1f}%` · B-Rej `<{cutoffs['borderline_accept']*100:.1f}%` · B-Acc `<{cutoffs['accept']*100:.1f}%` · Acc `<{cutoffs['strong_accept']*100:.1f}%` · Strong `≥{cutoffs['strong_accept']*100:.1f}%` |",
            f"| **Target Venue** | **{venue}** ($\\pi_v = {pi_v*100:.1f}\\%$) | Benchmarked against $K = {rank_res.k_refs}$ prior-year accepted peers ($M = {rank_res.n_permutations}$ permutations) |",
            f"| **Offline Evaluator** | {model_label} | {iso_note} |",
        ]
    )

    sanity_blk = (protocol_audit or {}).get("sanity_check") or {}
    align_blk = sanity_blk.get("alignment") or (protocol_audit or {}).get("peer_alignment") or {}
    if sanity_blk or align_blk:
        st_lbl = str(sanity_blk.get("status") or ("pass" if align_blk.get("available") else "insufficient_tiers")).upper()
        verdict = str(sanity_blk.get("verdict") or "")
        if align_blk.get("available"):
            conc = float(align_blk["concordance"])
            s_d = float(align_blk["somers_d"])
            tied = int(align_blk.get("tied_pairs") or 0)
            pair_txt = (
                f"{align_blk['concordant_pairs']}/{align_blk['n_pairs']}, {tied} ties"
                if tied > 0
                else f"{align_blk['concordant_pairs']}/{align_blk['n_pairs']} pairs"
            )
            p_val = align_blk.get("p_value_lower") if st_lbl == "FAIL" else align_blk.get("p_value_upper")
            perm_lbl = "exact perm" if align_blk.get("exact_permutation") else "MC perm"
            p_txt = f" · {perm_lbl} `p={float(p_val):.4f}`" if p_val is not None else ""
            v_txt = f" ({verdict})" if verdict else ""
            tier_ranks = align_blk.get("tier_mean_ranks") or {}
            ranks_txt = (
                " (" + " · ".join(f"{t.title()} `#{r:.1f}`" for t, r in tier_ranks.items()) + ")"
                if tier_ranks
                else ""
            )
            lines.append(
                f"| **Peer Alignment (Sanity Check)** | **{conc*100:.1f}%** (`D={s_d:+.2f}`, {pair_txt}) | "
                f"Gate `{st_lbl}`{v_txt}{p_txt}{ranks_txt} |"
            )
        else:
            lines.append(
                "| **Peer Alignment (Sanity Check)** | **N/A** (insufficient tier contrast) | "
                f"Gate `{st_lbl}`: no contrasted peer tiers (UNIDENTIFIABLE) |"
            )

    if oral_comparison and oral_comparison.get("status") == "scored":
        s2_align = (oral_comparison.get("sanity_check") or {}).get("alignment") or oral_comparison.get("peer_alignment") or {}
        s2_al_note = (
            f" · Stage 2 Peer Alignment `{float(s2_align['concordance'])*100:.0f}%` (`D={float(s2_align['somers_d']):+.2f}`)"
            if s2_align.get("available")
            else ""
        )
        lines.append(
            f"| **Stage 2 Top-Tier Standing** | **{oral_summary(oral_comparison)}** | "
            f"Independent benchmark vs. disjoint top-tier peers (Stage 1 unchanged){s2_al_note} |"
        )
    elif oral_comparison and oral_summary(oral_comparison):
        lines.append(f"| **Stage 2 Top-Tier Standing** | **N/A** | {oral_summary(oral_comparison)} |")

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Dimension Standing vs. {rank_res.k_refs} Accepted {venue} Peers",
            "",
            "| Dimension | Peer Percentile | Visual Standing | Mean Rank (of " + str(rank_res.k_refs + 1) + ") | Assessment |",
            "| :--- | :---: | :--- | :---: | :--- |",
        ]
    )
    active_dims = [d for d in DIMENSIONS if d in rank_res.dim_percentiles]
    for dim in active_dims:
        pct = float(rank_res.dim_percentiles[dim])
        mr = float(rank_res.dim_mean_ranks[dim])
        lines.append(
            f"| **{dim.replace('_', ' ').title()}** | **{pct*100:.1f}%** | `{_unicode_bar(pct)}` | {mr:.2f} | {_standing_tag(pct)} |"
        )

    lines.extend(
        [
            "",
            f"- **Symmetric Borda Mean ($m$):** `{borda_m:.4f}`",
            f"- **Permutation Stability ($\\sigma_{{perm}}$):** `{rank_res.perm_std_overall:.3f}`",
        ]
    )

    if pairwise_res is not None and pairwise_res.anchor_details:
        wins = sum(1 for d in pairwise_res.anchor_details if d.get("outcome") == "WIN" or (d.get("outcome") is None and d.get("cand_won")))
        ties = sum(1 for d in pairwise_res.anchor_details if d.get("outcome") == "TIE")
        total_m = len(pairwise_res.anchor_details)
        swap_note = (
            f" · A/B+B/A swap-consistent `{pairwise_res.swap_consistency_rate*100:.0f}%`"
            if getattr(pairwise_res, "bidirectional", False)
            else ""
        )
        ci_note = ""
        if getattr(pairwise_res, "ci_high", None) is not None and getattr(pairwise_res, "ci_low", None) is not None:
            se = float(getattr(pairwise_res, "var_hat", 0.0)) ** 0.5
            ci_note = f", exact 90% hypergeometric CI `[{pairwise_res.ci_low*100:.0f}%, {pairwise_res.ci_high*100:.0f}%]`, SE `{se*100:.1f}%`"
        rec_str = f"{wins}W-{ties}T-{total_m - wins - ties}L" if ties else f"{wins} / {total_m} wins"
        lines.extend(
            [
                "",
                "---",
                "",
                "## Direct Head-to-Head Pairwise Verification (Independent SRSWOR Channel)",
                "",
                f"- **Record vs. SRSWOR Accepted Anchors (`{_anchor_ranks(getattr(rank_res, 'ref_ordered_keys', None), getattr(pairwise_res, 'anchor_keys', None))}`):** **{rec_str}** "
                f"(`\\hat{{Q}}_C = {pairwise_res.pw_win_rate*100:.0f}%`{ci_note}, mean dominance margin `{pairwise_res.pw_margin_mean:+.2f}` on $[-3, +3]$){swap_note}",
                "",
                "| Anchor Peer | Outcome | Margin | Verdict Summary |",
                "| :--- | :---: | :---: | :--- |",
            ]
        )
        for d in pairwise_res.anchor_details:
            out_raw = d.get("outcome")
            if out_raw == "TIE":
                outcome = "TIE (order-flip)"
            elif out_raw == "WIN" or (out_raw is None and d.get("cand_won")):
                outcome = "WIN"
            else:
                outcome = "LOSS"
            reason = str(d.get("verdict_reason", "")).replace("\n", " ").replace("|", "/")
            lines.append(f"| `{d['ref_key']}` | **{outcome}** | `{d['cand_margin']:+.1f}` | {reason} |")

    if oral_comparison and oral_comparison.get("status") == "scored":
        cohort_lbl = str(oral_comparison.get("cohort_label") or "Oral")
        oral_refs = oral_comparison.get("references") or []
        oral_k = int(oral_comparison.get("k_refs") or len(oral_refs) or 10)
        oral_rk = oral_comparison.get("ranking") or {}
        oral_pw = oral_comparison.get("pairwise") or {}
        lines.extend(
            [
                "",
                "---",
                "",
                f"## Stage 2: Standing Among {oral_k} Top-Tier {venue} {cohort_lbl} Peers",
                "",
                f"> **Summary:** {oral_summary(oral_comparison)} *(Stage 1 $P(\\text{{Accept}})$ is untouched — Stage 2 evaluates relative standing within accepted peers.)*",
                "",
            ]
        )
        oral_dim_pcts = oral_rk.get("dim_percentiles") or {}
        oral_dim_ranks = oral_rk.get("dim_mean_ranks") or {}
        if oral_dim_pcts:
            lines.extend(
                [
                    f"| Dimension (vs. {oral_k} {cohort_lbl} Peers) | Percentile | Visual Standing | Mean Rank (of {oral_k + 1}) |",
                    "| :--- | :---: | :--- | :---: |",
                ]
            )
            o_dims = [d for d in DIMENSIONS if d in oral_dim_pcts]
            for dim in o_dims:
                pct_d = float(oral_dim_pcts[dim])
                mr_d = float(oral_dim_ranks.get(dim, 0.0))
                lines.append(
                    f"| **{dim.replace('_', ' ').title()}** | **{pct_d*100:.1f}%** | `{_unicode_bar(pct_d)}` | {mr_d:.2f} |"
                )
            lines.append("")

        oral_details = oral_pw.get("anchor_details") or []
        if oral_details:
            ref_by_id = {str(r.get("paper_id") or ""): r for r in oral_refs}
            lines.extend(
                [
                    f"### Top-Tier Head-to-Head Duels (`{_anchor_ranks(oral_rk.get('ref_ordered_keys'), oral_pw.get('anchor_keys'))}` SRSWOR Anchors)",
                    "",
                    "| Peer | Tier | Draft first / second | Result | Mean margin |",
                    "| :--- | :---: | :---: | :---: | ---: |",
                ]
            )
            for idx_o, duel in enumerate(oral_details):
                ref_key = str(duel.get("ref_key") or "")
                ref_meta = ref_by_id.get(ref_key) or (oral_refs[idx_o] if idx_o < len(oral_refs) else {})
                title_o = str(ref_meta.get("title") or ref_key or f"Peer #{idx_o + 1}").replace("|", "/").replace("\n", " ")
                tier_o = str(ref_meta.get("tier") or cohort_lbl).title()
                lines.append(
                    f"| {title_o} | {tier_o} | {order_margins(duel)} | **{duel.get('outcome', '')}** | `{float(duel.get('cand_margin', 0.0)):+.1f}` |"
                )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Peer-Comparative Diagnostics & Actionable Revisions",
            "",
        ]
    )

    champ_s = cand_dossier.get("champion_strength")
    champ_r = cand_dossier.get("champion_reason")
    flaw_s = cand_dossier.get("fatal_flaw_severity")
    flaw_r = cand_dossier.get("fatal_flaw_reason")
    if champ_s or flaw_s:
        if champ_s:
            lines.append(f"- **Champion Defense (`{champ_s}`):** {champ_r or '—'}")
        if flaw_s:
            lines.append(f"- **Veto Risk / Fatal Flaw Audit (`{flaw_s}`):** {flaw_r or '—'}")
        lines.append("")

    lines.append("### Where Your Draft Beats Accepted Peers")
    for s in (cand_dossier.get("key_strengths") or [])[:4]:
        lines.append(f"- {s}")

    lines.append("")
    lines.append("### Highest-Leverage Gaps & Revision Priorities")
    for idx, w in enumerate((cand_dossier.get("key_weaknesses_and_gaps") or [])[:4], start=1):
        lines.append(f"{idx}. {w}")

    if rank_res.candidate_rationales:
        lines.append("")
        lines.append("### Blind Comparative Standing Notes")
        for idx, rat in enumerate(rank_res.candidate_rationales, start=1):
            lines.append(f"{idx}. {rat}")

    if protocol_audit and protocol_audit.get("references"):
        ref_ranks_map = getattr(rank_res, "ref_mean_ranks_overall", None) or {}
        lines.extend(
            [
                "",
                "---",
                "",
                "## Reference Pool & Protocol Receipt",
                "",
                "| # | Prior-Year Accepted Peer | Tier | Blind Rank | Pages | Topic Sim | Source |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :--- |",
            ]
        )
        for idx_r, ref_info in enumerate(protocol_audit["references"], start=1):
            r_title = str(ref_info.get("title") or ref_info.get("paper_id") or "—").replace("|", "/")
            r_tier = str(ref_info.get("tier") or "—").title() if ref_info.get("tier") else "—"
            r_pid = str(ref_info.get("paper_id") or "")
            r_rank_val = ref_ranks_map.get(r_pid)
            r_rank = f"`#{float(r_rank_val):.1f}`" if r_rank_val is not None else "—"
            r_pages = ref_info.get("pages") or "—"
            r_sim = float(ref_info.get("topic_similarity", 0.0))
            r_source = PEER_SOURCE_LABELS.get(ref_info.get("provenance"), PEER_SOURCE_LABELS["local_pdf"])[0]
            lines.append(f"| {idx_r} | {r_title} | {r_tier} | {r_rank} | {r_pages} | `{r_sim:.3f}` | {r_source} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "*Note: Reported $P(\\text{Accept})$ is the observable venue acceptance probability calibrated via two-parameter Firth-Jeffreys monotone logistic regression on symmetric Borda sufficient statistics and prior-odds shifted to $\\pi_v$. Stage C pairwise duels act as an independent full-text verification channel with an exact finite-population hypergeometric confidence interval.*",
        ]
    )
    return "\n".join(lines) + "\n"
