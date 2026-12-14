"""Tests for Stage-2 parallel top-tier cohort benchmarking and PDF number-line rendering."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from p_accept.blind import RawPaper
from p_accept.oral import (
    AWARD_TIERS,
    ORAL_K,
    _topic,
    classify_oral_standing,
    cohort_tier_summary,
    eligible,
    format_basket_mix,
    ordinal,
    search_oral_peers,
)
from p_accept.pdf_report import build_report_html, render_report_pdf
from p_accept.report import format_report_markdown, oral_summary, order_margins


def test_stage2_eligibility_gate() -> None:
    assert eligible({"tier_key": "accept"}) is True
    assert eligible({"tier_key": "strong_accept"}) is True
    assert eligible({"tier_key": "borderline_accept"}) is False
    assert eligible({"tier_key": "borderline_reject"}) is False
    assert eligible({"tier_key": "reject"}) is False


def test_cohort_tier_summary_and_standing() -> None:
    assert cohort_tier_summary(["oral", "oral"]) == ("oral", "Oral", "口头报告")
    assert cohort_tier_summary(["award", "award"]) == ("award", "Best / Award", "最佳 / 获奖")
    assert cohort_tier_summary(["award", "oral"]) == ("award_and_oral", "Best Paper & Oral", "最佳论文与口头报告")
    assert cohort_tier_summary(["award", "spotlight"]) == ("award_and_spotlight", "Best Paper & Spotlight", "最佳论文与 Spotlight")
    assert cohort_tier_summary(["award", "main"]) == ("award_and_main", "Best Paper & Nominees", "最佳论文与提名")
    assert cohort_tier_summary(["spotlight", "spotlight"]) == ("spotlight", "Spotlight", "Spotlight 亮点")
    assert format_basket_mix({"award": 3, "oral": 7}) == "3 Best/Award + 7 Oral"
    assert format_basket_mix({"award": 3, "spotlight": 7}, zh=True) == "3 篇最佳/获奖 + 7 篇 Spotlight"
    assert format_basket_mix({"award": 6, "main": 4}) == "6 Best/Nominee + 4 Accepted"
    assert format_basket_mix({"award": 6, "main": 4}, zh=True) == "6 篇最佳/提名 + 4 篇录用"
    assert ordinal(73) == "73rd" and ordinal(81) == "81st" and ordinal(12) == "12th" and ordinal(83) == "83rd"

    st_top = classify_oral_standing(0.85, "oral")
    assert st_top["key"] == "top_quartile"
    assert classify_oral_standing(0.15, "oral")["key"] == "solid_accept"


def test_presets_have_verified_awards() -> None:
    cand = RawPaper(
        paper_id="cand_llm",
        title="Transformers and Diffusion Models for Reasoning",
        abstract="Language model training dynamics, diffusion sampling, and alignment.",
        raw_text="Transformers and Diffusion Models for Reasoning.",
    )
    for venue, yr in (("ICLR", 2026), ("ICML", 2026), ("ICLR", 2025), ("NeurIPS", 2025), ("CVPR", 2025)):
        preset, matches, tiers = search_oral_peers(
            cand, venue, ref_year=yr, top_k=10, allow_spotlight_fallback=False, min_required=1, allowed_tiers=AWARD_TIERS
        )
        assert preset is not None and tiers == AWARD_TIERS
        assert len(matches) >= 3, f"Expected >=3 tagged awards in {venue} {yr}, got {len(matches)}"


def test_misplaced_abstract_recovery() -> None:
    raw_text = (
        "Title of Paper\n\n"
        "This paper investigates scalable reinforcement learning across heterogeneous physics environments "
        "using a unified computation graph that trains generalist agents across seventy four diverse tasks "
        "with strong zero shot transfer, controlled ablations, hardware benchmarks, and reproducible multi seed evaluation suites.\n\n"
        "1 Introduction Abstract\nFigure 1: Overview diagram.\n"
    )
    paper = RawPaper(paper_id="cand", title="Heterogeneous RL", raw_text=raw_text)
    topic = _topic(paper)
    assert "unified computation graph" in topic
    assert "Figure 1:" not in topic


def test_search_oral_peers_iclr_and_cvpr_fallback() -> None:
    cand = RawPaper(
        paper_id="cand_rl",
        title="Generalist Reinforcement Learning Agents in Physics Simulation",
        abstract="We study reinforcement learning and world models for general control agents.",
        raw_text="Generalist Reinforcement Learning Agents in Physics Simulation.",
    )
    preset, matches, tiers = search_oral_peers(cand, "ICLR", ref_year=2025, top_k=15, min_required=ORAL_K)
    assert preset is not None
    assert len(matches) >= ORAL_K
    assert tiers == frozenset({"oral", "award"})
    assert all(str(m.get("tier") or "").lower() in {"oral", "award"} for m in matches)

    # CVPR 2025 has spotlight peers (no oral tier); fallback should label them honestly.
    cand_cv = RawPaper(
        paper_id="cand_cv",
        title="3D Gaussian Splatting for Dynamic Scene Reconstruction",
        abstract="Neural rendering and 3D Gaussian splatting for dynamic novel view synthesis.",
        raw_text="3D Gaussian Splatting for Dynamic Scene Reconstruction.",
    )
    preset_cv, matches_cv, tiers_cv = search_oral_peers(
        cand_cv, "CVPR", ref_year=2025, top_k=15, allow_spotlight_fallback=True, min_required=ORAL_K
    )
    assert preset_cv is not None
    assert len(matches_cv) >= ORAL_K
    assert "spotlight" in tiers_cv


def test_icml2026_award_plus_spotlight_stratification(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """ICML 2026 has 7 awards + 529 spotlights + 0 non-award orals: Step 2 must fall back to spotlights."""
    from p_accept import oral as oral_mod
    from p_accept.presets import _PEER_SIDECAR

    cand = RawPaper(
        paper_id="cand_wm",
        title="World Models for Hierarchical Reinforcement Learning",
        abstract="We study world models, latent planning, and reinforcement learning agents.",
        raw_text="World Models for Hierarchical Reinforcement Learning.",
    )

    def _fake_download(preset, matches, k, cache_dir, **kwargs):
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        prov_path = cache_dir / _PEER_SIDECAR
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
        paths = []
        for idx, m in enumerate(matches[:k]):
            fname = f"ref_{m['tier']}_{idx:02d}.pdf"
            p = cache_dir / fname
            p.write_bytes(f"%PDF-1.4\n%stub {fname} {m['title']}\n".encode("utf-8"))
            paths.append(p)
            prov[fname] = {
                "paper_id": m.get("id", fname),
                "title": m["title"],
                "tier": m["tier"],
                "award_name": m.get("award_name", ""),
                "venue": preset["venue"],
                "year": preset["year"],
                "source_type": "official_pdf",
            }
        prov_path.write_text(json.dumps(prov), encoding="utf-8")
        return {"pdf_paths": paths, "downloaded": len(paths)}

    def _fake_blind(path: Path, venue: str = "", label: str = "oral", **kwargs):
        prov = json.loads((path.parent / _PEER_SIDECAR).read_text(encoding="utf-8"))
        meta = prov[path.name]
        title = meta["title"]
        return RawPaper(
            paper_id=path.stem,
            title=title,
            abstract=f"{title}: world models, latent dynamics, and reinforcement learning benchmarks.",
            raw_text=(f"{title}. World models, latent dynamics, and reinforcement learning benchmarks. " * 20),
            metadata={"page_count": 14},
            source_path=str(path),
            label=label,
        )

    monkeypatch.setattr(oral_mod, "download_preset_peers", _fake_download)
    monkeypatch.setattr(oral_mod, "is_valid_pdf", lambda b, min_pages=1: True)
    monkeypatch.setattr(oral_mod, "blind_pdf_file", _fake_blind)

    audit, cohort_tier = oral_mod.oral_references(
        cand,
        [],
        venue="ICML",
        year=2026,
        directory=tmp_path / "icml_stage2",
        fetch=True,
        k=10,
        award_quota=3,
    )
    assert cohort_tier == "award_and_spotlight"
    assert len(audit.valid_refs) == 10
    tiers = [str(r.label) for r in audit.valid_refs]
    assert tiers.count("award") == 3
    assert tiers.count("spotlight") == 7
    assert any(r.metadata.get("award_name") for r in audit.valid_refs if r.label == "award")


def test_micro2026_and_isca2026_best_paper_nominee_stage2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """ISCA & MICRO have no Oral/Spotlight tier: Stage 2 expands Best Paper & Nominees up to 6 + disjoint accepted."""
    from p_accept import oral as oral_mod
    from p_accept.presets import _PEER_SIDECAR

    cand = RawPaper(
        paper_id="cand_arch",
        title="Hardware Prefetching and Cache Co-Design for LLM Inference Accelerators",
        abstract="We study cache miss handling, prefetching, memory hierarchy, and LLM inference accelerators.",
        raw_text="Hardware Prefetching and Cache Co-Design for LLM Inference Accelerators.",
    )

    def _fake_download(preset, matches, k, cache_dir, **kwargs):
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        prov_path = cache_dir / _PEER_SIDECAR
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
        paths = []
        for idx, m in enumerate(matches[:k]):
            safe_id = str(m.get("id") or f"{preset['year']}_{m['tier']}_{idx:02d}").replace("/", "_")
            fname = f"ref_{safe_id}.pdf"
            p = cache_dir / fname
            p.write_bytes(f"%PDF-1.4\n%stub {fname} {m['title']}\n".encode("utf-8"))
            paths.append(p)
            prov[fname] = {
                "paper_id": m.get("id", fname),
                "title": m["title"],
                "tier": m["tier"],
                "award_name": m.get("award_name", ""),
                "venue": preset["venue"],
                "year": preset["year"],
                "source_type": "official_pdf",
            }
        prov_path.write_text(json.dumps(prov), encoding="utf-8")
        return {"pdf_paths": paths, "downloaded": len(paths)}

    def _fake_blind(path: Path, venue: str = "", label: str = "main", **kwargs):
        prov = json.loads((path.parent / _PEER_SIDECAR).read_text(encoding="utf-8"))
        meta = prov[path.name]
        title = meta["title"]
        return RawPaper(
            paper_id=path.stem,
            title=title,
            abstract=f"{title}: cache prefetching, memory architecture, and LLM accelerator design.",
            raw_text=(f"{title}. Cache prefetching, memory architecture, and LLM accelerator design. " * 20),
            metadata={"page_count": 13},
            source_path=str(path),
            label=label,
        )

    monkeypatch.setattr(oral_mod, "download_preset_peers", _fake_download)
    monkeypatch.setattr(oral_mod, "is_valid_pdf", lambda b, min_pages=1: True)
    monkeypatch.setattr(oral_mod, "blind_pdf_file", _fake_blind)

    for venue in ("MICRO", "ISCA"):
        audit, cohort_tier = oral_mod.oral_references(
            cand,
            [],
            venue=venue,
            year=2026,
            directory=tmp_path / f"{venue.lower()}_stage2",
            fetch=True,
            k=10,
            award_quota=3,
        )
        assert cohort_tier == "award"
        assert len(audit.valid_refs) == 10
        tiers = [str(r.label) for r in audit.valid_refs]
        assert tiers.count("award") == 10, f"{venue} expected 10 Best/Nominee peers (incl. sister venues), got {tiers.count('award')}"
        src_venues = {str(r.metadata.get("source_venue") or "") for r in audit.valid_refs}
        assert venue in src_venues and len(src_venues) >= 2
        assert all(r.metadata.get("award_name") for r in audit.valid_refs)


def test_number_line_and_stage2_pdf_en_zh(tmp_path: Path) -> None:
    sample_json = Path("examples/example_report_ICLR2025_Oral.json")
    payload = json.loads(sample_json.read_text(encoding="utf-8"))
    orig_p = float(payload["calibration"]["p_accept"]) * 100.0

    # Stage-1 only: minimalist probability number line is present, Stage 2 absent, headline untouched.
    payload_s1 = dict(payload)
    payload_s1.pop("oral_comparison", None)
    html_s1 = build_report_html(payload_s1, lang="en")
    assert f">{orig_p:.1f}%<" in html_s1
    assert "Venue avg" in html_s1
    assert '<div class="stage2-box">' not in html_s1

    # Add Stage-2 10-peer Accepted Score (no recalibration!).
    payload["oral_comparison"] = {
        "status": "scored",
        "methodology": "stage1_cohort_reuse",
        "cohort_tier": "oral",
        "cohort_label": "Oral",
        "cohort_label_zh": "口头报告",
        "k_refs": 10,
        "ref_year": 2025,
        "overall_percentile": 0.87,
        "overall_mean_rank": 2.3,
        "standing": classify_oral_standing(0.87, "oral"),
        "ranking": {
            "dim_percentiles": {
                "novelty": 0.85,
                "methodology": 0.80,
                "experiments": 0.75,
                "clarity": 0.92,
                "veto_resistance": 0.88,
                "overall": 0.87,
            },
            "dim_mean_ranks": {
                "novelty": 2.5,
                "methodology": 3.0,
                "experiments": 3.5,
                "clarity": 1.8,
                "veto_resistance": 2.2,
                "overall": 2.3,
            },
        },
        "pairwise": {
            "anchor_details": [
                {"ref_key": "ORAL_1", "outcome": "WIN", "cand_margin": 2.0, "margin_cand_first": 2, "margin_ref_first": 2},
                {"ref_key": "ORAL_2", "outcome": "WIN", "cand_margin": 1.5, "margin_cand_first": 2, "margin_ref_first": 1},
                {"ref_key": "ORAL_3", "outcome": "TIE", "cand_margin": 0.0, "margin_cand_first": 1, "margin_ref_first": -1},
            ]
        },
        "references": [
            {"paper_id": f"ORAL_{i}", "title": f"Top Oral Paper {i}", "tier": "oral", "pages": 16, "topic_similarity": 0.22}
            for i in range(1, 11)
        ],
    }

    html_en = build_report_html(payload, lang="en")
    assert f">{orig_p:.1f}%<" in html_en
    assert "Stage 2 · Accepted Score" in html_en
    assert '<div class="stage2-big">87%</div>' in html_en
    assert "Stage 2 · Saturated Plateau" in html_en
    assert "Paper Quality" in html_en
    assert "Dashed hex = Accepted Median" in html_en
    assert "Oral median" not in html_en
    assert "Acceptance Probability unchanged" in html_en
    assert "Top Oral Paper 1" in html_en

    html_zh = build_report_html(payload, lang="zh")
    assert f">{orig_p:.1f}%<" in html_zh
    assert "第二阶段 · 录用论文内得分" in html_zh
    assert '<div class="stage2-big">87%</div>' in html_zh
    assert "第二阶段 · 饱和高分区" in html_zh
    assert "虚线六边形 = 录用中位数" in html_zh
    assert "口头报告中位数" not in html_zh
    assert "不改变上方录用概率" in html_zh

    out_pdf = tmp_path / "stage2_en.pdf"
    engine = render_report_pdf(payload, out_pdf, lang="en")
    assert engine in {"chrome", "matplotlib"}
    assert out_pdf.exists() and out_pdf.read_bytes().startswith(b"%PDF-")

    assert "Accepted Score 87%" in oral_summary(payload["oral_comparison"], lang="en")
    assert "87th pct" in oral_summary(payload["oral_comparison"], lang="en")
    assert "录用得分 87%" in oral_summary(payload["oral_comparison"], lang="zh")
    assert order_margins({"margin_cand_first": 2, "margin_ref_first": -1}) == "+2 / -1"

    # Markdown report also preserves P(Accept) and appends Stage 2 table cleanly.
    rk_ns = SimpleNamespace(**payload["ranking"])
    md = format_report_markdown(
        payload.get("candidate_title") or payload.get("candidate") or "Kinetix",
        payload["venue"],
        rk_ns,
        payload["calibration"],
        payload["dossier"],
        protocol_audit=payload.get("protocol_audit"),
        oral_comparison=payload["oral_comparison"],
    )
    assert "## Stage 2: Standing Among 10 Top-Tier ICLR Oral Peers" in md
    assert "Top Oral Paper 1" in md


def test_stage2_never_mutates_stage1_verdict() -> None:
    """Stage 2 scores relative top-tier standing independently without capping Stage 1 Strong Accept."""
    sample_json = Path("examples/example_report_ICLR2025_Oral.json")
    payload = json.loads(sample_json.read_text(encoding="utf-8"))
    orig_p = float(payload["calibration"]["p_accept"]) * 100.0
    p_low = json.loads(json.dumps(payload))
    p_low["oral_comparison"]["accepted_score"] = 0.42

    html_en = build_report_html(p_low, lang="en")
    assert f">{orig_p:.1f}%<" in html_en
    assert ">Strong Accept</div>" in html_en
    assert "Acceptance Probability unchanged" in html_en

    html_zh = build_report_html(p_low, lang="zh")
    assert ">强烈推荐</div>" in html_zh
