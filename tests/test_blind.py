"""Automated blinding & leakage-audit unit tests (synthetic + all 26 real architecture Best Papers)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pymupdf
import numpy as np
import pytest
from PIL import Image

from p_accept.blind import (
    RawPaper,
    _author_pattern,
    _extract_page0_blind_figure,
    _strip_terminal_sections,
    audit_blinding,
    blind_paper,
    blind_pdf_file,
    create_sealed_pool,
    render_blind_page_montages,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BEST_PAPERS_JSON = REPO_ROOT / "data" / "architecture_best_papers.json"


def test_synthetic_blinding_strips_all_cues() -> None:
    raw = RawPaper(
        paper_id="SYN-001",
        title="HyperAccel: Ultra-Fast Matrix Multiplication on Custom Silicon",
        authors=["Alice Zhang", "Bob Smith"],
        raw_text="""Published as a conference paper at ICLR 2025
HyperAccel: Ultra-Fast Matrix Multiplication on Custom Silicon
Alice Zhang, Bob Smith
Stanford University
alice@stanford.edu, bob@stanford.edu
arXiv:2501.12345v2

Abstract
We introduce a novel systolic architecture that achieves 4.2x speedup using IEEE 754 arithmetic.
Our code is available at https://github.com/alicezhang/hyperaccel.
This paper won the Best Paper Award at ISCA 2025.

1 Introduction
In this work, Alice Zhang and colleagues study matrix multiplication.
Permission to make digital or hard copies of all or part of this work for personal or classroom use.
© 2025 IEEE. DOI: 10.1109/ISCA.2025.00012

2 Methodology
We design a hierarchical buffer with 16-way banked SRAM and achieve 92% utilization.

Acknowledgments
Supported by NSF grant 123456.

References
[1] Vaswani et al., NeurIPS 2017.
""",
        venue="ICLR",
        year=2025,
        label="oral",
    )

    bp = blind_paper(raw, "Paper_01", include_title=False, strict=True)
    assert bp.audit_passed, f"Unexpected audit findings: {bp.audit_findings}"
    assert "Alice Zhang" not in bp.blind_text
    assert "Bob Smith" not in bp.blind_text
    assert "alice@stanford.edu" not in bp.blind_text
    assert "ICLR" not in bp.blind_text
    assert "ISCA" not in bp.blind_text
    assert "Best Paper" not in bp.blind_text
    assert "github.com" not in bp.blind_text
    assert "arXiv" not in bp.blind_text
    assert "NSF grant" not in bp.blind_text
    assert "Vaswani" not in bp.blind_text
    assert "FP-754" in bp.blind_text  # technical content preserved!
    assert "16-way banked SRAM" in bp.blind_text


def test_audit_catches_injected_leaks() -> None:
    dirty = "# [Paper_01]\n## Abstract\nAccepted at NeurIPS 2025! Best Paper Award! Email: test@mit.edu"
    passed, findings = audit_blinding(dirty, known_authors=["Jane Doe"])
    assert not passed
    assert len(findings) >= 3


def test_sealed_pool_shuffles_and_separates_manifest(tmp_path: Path) -> None:
    cand = RawPaper("CAND", "Candidate Paper Title Here", "Abstract\nNovel method.\n1 Introduction\nDetails.")
    refs = [
        RawPaper(f"REF_{i}", f"Reference Paper Title {i} Long", f"Abstract\nRef {i} method.\n1 Introduction\nBody {i}.")
        for i in range(5)
    ]
    pool = create_sealed_pool(cand, refs, strict=True)
    assert len(pool.papers) == 6
    assert pool.candidate_anon_id in pool.key_map
    assert pool.key_map[pool.candidate_anon_id]["is_candidate"] is True

    arena, manifest = pool.save(tmp_path / "arena", tmp_path / "sealed")
    assert len(list(arena.glob("Paper_*.md"))) == 6
    assert manifest.exists()
    assert not (arena / "sealed_manifest.json").exists()


def test_render_blind_page_montages_skips_page0_and_masks_terminal_sections(tmp_path: Path) -> None:
    pdf_path = tmp_path / "synthetic.pdf"
    doc = pymupdf.open()
    # Page 0: dark title/author banner (must be skipped completely)
    p0 = doc.new_page(width=600, height=800)
    p0.draw_rect(pymupdf.Rect(50, 50, 550, 750), fill=(0, 0, 0))
    p0.insert_text((80, 120), "Author Name — Stanford University", fontsize=18)

    # Page 1: header band + interior dark diagram + footer band
    p1 = doc.new_page(width=600, height=800)
    p1.draw_rect(pymupdf.Rect(0, 0, 600, 50), fill=(0, 0, 0))  # running header (should be masked white)
    p1.draw_rect(pymupdf.Rect(150, 250, 450, 550), fill=(0.1, 0.1, 0.1))  # interior figure (should remain dark!)
    p1.draw_rect(pymupdf.Rect(0, 750, 600, 800), fill=(0, 0, 0))  # running footer (should be masked white)

    # Page 2: body top + References mid-page + dark content below References (should be masked white)
    p2 = doc.new_page(width=600, height=800)
    p2.insert_text((100, 200), "4 Evaluation Results", fontsize=14)
    p2.insert_text((100, 400), "References", fontsize=14)
    p2.draw_rect(pymupdf.Rect(100, 440, 500, 700), fill=(0, 0, 0))

    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "montages", max_montages=2)
    assert len(montages) == 1
    assert montages[0].exists()
    # Montage filename must be completely opaque (never embed source PDF filename!)
    assert montages[0].name == "page_m1.jpg"
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    # 2 interior pages pack into a 1x2 horizontal strip: left is Page 1, right is Page 2
    _, w = arr.shape
    q1 = arr[:, : w // 2]
    q2 = arr[:, w // 2 :]
    # Page 1 header & footer bands masked white; center interior diagram preserved dark
    assert float(q1[: int(q1.shape[0] * 0.07), :].mean()) > 245.0
    assert float(q1[int(q1.shape[0] * 0.93) :, :].mean()) > 245.0
    assert float(q1[int(q1.shape[0] * 0.35) : int(q1.shape[0] * 0.65), int(q1.shape[1] * 0.35) : int(q1.shape[1] * 0.65)].mean()) < 100.0
    # Page 2 bottom half (below "References") masked white
    assert float(q2[int(q2.shape[0] * 0.58) :, :].mean()) > 245.0


def test_stage_a_zero_candidate_header_and_filename_leak(tmp_path: Path) -> None:
    from p_accept.dossier import extract_dossier
    from p_accept.evaluators.base import BaseOfflineEvaluator, EvalResponse

    seen_prompts: list[str] = []

    class _CaptureEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "mock-blind"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            seen_prompts.append(user_prompt)
            return EvalResponse(
                model="mock-blind",
                provider="mock",
                raw_text="{}",
                parsed={
                    "research_area": "eda",
                    "novelty_and_delta_audit": "Novel hardware delta.",
                    "methodology_and_soundness_audit": "Sound derivations.",
                    "full_evaluation_and_visual_audit": "Strong benchmarks.",
                    "writing_and_presentation_audit": "Clear writing.",
                    "fatal_flaw_severity": "minor",
                    "fatal_flaw_reason": "Minor missing ablation.",
                    "champion_strength": "solid",
                    "champion_reason": "Solid engineering improvement.",
                    "key_strengths": ["Fast kernel"],
                    "key_weaknesses_and_gaps": ["Need wider sweep"],
                },
            )

    ev = _CaptureEval()
    # 1. Both # [Candidate] and # [Ref_01] headers MUST be neutralized to # [Manuscript]
    extract_dossier("p_cand", "# [Candidate]\n\n## Abstract\nMethod A.", ev, prompt_version="v3_full_veto")
    extract_dossier("p_ref", "# [Ref_01]\n\n## Abstract\nMethod B.", ev, prompt_version="v3_full_veto")
    assert len(seen_prompts) == 2
    for pr in seen_prompts:
        assert "# [Manuscript]" in pr
        assert "[Candidate]" not in pr
        assert "[Ref_01]" not in pr

    # 2. Role-revealing image directory names (cand/ or ref_01/) MUST be rejected
    bad_img = tmp_path / "cand" / "page_m1.jpg"
    bad_img.parent.mkdir(parents=True, exist_ok=True)
    bad_img.write_bytes(b"fake")
    with pytest.raises(ValueError, match="role-revealing image path"):
        extract_dossier("p_cand2", "# [Paper_01]\n\nBody.", ev, prompt_version="v3_full_veto", image_paths=[bad_img])

    # 3. Neutral image directory names (doc_03/page_m1.jpg) pass cleanly
    good_img = tmp_path / "doc_03" / "page_m1.jpg"
    good_img.parent.mkdir(parents=True, exist_ok=True)
    good_img.write_bytes(b"fake")
    td = extract_dossier("p_ok", "# [Paper_03]\n\nBody.", ev, prompt_version="v3_full_veto", image_paths=[good_img])
    assert td.dossier["research_area"] == "eda"


@pytest.mark.skipif(not BEST_PAPERS_JSON.exists(), reason="Architecture best-paper manifest unavailable")
def test_all_26_real_architecture_best_papers_pass_strict_blinding() -> None:
    lib_root_str = os.environ.get("P_ACCEPT_ARCH_LIB", "")
    if not lib_root_str or not Path(lib_root_str).exists():
        pytest.skip("Set P_ACCEPT_ARCH_LIB to local architecture proceedings PDF root to run 26-PDF audit")
    lib_root = Path(lib_root_str)
    manifest = json.loads(BEST_PAPERS_JSON.read_text(encoding="utf-8"))
    checked = 0
    for vkey, vinfo in manifest["venues"].items():
        for ap in vinfo["award_papers"]:
            pdf_path = lib_root / ap["rel_path"]
            if not pdf_path.exists():
                continue
            raw = blind_pdf_file(
                pdf_path,
                paper_id=ap["id"],
                title=ap["title"],
                venue=vinfo["conference"],
                year=vinfo["year"],
                label=ap["award"],
            )
            bp = blind_paper(raw, "Paper_01", max_body_chars=16000, include_title=False, strict=True)
            assert bp.audit_passed, f"{ap['id']} failed audit: {bp.audit_findings}"
            assert bp.char_count >= 2500, f"{ap['id']} extracted too little text ({bp.char_count} chars)"
            checked += 1
    assert checked == 26, f"Expected 26 verified Best Papers, checked {checked}"


def test_wrapped_lowercase_references_line_is_not_a_section_header() -> None:
    """A sentence wrapped so that "references." sits alone on a line must not truncate the body."""
    intro = "1. Introduction\n" + "We study few-shot detection with a handful of normal images. " * 40
    setup = (
        "4.1. Setup\nFor each seed all detectors share the same\nreferences.\n"
        "Evaluation Metrics. We report AUROC.\n"
    )
    results = "4.2. Results\n" + "Table 1 shows consistent gains over every baseline. " * 30
    body = intro + setup + results + "\nReferences\n[1] A. Author. Some paper. 2024.\n"
    stripped = _strip_terminal_sections(body)
    assert "Evaluation Metrics" in stripped
    assert "Table 1 shows consistent gains" in stripped
    assert "[1] A. Author" not in stripped


@pytest.mark.parametrize("header", ["References", "REFERENCES", "5. References", "Appendix", "Acknowledgments"])
def test_capitalized_terminal_headers_are_still_stripped(header: str) -> None:
    body = "1. Introduction\n" + "Main text of the paper. " * 60 + f"\n{header}\n" + "Tail material that must be removed.\n"
    stripped = _strip_terminal_sections(body)
    assert "Main text of the paper." in stripped
    assert "Tail material that must be removed." not in stripped


@pytest.mark.parametrize(
    "leak_phrase",
    [
        "Accept (Poster)",
        "Accept (Oral).",
        "Accept (Spotlight), camera ready",
        "Decision: Accept (Poster) ",
        "Accept: poster",
        "Accept: Oral.",
        "Artifacts Available",
        "Artifacts Evaluated",
        "Artifact Functional",
        "Artifact Reusable",
        "Proceedings of the '25 Symposium",
    ],
)
def test_audit_and_redaction_catch_decision_and_badge_boundaries(leak_phrase: str) -> None:
    dirty = f"# [Paper_01]\n## Abstract\nResult summary.\n## Main Body\nStatus: {leak_phrase}\nEnd."
    passed, findings = audit_blinding(dirty)
    assert not passed, f"audit_blinding missed {leak_phrase!r}"
    assert findings

    raw = RawPaper(
        paper_id="SYN-BOUNDARY",
        title="Neutral Technical Architecture Title",
        authors=["John Smith Jr."],
        raw_text=(
            "Abstract\nWe evaluate a hardware design with IEEE 754 arithmetic.\n"
            f"1 Introduction\n{leak_phrase}\nJohn Smith Jr. evaluated feedback paths.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_01", include_title=False, strict=True)
    assert bp.audit_passed
    assert leak_phrase not in bp.blind_text
    assert "John Smith Jr." not in bp.blind_text
    assert "FP-754" in bp.blind_text
    assert "feedback" in bp.blind_text


def test_award_redaction_does_not_overmatch_normal_prose() -> None:
    raw = RawPaper(
        paper_id="SYN-SAFE",
        title="Statistical Bounds for Distributed Systems",
        raw_text=(
            "Abstract\nWe accept the standard posteriori bound and improve feedback latency.\n"
            "1 Introduction\nOur results use IEEE 754 floating-point units.\n"
        ),
    )
    bp = blind_paper(raw, "Paper_02", include_title=False, strict=True)
    assert bp.audit_passed
    assert "accept the standard posteriori bound" in bp.blind_text
    assert "feedback latency" in bp.blind_text


def test_interior_page_masks_textual_and_graphical_badges_while_preserving_figures(tmp_path: Path) -> None:
    import io

    buf_logo = io.BytesIO()
    Image.new("RGB", (64, 64), (10, 10, 10)).save(buf_logo, format="PNG")
    logo_bytes = buf_logo.getvalue()

    buf_corner = io.BytesIO()
    Image.new("RGB", (48, 48), (15, 15, 15)).save(buf_corner, format="PNG")
    corner_bytes = buf_corner.getvalue()

    pdf_path = tmp_path / "interior_badges.pdf"
    doc = pymupdf.open()

    # Page 0: no Figure 1 (only title/author + repeated venue logo -> Page 0 must be skipped)
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((80, 100), "Title Without Figures", fontsize=16)
    p0.insert_image(pymupdf.Rect(500, 80, 560, 140), stream=logo_bytes)

    # Page 1: interior page with 4 badge leaks + 1 legitimate Figure 2
    p1 = doc.new_page(width=600, height=800)
    # 1) Textual leaks inside interior body (below 9% top margin y=72)
    p1.insert_text((80, 120), "Accept (Poster) - Artifacts Available", fontsize=12)
    p1.insert_text((80, 150), "Code: https://github.com/alice/secret-repo arXiv:2501.12345v2", fontsize=11)
    # 2) Repeated Page 0 logo placed inside interior body
    p1.insert_image(pymupdf.Rect(470, 180, 530, 240), stream=logo_bytes)
    # 3) Vector badge next to "Artifact Evaluated" text
    p1.draw_rect(pymupdf.Rect(80, 260, 140, 310), fill=(0, 0, 0))
    p1.insert_text((148, 290), "Artifact Evaluated", fontsize=11)
    # 4) Uncaptioned corner icon just below top 9% mask (y=76..112 < 0.14*800)
    p1.insert_image(pymupdf.Rect(535, 76, 575, 112), stream=corner_bytes)
    # 5) Legitimate centered Figure 2 + year tick label "2024" inside diagram
    p1.draw_rect(pymupdf.Rect(160, 380, 440, 560), fill=(0.1, 0.1, 0.1))
    p1.insert_text((160, 580), "Figure 2: Pipeline comparison.", fontsize=11)
    p1.insert_text((280, 610), "2024", fontsize=11)

    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "m_badges", max_montages=1, dpi=110)
    assert len(montages) == 1
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    mh, mw = arr.shape
    sx, sy = mw / 600.0, mh / 800.0

    def _mean_box(x0: float, y0: float, x1: float, y1: float) -> float:
        return float(arr[int(y0 * sy) : int(y1 * sy), int(x0 * sx) : int(x1 * sx)].mean())

    # All 4 interior leaks masked white
    assert _mean_box(80, 108, 300, 126) > 245.0
    assert _mean_box(115, 138, 430, 156) > 245.0
    assert _mean_box(470, 180, 530, 240) > 245.0
    assert _mean_box(80, 260, 140, 310) > 245.0
    assert _mean_box(535, 76, 575, 112) > 245.0
    # Legitimate Figure 2 preserved dark & "2024" axis label not wiped
    assert _mean_box(180, 400, 420, 540) < 60.0
    assert float(arr[int(597 * sy) : int(613 * sy), int(278 * sx) : int(312 * sx)].min()) < 100.0


def test_page0_extracts_right_column_figure1_and_redacts_in_crop_text(tmp_path: Path) -> None:
    pdf_path = tmp_path / "page0_fig1.pdf"
    doc = pymupdf.open()
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((60, 28), "Published as a conference paper at ICLR 2025", fontsize=10)
    p0.insert_text((80, 80), "My Paper Title: Fast Neural Kernels", fontsize=15)
    p0.insert_text((80, 115), "Alice Zhang, Bob Smith — Stanford University", fontsize=10)
    p0.insert_text((80, 132), "alice@stanford.edu", fontsize=9)
    p0.insert_text((50, 175), "Abstract\nWe propose a fast kernel method.", fontsize=10)
    # Right-column Figure 1 + caption containing a secret URL
    p0.draw_rect(pymupdf.Rect(320, 175, 550, 315), fill=(0.08, 0.08, 0.08))
    p0.insert_text((320, 332), "Figure 1: Overview. https://github.com/alice/secret", fontsize=9)

    p1 = doc.new_page(width=600, height=800)
    p1.draw_rect(pymupdf.Rect(150, 250, 450, 550), fill=(0.15, 0.15, 0.15))

    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "m_p0", max_montages=1)
    assert len(montages) == 1
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    # 2 tiles horizontally (Page 0 Figure 1 crop + Page 1): left tile is Page 0 crop
    left_tile = arr[:, : arr.shape[1] // 2]
    # Dark Figure 1 diagram is present in left tile, while URL is white-masked
    assert float(left_tile.min()) < 50.0

    # Direct verification of _extract_page0_blind_figure crop content
    doc2 = pymupdf.open(pdf_path)
    pats = [p for p in (_author_pattern("Alice Zhang"),) if p is not None]
    crop_img = _extract_page0_blind_figure(doc2[0], dpi=110, author_pats=pats)
    doc2.close()
    assert crop_img is not None
    carr = np.asarray(crop_img.convert("L"))
    # Upper 70% of crop is the dark diagram; bottom-right caption URL is white-masked
    assert float(carr[int(carr.shape[0] * 0.15) : int(carr.shape[0] * 0.65), int(carr.shape[1] * 0.15) : int(carr.shape[1] * 0.85)].mean()) < 50.0
    assert float(carr[int(carr.shape[0] * 0.86) :, int(carr.shape[1] * 0.50) :].mean()) > 240.0


def test_page0_extracts_pre_abstract_teaser_and_table1(tmp_path: Path) -> None:
    import io

    buf = io.BytesIO()
    Image.new("RGB", (400, 140), (20, 20, 20)).save(buf, format="PNG")

    # 1. Pre-Abstract CVPR/NeurIPS Teaser
    teaser_pdf = tmp_path / "teaser.pdf"
    doc = pymupdf.open()
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((80, 85), "Teaser Paper Title", fontsize=15)
    p0.insert_text((80, 118), "Jane Doe, MIT  jane@mit.edu", fontsize=10)
    p0.insert_image(pymupdf.Rect(90, 155, 510, 305), stream=buf.getvalue())
    p0.insert_text((90, 322), "Figure 1: Visual teaser above abstract.", fontsize=10)
    p0.insert_text((60, 365), "Abstract\nTeaser papers place Figure 1 before Abstract.", fontsize=10)
    doc.save(teaser_pdf)
    doc.close()

    doc_t = pymupdf.open(teaser_pdf)
    teaser_img = _extract_page0_blind_figure(doc_t[0], dpi=110, author_pats=[])
    doc_t.close()
    assert teaser_img is not None
    tarr = np.asarray(teaser_img.convert("L"))
    assert float(tarr[int(tarr.shape[0] * 0.2) : int(tarr.shape[0] * 0.7), :].mean()) < 60.0

    # 2. Booktabs-style Table 1 on Page 0
    table_pdf = tmp_path / "table1.pdf"
    doc2 = pymupdf.open()
    pt = doc2.new_page(width=600, height=800)
    pt.insert_text((80, 85), "Paper With Table 1", fontsize=15)
    pt.insert_text((80, 118), "Jane Doe, MIT", fontsize=10)
    pt.insert_text((60, 165), "Abstract\nSummary.", fontsize=10)
    pt.insert_text((60, 215), "Table 1: Benchmark results.", fontsize=10)
    pt.draw_line((60, 228), (340, 228), width=1.2)
    pt.insert_text((65, 244), "Method    Score", fontsize=9)
    pt.draw_line((60, 252), (340, 252), width=0.8)
    pt.insert_text((65, 274), "Ours      94.1%", fontsize=9)
    pt.draw_line((60, 288), (340, 288), width=1.2)
    doc2.save(table_pdf)
    doc2.close()

    doc_tb = pymupdf.open(table_pdf)
    tb_img = _extract_page0_blind_figure(doc_tb[0], dpi=110, author_pats=[])
    doc_tb.close()
    assert tb_img is not None


def test_page0_fail_closed_guardrails_reject_unsafe_or_ambiguous_crops(tmp_path: Path) -> None:
    import io

    # 1. Figure touching top header banner (y < 0.08*h = 64) -> must skip Page 0
    p_banner = tmp_path / "fail_banner.pdf"
    d1 = pymupdf.open()
    p0 = d1.new_page(width=600, height=800)
    p0.draw_rect(pymupdf.Rect(100, 40, 500, 220), fill=(0.1, 0.1, 0.1))
    p0.insert_text((100, 236), "Figure 1: Overlaps top banner.", fontsize=10)
    d1.save(p_banner)
    d1.close()
    assert render_blind_page_montages(p_banner, tmp_path / "out1") == []

    # 2. Figure touching bottom-left copyright area (y > 0.65*h = 520 near copyright block) -> must skip
    p_copy = tmp_path / "fail_copyright.pdf"
    d2 = pymupdf.open()
    p0 = d2.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author, MIT", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nText.", fontsize=10)
    p0.draw_rect(pymupdf.Rect(55, 520, 280, 640), fill=(0.1, 0.1, 0.1))
    p0.insert_text((55, 655), "Figure 1: Too close to copyright.", fontsize=10)
    p0.insert_text((55, 680), "Permission to make digital or hard copies\n© 2025 ACM.", fontsize=9)
    d2.save(p_copy)
    d2.close()
    assert render_blind_page_montages(p_copy, tmp_path / "out2") == []

    # 3. Small isolated icon (e.g., ACM Artifact Badge 60x50) -> must skip
    buf_icon = io.BytesIO()
    Image.new("RGB", (60, 50), (0, 0, 0)).save(buf_icon, format="PNG")
    p_icon = tmp_path / "fail_icon.pdf"
    d3 = pymupdf.open()
    p0 = d3.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nText.", fontsize=10)
    p0.insert_image(pymupdf.Rect(200, 260, 260, 310), stream=buf_icon.getvalue())
    p0.insert_text((180, 325), "Figure 1: Tiny icon.", fontsize=10)
    d3.save(p_icon)
    d3.close()
    assert render_blind_page_montages(p_icon, tmp_path / "out3") == []

    # 4. Prose contamination between figure parts (ambiguous boundary) -> must skip
    p_prose = tmp_path / "fail_prose.pdf"
    d4 = pymupdf.open()
    p0 = d4.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nShort abstract.", fontsize=10)
    p0.draw_rect(pymupdf.Rect(80, 210, 500, 310), fill=(0.1, 0.1, 0.1))
    p0.insert_text(
        (80, 325),
        "1 Introduction " + "This is a long body prose paragraph embedded in the gap. " * 6,
        fontsize=9,
    )
    p0.insert_text((80, 390), "Figure 1: Ambiguous gap.", fontsize=10)
    d4.save(p_prose)
    d4.close()
    assert render_blind_page_montages(p_prose, tmp_path / "out4") == []

    # 5. Bottom affiliation footnote without '@' (y > 0.78*h) near Figure 1 -> must skip
    p_foot = tmp_path / "fail_bottom_affil.pdf"
    d5 = pymupdf.open()
    p0 = d5.new_page(width=600, height=800)
    p0.insert_text((60, 90), "Title\nAlice Author", fontsize=12)
    p0.insert_text((60, 150), "Abstract\nShort abstract.", fontsize=10)
    p0.draw_rect(pymupdf.Rect(60, 520, 300, 625), fill=(0.1, 0.1, 0.1))
    p0.insert_text((60, 640), "Figure 1: Bottom figure.", fontsize=10)
    p0.insert_text((60, 665), "1 Stanford University, 2 MIT", fontsize=9)
    d5.save(p_foot)
    d5.close()
    assert render_blind_page_montages(p_foot, tmp_path / "out5") == []


def test_multiline_title_without_metadata_does_not_mask_interior_diagram_labels(tmp_path: Path) -> None:
    pdf_path = tmp_path / "multiline_title.pdf"
    doc = pymupdf.open()
    # Empty metadata title + 2-line large title whose 2nd line has capitalized non-skip words
    p0 = doc.new_page(width=600, height=800)
    p0.insert_text((80, 90), "Adaptive Routing for", fontsize=18)
    p0.insert_text((80, 115), "Token Pruning", fontsize=18)
    p0.insert_text((80, 145), "Alice Zhang", fontsize=10)
    p0.insert_text((60, 190), "Abstract\nWe study routing.", fontsize=10)

    p1 = doc.new_page(width=600, height=800)
    p1.draw_rect(pymupdf.Rect(150, 220, 450, 420), fill=(0.95, 0.95, 0.95), color=(0, 0, 0))
    p1.insert_text((240, 320), "Token Pruning", fontsize=14, color=(0, 0, 0))
    p1.insert_text((240, 355), "Alice Zhang", fontsize=14, color=(0, 0, 0))
    doc.save(pdf_path)
    doc.close()

    montages = render_blind_page_montages(pdf_path, tmp_path / "m_ml", max_montages=1, dpi=110)
    assert len(montages) == 1
    arr = np.asarray(Image.open(montages[0]).convert("L"))
    mh, mw = arr.shape
    sx, sy = mw / 600.0, mh / 800.0
    # "Token Pruning" (2nd title line) MUST remain visible (dark ink), while "Alice Zhang" is masked white
    assert float(arr[int(306 * sy) : int(325 * sy), int(238 * sx) : int(340 * sx)].min()) < 100.0
    assert float(arr[int(341 * sy) : int(360 * sy), int(238 * sx) : int(330 * sx)].mean()) > 235.0
