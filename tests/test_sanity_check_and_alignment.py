"""Tests for pre-flight model gate, strict Stage B/C validation, peer alignment, and runtime sanity check."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from p_accept import cli, presets
from p_accept.blind import RawPaper
from p_accept.cli import main
from p_accept.dossier import TechnicalDossier
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.evaluators.subagent import submit_subagent_results
from p_accept.fetchers import load_local_pdf_dir
from p_accept.oral import oral_references
from p_accept.pdf_report import build_report_html, render_report_pdf
from p_accept.protocol import audit_reference_pool, validate_protocol_args
from p_accept.ranking import run_comparative_ranking
from p_accept.sanity import (
    build_peer_entries_from_stage,
    classify_evaluator_model,
    compute_peer_alignment,
    enrich_peer_tiers_from_presets,
    evaluate_peer_sanity_check,
    normalize_peer_tier,
    validate_model_gate,
)


def _make_pdf(path: Path, text: str, n_pages: int = 6) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i + 1}\n{text} detail_{i}")
    doc.save(str(path))
    doc.close()
    return path


def _make_10_peer_pool(root: Path, *, with_oral_markers: bool = True) -> tuple[Path, Path, dict[str, dict]]:
    root.mkdir(parents=True, exist_ok=True)
    cand_pdf = _make_pdf(
        root / "cand.pdf",
        "Abstract\nCAND_TOK neural sparse attention quantization kernel latency throughput scaling.\n\n"
        "1 Introduction\nCAND_TOK benchmarks and theoretical proof.",
        n_pages=6,
    )
    topics = [
        "kv cache eviction compression transformer inference",
        "fp8 systolic array quantization matrix multiplication",
        "speculative decoding draft verification language models",
        "mixture of experts routing communication overhead",
        "flashattention tiled softmax kernel scheduling",
        "int4 weight quantization calibration perplexity",
        "structured sparsity pruning transformer layers",
        "memory controller prefetching dram scheduling",
        "lora adapter serving multi tenant batching",
        "paged attention memory fragmentation serving",
    ]
    refs_dir = root / "refs"
    refs_dir.mkdir(exist_ok=True)
    prov: dict[str, dict] = {}
    for i, top in enumerate(topics):
        tier = ("oral" if i < 2 else "poster") if with_oral_markers else "poster"
        marker = "ORAL_MARKER_TOK" if tier == "oral" else "POSTER_MARKER_TOK"
        fname = f"peer_{i:02d}.pdf"
        _make_pdf(
            refs_dir / fname,
            f"Abstract\n{marker} neural sparse attention quantization {top}.\n\n1 Introduction\n{marker} evaluation.",
            n_pages=6,
        )
        prov[fname] = {
            "paper_id": f"peer_{i:02d}",
            "title": f"Peer Paper {i:02d}: {top}",
            "tier": tier,
            "provenance": "official_proceedings",
        }
    (refs_dir / "peer_provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    return cand_pdf, refs_dir, prov


class _ScriptedSanityEvaluator(BaseOfflineEvaluator):
    """Real BaseOfflineEvaluator subclass exercising Stage A, Stage B, and Stage C end-to-end."""

    supports_vision = False

    def __init__(self, provider: str, model: str, *, invert_tiers: bool = False) -> None:
        self.provider = provider
        self.model = model
        self.invert_tiers = invert_tiers
        self.stage_c_calls = 0

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs) -> EvalResponse:
        if "Forensic Technical Audit" in system_prompt or "Forensic Technical Audit" in user_prompt:
            if "CAND_TOK" in user_prompt:
                tag = "CAND_TAG"
            elif "ORAL_MARKER_TOK" in user_prompt:
                tag = "ORAL_TAG"
            else:
                tag = "POSTER_TAG"
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "research_area": f"ML Systems ({tag})",
                    "novelty_and_delta_audit": f"Novelty {tag}",
                    "methodology_and_soundness_audit": "Rigorous",
                    "full_evaluation_and_visual_audit": "Benchmarks",
                    "writing_and_presentation_audit": "Clear",
                    "fatal_flaw_severity": "none",
                    "fatal_flaw_reason": "No fatal flaws",
                    "champion_strength": "solid",
                    "champion_reason": "Strong contribution",
                    "key_strengths": ["Fast kernel"],
                    "key_weaknesses_and_gaps": ["Minor ablation"],
                },
            )

        if "Advocate + Skeptic head-to-head comparison" in user_prompt:
            self.stage_c_calls += 1
            cand_in_a = "CAND_TOK" in user_prompt.split("[Paper_B]", 1)[0]
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "advocate_A": "Strong A",
                    "advocate_B": "Strong B",
                    "skeptic_A": "None",
                    "skeptic_B": "None",
                    "winner": "A" if cand_in_a else "B",
                    "margin_A_minus_B": 1 if cand_in_a else -1,
                    "verdict_reason": "Candidate narrowly stronger",
                },
            )

        import re

        blocks = re.findall(r"### \[(Paper_\d+)\](.*?)(?=### \[Paper_|\Z)", user_prompt, flags=re.S)
        orals: list[str] = []
        cands: list[str] = []
        posters: list[str] = []
        for aid, body in blocks:
            if "ORAL_TAG" in body:
                orals.append(aid)
            elif "CAND_TAG" in body:
                cands.append(aid)
            else:
                posters.append(aid)
        if self.invert_tiers:
            ranked = posters + cands + orals
        else:
            ranked = orals + cands + posters
        if "OVERALL MERIT" in user_prompt:
            scores = {aid: round(9.0 - 0.4 * i, 2) for i, aid in enumerate(ranked)}
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "ranking": ranked,
                    "relative_scores": scores,
                    "brief_rationales": {aid: "Ranked in cohort" for aid in ranked},
                },
            )
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text="{}",
            parsed={"ranking": ranked},
        )


def _add_off_topic_peers(refs: Path, prefix: str, count: int) -> None:
    for i in range(count):
        with pymupdf.open() as doc:
            for page in range(6):
                doc.new_page().insert_text((72, 110), f"Orchid{i} habitat cultivation pollination botany plot{page}")
            doc.save(refs / f"{prefix}{i}.pdf")


@pytest.mark.parametrize("prefix, extra", [("a", 4), ("z", 4), ("z", 5), ("z", 6)])
def test_stage1_receipt_only_audits_selected_peers(tmp_path, monkeypatch, prefix, extra):
    """Spare PDFs must not change the selected topics, their scores or the relevance gate."""
    draft, refs, provenance = _make_10_peer_pool(tmp_path)
    expected = audit_reference_pool(
        cli._load_candidate(draft), load_local_pdf_dir(refs), peer_provenance=provenance
    )
    _add_off_topic_peers(refs, prefix, extra)
    monkeypatch.setattr(cli, "suggest_same_field_papers", lambda *args, **kwargs: [])
    monkeypatch.setattr(cli, "create_evaluator", lambda spec: _ScriptedSanityEvaluator("test", "offline"))
    out = tmp_path / "report.json"
    rc = main([
        "evaluate", "--candidate", str(draft), "--refs-dir", str(refs),
        "--venue", "ICLR", "--year", "2026", "--model", "codex:gpt-6.2-sol",
        "--no-cache", "--no-pdf", "--out", str(out),
    ])
    assert rc == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    receipt = report["protocol_audit"]
    assert receipt["compliant"] and receipt["k_refs"] == 10
    assert {r["paper_id"] for r in receipt["references"]} == set(report["ranking"]["ref_ordered_keys"])
    assert {r["sha256_short"]: r["topic_similarity"] for r in receipt["references"]} == {
        a.sha256_short: a.topic_similarity for a in expected.peer_audits
    }
    assert receipt["mean_topic_similarity"] == expected.mean_topic_similarity
    assert receipt["min_topic_similarity"] == expected.min_topic_similarity
    assert receipt["provenance_counts"] == {"official_proceedings": 10}


def test_stage1_rejects_unrelated_peers_in_final_pool(tmp_path, monkeypatch, capsys):
    draft, refs, _ = _make_10_peer_pool(tmp_path)
    for i in range(5):
        (refs / f"peer_{i:02d}.pdf").unlink()
    _add_off_topic_peers(refs, "z", 8)
    monkeypatch.setattr(cli, "suggest_same_field_papers", lambda *args, **kwargs: [])
    rc = main([
        "evaluate", "--candidate", str(draft), "--refs-dir", str(refs),
        "--venue", "ICLR", "--year", "2026", "--model", "host:subagent",
        "--subagent-dir", str(tmp_path / "tasks"), "--checkpoint", str(tmp_path / "cache.jsonl"),
    ])
    assert rc == 2
    assert "5/10 peers below" in capsys.readouterr().err
    assert not (tmp_path / "tasks").exists()


def test_stage1_refills_after_self_matches_duplicates_and_short_pdfs(tmp_path):
    draft, refs, _ = _make_10_peer_pool(tmp_path)
    for i in range(6):
        (refs / f"copy_{i}.pdf").write_bytes(draft.read_bytes())
    (refs / "dup.pdf").write_bytes((refs / "peer_00.pdf").read_bytes())
    _make_pdf(refs / "short.pdf", "CAND_TOK neural sparse attention quantization", n_pages=2)
    pool = cli._load_stage1_pool(
        cli._load_candidate(draft), refs, venue="ICLR", k=10,
        ref_selection="topic_matched", seed=42, auto_fetched=False,
    )
    assert not pool.low_relevance
    assert len(pool.valid_refs) == len(pool.peer_audits) == 10
    assert len({p.sha256_short for p in pool.peer_audits}) == 10
    assert all(p.pages == 6 and not p.paper_id.startswith("copy_") for p in pool.peer_audits)


def test_stage1_replaces_self_match_detected_only_in_final_audit(tmp_path, monkeypatch):
    # Refitting TF-IDF on 10 rather than 15 peers moves this revision across
    # the existing 0.96 self-match cutoff. Keep a spare for that second check.
    shared = "attention " * 14
    draft = RawPaper("draft", "", shared + "draft")
    revision = RawPaper("revision", "", shared + "revision")
    refs = [revision] + [
        RawPaper(f"peer{i}", "", f"attention model compression embedding technique variant{i}")
        for i in range(14)
    ]
    assert not audit_reference_pool(draft, refs).rejected_self_matches
    assert audit_reference_pool(draft, refs[:10]).rejected_self_matches
    monkeypatch.setattr(cli, "iter_local_pdfs", lambda *args, **kwargs: iter(refs))
    pool = cli._load_stage1_pool(
        draft, tmp_path, venue="ICLR", k=10, ref_selection="topic_matched", seed=42, auto_fetched=False,
    )
    assert len(pool.valid_refs) == 10 and revision not in pool.valid_refs
    assert pool == audit_reference_pool(draft, pool.valid_refs)


def test_stage1_preserves_auto_source_priority(tmp_path):
    draft, refs, _ = _make_10_peer_pool(tmp_path)
    _make_pdf(refs / "local.pdf", "CAND_TOK neural sparse attention quantization benchmarks and proof.")

    def selected(auto_fetched):
        pool = cli._load_stage1_pool(
            cli._load_candidate(draft), refs, venue="DAC", k=10,
            ref_selection="topic_matched", seed=42, auto_fetched=auto_fetched,
        )
        return {r.paper_id for r in pool.valid_refs}

    assert "local" in selected(False)
    assert "local" not in selected(True)


@pytest.mark.parametrize("total", [11, 16])
def test_stage1_ties_are_independent_of_filenames(tmp_path, total):
    """Exercise both the large-directory shortlist and the final K cutoff."""
    candidate = RawPaper("draft", "", "transformer attention quantization throughput")
    for i in range(total):
        with pymupdf.open() as doc:
            doc.new_page().insert_text((72, 110), "Transformer attention research")
            for page in range(5):
                doc.new_page().insert_text((72, 110), f"Study{i} attention evaluation benchmark result{page}")
            doc.save(tmp_path / f"paper_{i:02d}.pdf")

    def selected_hashes():
        pool = cli._load_stage1_pool(
            candidate, tmp_path, venue="ICLR", k=10,
            ref_selection="topic_matched", seed=42, auto_fetched=False,
        )
        assert len(pool.valid_refs) == 10 and not pool.low_relevance
        return [p.sha256_short for p in pool.peer_audits]

    original = selected_hashes()
    for i in range(total):
        (tmp_path / f"paper_{i:02d}.pdf").rename(tmp_path / f"attention_{total - i:02d}.pdf")
    assert selected_hashes() == original


def test_model_capability_classifier_and_decorated_bypasses() -> None:
    weak_specs = [
        "openai:gpt-4o-mini",
        "openai:gpt-4.1-nano",
        "gemini:gemini-2.5-flash",
        "openrouter:google/gemini-2.0-flash-lite-001",
        "openrouter:openai/gpt-4o-mini:auto",
        "host:gpt-4o-mini:default",
        "openai:gpt-4o-mini@latest",
        "openrouter:deepseek/deepseek-r1-distill-qwen-32b",
        "anthropic:claude-3-5-haiku",
        "ollama:qwen2.5:7b",
        "ollama:llama3.1:8b",
        "ollama:mistral:14b",
        "host:gemini-4-flash",
    ]
    for spec in weak_specs:
        info = classify_evaluator_model(spec)
        assert info["tier"] == "weak", spec
        assert info["blocked"] is True, spec
        assert validate_model_gate([spec]), spec

    frontier_specs = [
        "codex:gpt-6.3-astra",
        "codex:gpt-6.2-sol",
        "gemini:gemini-2.5-pro",
        "openai:gpt-4.1",
        "host:gemini-4-hydrogen",
        "deepseek:deepseek-r1",
    ]
    for spec in frontier_specs:
        info = classify_evaluator_model(spec)
        assert info["tier"] == "frontier", spec
        assert info["blocked"] is False, spec
        assert validate_model_gate([spec]) == [], spec

    unverified_specs = [
        "host:subagent",
        "claude:default",
        "openai:gpt-4o",
        "deepseek:deepseek-chat",
        "ollama:qwen3-30b-a3b",
        "ollama:llama3.2",
        "ollama:qwen2.5:32b",
    ]
    for spec in unverified_specs:
        info = classify_evaluator_model(spec)
        assert info["tier"] == "unverified", spec
        assert info["blocked"] is False, spec


def test_empty_and_malformed_stage_b_c_responses_are_rejected(tmp_path: Path) -> None:
    cand = TechnicalDossier("CAND", "mock", {"research_area": "AI"})
    refs = [TechnicalDossier(f"peer_{i:02d}", "mock", {"research_area": "AI"}) for i in range(10)]

    class _EmptyEval(BaseOfflineEvaluator):
        provider = "mock"
        model = "empty"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            return EvalResponse(model="empty", provider="mock", raw_text="{}", parsed={})

    for indep in (True, False):
        with pytest.raises(ValueError):
            run_comparative_ranking(
                cand, refs, _EmptyEval(), n_permutations=3, seed=42, prompt_version="v3_full_veto", independent_dims=indep
            )

    # Host-subagent submission must also reject empty/incomplete Stage B and invalid Stage C atomically
    ckpt = tmp_path / "ckpt.jsonl"
    tasks_file = tmp_path / "tasks.json"
    resp_file = tmp_path / "responses.json"
    tasks_file.write_text(
        json.dumps(
            {
                "checkpoint_path": str(ckpt),
                "tasks": [
                    {
                        "task_id": "t01",
                        "cache_key": "ck_b",
                        "stage": "stage_b",
                        "result_field": "parsed",
                        "record_template": {"dim": "overall", "expected_ids": ["Paper_01", "Paper_02", "Paper_03"]},
                    },
                    {
                        "task_id": "t02",
                        "cache_key": "ck_c",
                        "stage": "stage_c",
                        "result_field": "parsed",
                        "record_template": {},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    resp_file.write_text(json.dumps({"ck_b": {}, "ck_c": {"winner": "A", "margin_A_minus_B": 2}}), encoding="utf-8")
    with pytest.raises(ValueError):
        submit_subagent_results(tasks_file, resp_file)
    assert not ckpt.exists()


def test_override_scope_isolation_and_weak_model_gate(tmp_path: Path, monkeypatch, capsys) -> None:
    import p_accept.cli as cli_mod

    cand_pdf, refs_dir, _ = _make_10_peer_pool(tmp_path)
    ns = SimpleNamespace(
        k=10, permutations=3, ref_selection="topic_matched",
        no_vision=False, no_pairwise=False, no_swap_pairwise=False, joint_dims=False,
        model="openai:gpt-4o-mini", ensemble_model=None,
    )
    assert any("gpt-4o-mini" in d for d in validate_protocol_args(ns))

    # 1. --allow-nonstandard-protocol MUST NOT bypass --model weak-model gate
    rc1 = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026",
        "--model", "openai:gpt-4o-mini",
        "--allow-nonstandard-protocol", "User approved 8 peers",
    ])
    assert rc1 == 2
    assert "gpt-4o-mini" in capsys.readouterr().err

    # 2. --allow-weak-model MUST NOT bypass --k 5 protocol guard
    rc2 = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026",
        "--k", "5", "--allow-weak-model", "Fast check",
    ])
    assert rc2 == 2
    assert "--k 5 < 10" in capsys.readouterr().err

    # 3. Auto-resolved weak model is also blocked before inference
    monkeypatch.setattr(
        cli_mod,
        "resolve_evaluator_spec",
        lambda spec=None: ("ollama:qwen2.5:7b", "running local Ollama server detected"),
    )
    rc3 = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026", "--model", "auto",
    ])
    assert rc3 == 2
    assert "qwen2.5:7b" in capsys.readouterr().err

    # 4. Supplying BOTH flags preserves BOTH reasons in receipt
    monkeypatch.setattr(
        cli_mod,
        "create_evaluator",
        lambda spec: _ScriptedSanityEvaluator("openai", "gpt-4o-mini", invert_tiers=False),
    )
    out_both = tmp_path / "both.pdf"
    rc4 = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026", "--k", "5", "--no-oral", "--no-pdf", "--no-cache",
        "--model", "openai:gpt-4o-mini",
        "--allow-nonstandard-protocol", "Quick 5-peer run",
        "--allow-weak-model", "Mini smoke test",
        "--out", str(out_both),
    ])
    assert rc4 == 0
    receipt = json.loads(out_both.with_suffix(".json").read_text(encoding="utf-8"))["protocol_audit"]
    assert receipt["compliant"] is False
    assert receipt["protocol_override_reason"] == "Quick 5-peer run"
    assert receipt["weak_model_override_reason"] == "Mini smoke test"
    assert "Quick 5-peer run" in receipt["override_reason"]
    assert "Mini smoke test" in receipt["override_reason"]


def test_peer_alignment_math_exact_permutation_and_exact_year_enrichment(tmp_path: Path) -> None:
    assert normalize_peer_tier("Accept (Oral)") == "oral"
    assert normalize_peer_tier("Accept (Poster)") == "poster"
    assert normalize_peer_tier("Temporal Dynamics") is None  # no substring false positive on 'oral'
    assert normalize_peer_tier("Best Paper Nominee") == "award"

    # Ties, duplicate IDs, NaN robustness, and exact multiset-orbit permutation p-values
    peers_tied = [
        {"paper_id": "o1", "tier": "oral", "blind_score": 2.0, "blind_rank": 1.0},
        {"paper_id": "o1", "tier": "oral", "blind_score": -99.0, "blind_rank": 10.0},  # duplicate ID ignored
        {"paper_id": "o2", "tier": "oral", "blind_score": 0.0, "blind_rank": 3.0},
        {"paper_id": "p1", "tier": "poster", "blind_score": 0.0, "blind_rank": 3.0},
        {"paper_id": "p2", "tier": "poster", "blind_score": -1.0, "blind_rank": 5.0},
        {"paper_id": "p3", "tier": "poster", "blind_score": -2.0, "blind_rank": 6.0},
        {"paper_id": "p4", "tier": "poster", "blind_score": float("nan"), "blind_rank": 7.0},  # NaN excluded safely
    ]
    al = compute_peer_alignment(peers_tied)
    assert al["available"] is True
    assert al["exact_permutation"] is True
    assert al["n_permutations_evaluated"] == math.comb(5, 2)
    assert al["n_pairs"] == 6  # 2 orals x 3 finite posters
    assert al["tied_pairs"] == 1
    assert al["concordant_pairs"] == 5
    assert al["concordance"] == pytest.approx((5 + 0.5) / 6, abs=1e-4)
    assert al["p_value_upper"] == pytest.approx(0.20, abs=1e-4)

    # Positive significance -> POSITIVE_ALIGNMENT; inversion -> INVERSION_DETECTED; small unpowered -> INCONCLUSIVE
    sc_pos = evaluate_peer_sanity_check(
        compute_peer_alignment(
            [{"paper_id": f"o{i}", "tier": "oral", "blind_score": 10.0 - i} for i in range(3)]
            + [{"paper_id": f"p{i}", "tier": "poster", "blind_score": 5.0 - i} for i in range(7)]
        )
    )
    assert sc_pos["status"] == "pass" and sc_pos["verdict"] == "POSITIVE_ALIGNMENT" and sc_pos["verified"] is True

    sc_inv = evaluate_peer_sanity_check(
        compute_peer_alignment(
            [{"paper_id": f"o{i}", "tier": "oral", "blind_score": -10.0 + i} for i in range(2)]
            + [{"paper_id": f"p{i}", "tier": "poster", "blind_score": 5.0 - i} for i in range(8)]
        )
    )
    assert sc_inv["status"] == "fail" and sc_inv["verdict"] == "INVERSION_DETECTED" and sc_inv["blocked"] is True

    sc_inc = evaluate_peer_sanity_check(al, alpha=0.05)
    assert sc_inc["verdict"] == "INCONCLUSIVE" and sc_inc["blocked"] is False

    # Exact-year matching requirement in enrich_peer_tiers_from_presets: ICLR 2023 must NOT match ICLR 2025
    preset_iclr = presets.resolve_preset("ICLR", ref_year=2025)
    sample_oral = next(p for p in presets.load_preset_papers(preset_iclr) if p.get("tier") == "oral")
    pa_wrong_yr = SimpleNamespace(paper_id="x1", title=sample_oral["title"], tier=None, award_name=None)
    assert enrich_peer_tiers_from_presets([pa_wrong_yr], "ICLR", ref_year=2023) == 0
    assert pa_wrong_yr.tier is None
    assert enrich_peer_tiers_from_presets([pa_wrong_yr], "ICLR", ref_year=2025) == 1
    assert pa_wrong_yr.tier == "oral"

    # build_peer_entries_from_stage uses uniform -ref_mean_ranks_overall scale
    rk = SimpleNamespace(
        ref_mean_ranks_overall={"a": 2.0, "b": 4.0},
        ref_ordered_keys=["a", "b"],
    )
    entries = build_peer_entries_from_stage(
        [{"paper_id": "a", "tier": "oral"}, {"paper_id": "b", "tier": "poster"}],
        None,
        rk,
    )
    assert entries[0]["blind_score"] == -2.0 and entries[1]["blind_score"] == -4.0

    # Insufficient tiers returns UNIDENTIFIABLE, passed=None, verified=False
    sc_insuff = evaluate_peer_sanity_check(compute_peer_alignment([{"paper_id": "p0", "tier": "poster", "blind_score": 1.0}]))
    assert sc_insuff["status"] == "insufficient_tiers"
    assert sc_insuff["verdict"] == "UNIDENTIFIABLE"
    assert sc_insuff["passed"] is None
    assert sc_insuff["verified"] is False


def test_real_pipeline_pre_stage_c_gate_ensemble_audit_and_pdf_text(tmp_path: Path, monkeypatch) -> None:
    import p_accept.cli as cli_mod

    cand_pdf, refs_dir, _ = _make_10_peer_pool(tmp_path, with_oral_markers=True)

    # 1. Runtime sanity failure aborts BEFORE Stage C runs (0 Stage C calls!)
    bad_eval = _ScriptedSanityEvaluator("host-subagent", "subagent", invert_tiers=True)
    monkeypatch.setattr(cli_mod, "resolve_evaluator_spec", lambda spec=None: ("host:subagent", "host fallback"))
    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec: bad_eval)
    rc_fail = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026", "--no-oral", "--no-pdf", "--no-cache",
        "--workers", "1", "--out", str(tmp_path / "fail.pdf"),
    ])
    assert rc_fail == 2
    assert bad_eval.stage_c_calls == 0  # Caught immediately after Stage B!

    # 2. Overridden FAIL renders explicit failure & override banners in Markdown, HTML, and Matplotlib PDFs (en & zh)
    bad_eval_ov = _ScriptedSanityEvaluator("host-subagent", "subagent", invert_tiers=True)
    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec: bad_eval_ov)
    out_ov = tmp_path / "ov.pdf"
    rc_ov = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026", "--no-oral", "--no-pdf", "--no-cache",
        "--allow-weak-model", "Inspect inverted ranking",
        "--workers", "1", "--out", str(out_ov),
    ])
    assert rc_ov == 0
    payload_ov = json.loads(out_ov.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload_ov["protocol_audit"]["compliant"] is False
    assert payload_ov["sanity_check"]["status"] == "fail"
    assert "Sanity Check FAILED (Overridden):" in build_report_html(payload_ov, lang="en")
    assert "分辨力门禁未通过（已覆盖）：" in build_report_html(payload_ov, lang="zh")

    pdf_en = tmp_path / "mpl_en.pdf"
    pdf_zh = tmp_path / "mpl_zh.pdf"
    assert render_report_pdf(payload_ov, pdf_en, engine="matplotlib", lang="en") == "matplotlib"
    assert render_report_pdf(payload_ov, pdf_zh, engine="matplotlib", lang="zh") == "matplotlib"
    with pymupdf.open(str(pdf_en)) as doc_en:
        txt_en = "\n".join(pg.get_text() for pg in doc_en)
    with pymupdf.open(str(pdf_zh)) as doc_zh:
        txt_zh = "\n".join(pg.get_text() for pg in doc_zh)
    assert "Peer Alignment: 0% (D=-1.00) [FAIL]" in txt_en
    assert "Weak-model override: Inspect inverted ranking" in txt_en
    assert "[FAIL]" in txt_zh

    # 3. Ensemble member failure cannot be hidden by a stronger partner
    good_eval = _ScriptedSanityEvaluator("codex-cli", "gpt-6.2-sol", invert_tiers=False)
    bad_partner = _ScriptedSanityEvaluator("codex-cli", "gpt-6.3-astra", invert_tiers=True)
    reg = {"codex:gpt-6.2-sol": good_eval, "codex:gpt-6.3-astra": bad_partner}
    monkeypatch.setattr(cli_mod, "resolve_evaluator_spec", lambda spec=None: (spec, "explicit"))
    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec: reg[spec])
    rc_ens = main([
        "evaluate", "--candidate", str(cand_pdf), "--refs-dir", str(refs_dir),
        "--venue", "ICLR", "--year", "2026", "--no-oral", "--no-pdf", "--no-cache",
        "--model", "codex:gpt-6.2-sol", "--ensemble-model", "codex:gpt-6.3-astra",
        "--workers", "1", "--out", str(tmp_path / "ens.pdf"),
    ])
    assert rc_ens == 2

    # 4. Opaque host:subagent with single-tier pool (no contrast) discloses UNVERIFIED in MD & HTML
    cand_single, refs_single, _ = _make_10_peer_pool(tmp_path / "single", with_oral_markers=False)
    good_single = _ScriptedSanityEvaluator("host-subagent", "subagent", invert_tiers=False)
    monkeypatch.setattr(cli_mod, "resolve_evaluator_spec", lambda spec=None: ("host:subagent", "host fallback"))
    monkeypatch.setattr(cli_mod, "create_evaluator", lambda spec: good_single)
    out_single = tmp_path / "single_out.pdf"
    rc_single = main([
        "evaluate", "--candidate", str(cand_single), "--refs-dir", str(refs_single),
        "--venue", "ICLR", "--year", "2026", "--no-oral", "--no-pdf", "--no-cache",
        "--workers", "1", "--out", str(out_single),
    ])
    assert rc_single == 0
    payload_s = json.loads(out_single.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload_s["sanity_check"]["status"] == "insufficient_tiers"
    assert payload_s["sanity_check"]["passed"] is None
    assert "INSUFFICIENT_TIERS" in out_single.with_suffix(".md").read_text(encoding="utf-8")
    assert "Unverified" in build_report_html(payload_s, lang="en")


def test_oral_local_refs_without_provenance_matches_awards_cleanly(tmp_path: Path) -> None:
    preset_isca = presets.resolve_preset("ISCA", ref_year=2025)
    assert preset_isca is not None
    awards = [p for p in presets.load_preset_papers(preset_isca) if p.get("tier") == "award"]
    assert awards
    aw_title = awards[0]["title"]

    oral_dir = tmp_path / "local_oral"
    oral_dir.mkdir()
    for fname, title_txt, body_txt in (
        ("award_paper.pdf", aw_title, "Hardware cache prefetching accelerator latency bandwidth analysis."),
        ("reg_paper.pdf", "Regular Cache Design", "Hardware cache prefetching latency and bandwidth evaluation."),
    ):
        doc = pymupdf.open()
        doc.set_metadata({"title": title_txt})
        for pg_i in range(6):
            pg = doc.new_page()
            if pg_i == 0:
                pg.insert_text((72, 72), f"{title_txt}\n\nAbstract\n{body_txt}\n\n1 Introduction\n{body_txt}")
            else:
                pg.insert_text((72, 72), f"Section {pg_i + 1}\nUnique page {pg_i + 1} content on {body_txt}")
        doc.save(str(oral_dir / fname))
        doc.close()

    cand = RawPaper(
        "cand",
        "Cache Accelerator",
        "Hardware cache prefetching accelerator latency.",
        abstract="Hardware cache prefetching accelerator latency.",
    )
    pool, _ = oral_references(cand, [], "ISCA", 2025, directory=oral_dir, fetch=False, k=2, award_quota=1)
    assert len(pool.valid_refs) == 2
    by_id = {r.paper_id: r for r in pool.valid_refs}
    assert by_id["award_paper"].label == "award"
    assert by_id["reg_paper"].metadata.get("tier_unverified") is True
