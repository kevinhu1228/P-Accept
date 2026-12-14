"""Tests for offline backend auto-discovery and zero-leak host-subagent task bridging."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from p_accept.cli import main
from p_accept.evaluators import EXIT_SUBAGENT_PENDING, create_evaluator, resolve_evaluator_spec
from p_accept.evaluators.subagent import HostSubagentOfflineEvaluator


def _make_pdf(path: Path, text: str, n_pages: int = 6) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        pg = doc.new_page()
        pg.insert_text((72, 72), f"Page {i + 1} section {i + 1}\n{text} detail_{i}")
    doc.save(str(path))
    doc.close()
    return path


def test_resolve_evaluator_spec_priority_and_host_fallback(tmp_path: Path) -> None:
    # Explicit specs
    assert resolve_evaluator_spec("codex:gpt-6.3-astra")[0] == "codex:gpt-6.3-astra"
    assert resolve_evaluator_spec("host")[0] == "host:subagent"
    assert resolve_evaluator_spec("host:auto")[0] == "host:subagent"
    assert resolve_evaluator_spec("host:gemini-4-hydrogen")[0] == "host:gemini-4-hydrogen"

    # 1. Authenticated codex CLI wins over API keys / claude / ollama
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={"GEMINI_API_KEY": "gkey", "OPENAI_API_KEY": "okey"},
        which_fn=lambda cmd: f"/usr/bin/{cmd}" if cmd in ("codex", "claude") else None,
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=0),
        ollama_probe_fn=lambda: "llama3.3:70b",
        home=tmp_path,
    )
    assert spec == "codex:gpt-6.2-sol"
    assert "Codex CLI" in reason

    # 2. Unauthenticated codex CLI skips cleanly to API keys (GEMINI -> OPENAI -> OPENROUTER -> DEEPSEEK)
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={"GEMINI_API_KEY": "gkey", "OPENAI_API_KEY": "okey"},
        which_fn=lambda cmd: "/usr/bin/codex" if cmd == "codex" else None,
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=1),
        ollama_probe_fn=lambda: None,
        home=tmp_path,
    )
    assert spec == "gemini:gemini-2.5-pro"
    assert "GEMINI_API_KEY" in reason

    spec, _ = resolve_evaluator_spec(
        "auto",
        env={"OPENAI_API_KEY": "okey", "DEEPSEEK_API_KEY": "dkey"},
        which_fn=lambda cmd: None,
        ollama_probe_fn=lambda: None,
        home=tmp_path,
    )
    assert spec == "openai:gpt-4.1"

    # 3. Claude CLI when no codex/API keys
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={},
        which_fn=lambda cmd: "/usr/bin/claude" if cmd == "claude" else None,
        run_fn=lambda cmd, **kw: SimpleNamespace(returncode=0),
        ollama_probe_fn=lambda: "llama3.3:70b",
        home=tmp_path,
    )
    assert spec == "claude:default"
    assert "Claude" in reason

    # 4. Ollama when running locally
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={},
        which_fn=lambda cmd: None,
        ollama_probe_fn=lambda: "qwen2.5:32b",
        home=tmp_path,
    )
    assert spec == "ollama:qwen2.5:32b"
    assert "Ollama" in reason

    # 5. Seamless fallback to host:subagent when nothing is configured
    spec, reason = resolve_evaluator_spec(
        "auto",
        env={},
        which_fn=lambda cmd: None,
        ollama_probe_fn=lambda: None,
        home=tmp_path,
    )
    assert spec == "host:subagent"
    assert "host subagent" in reason.lower()

    assert isinstance(create_evaluator("host:gemini-4-hydrogen"), HostSubagentOfflineEvaluator)


def _solve_subagent_task(task: dict) -> dict:
    stage = task["stage"]
    usr = task["user_prompt"]
    if stage == "stage_a":
        is_cand = "SECRET_CAND_BODY_TOKEN" in usr
        return {
            "research_area": "ML Systems",
            "novelty_and_delta_audit": "Breakthrough architecture" if is_cand else "Incremental tweak",
            "methodology_and_soundness_audit": "Rigorous analysis",
            "full_evaluation_and_visual_audit": "Comprehensive benchmarks",
            "writing_and_presentation_audit": "Clear exposition",
            "fatal_flaw_severity": "none",
            "fatal_flaw_reason": "No major flaws",
            "champion_strength": "best_paper_caliber" if is_cand else "solid",
            "champion_reason": "Strong case",
            "key_strengths": ["Fast"],
            "key_weaknesses_and_gaps": ["Minor"],
        }
    if stage == "stage_b":
        blocks = re.findall(r"### \[(Paper_\d+)\](.*?)(?=### \[Paper_|\Z)", usr, flags=re.S)
        others: list[str] = []
        cand_id = None
        for aid, body in blocks:
            if "Breakthrough architecture" in body:
                cand_id = aid
            else:
                others.append(aid)
        ranked = [cand_id, *others] if cand_id else others
        rel = {aid: (9.2 if aid == cand_id else 6.0) for aid in ranked}
        return {
            "ranking": ranked,
            "rankings": {"overall": ranked},
            "relative_scores": rel,
            "brief_rationales": {cand_id: "Strongest paper"} if cand_id else {},
        }
    # stage_c
    cand_in_a = "SECRET_CAND_BODY_TOKEN" in usr.split("[Paper_B]", 1)[0]
    return {
        "advocate_A": "Solid A",
        "advocate_B": "Solid B",
        "skeptic_A": "No fatal flaws",
        "skeptic_B": "No fatal flaws",
        "winner": "A" if cand_in_a else "B",
        "margin_A_minus_B": 2 if cand_in_a else -2,
        "verdict_reason": "Candidate outperforms peer",
    }


def test_host_subagent_end_to_end_zero_leak_and_stage2(tmp_path: Path, monkeypatch) -> None:
    import p_accept.cli as cli_mod
    import p_accept.oral as oral_mod

    # Force `--model auto` to resolve to `host:subagent` (simulating a clean GUI user without CLI/API keys)
    monkeypatch.setattr(
        cli_mod,
        "resolve_evaluator_spec",
        lambda spec=None: ("host:gemini-4-hydrogen", "no local CLI or API key backend detected"),
    )
    monkeypatch.setattr(oral_mod, "MIN_PEER_PAGES", 4, raising=False)

    cand_pdf = _make_pdf(
        tmp_path / "secret_cand_draft_filename.pdf",
        "Abstract\nSECRET_CAND_BODY_TOKEN sparse transformer attention quantization hardware SRAM compiler "
        "kernel latency throughput benchmark scaling.\n\n"
        "1 Introduction\nSECRET_CAND_BODY_TOKEN detailed experimental methodology and ablation study.",
        n_pages=6,
    )
    distinct_topics = [
        "kv-cache eviction token compression autoregressive generation",
        "fp8 matrix multiplication systolic array tensor core layout",
        "speculative decoding draft verification tree sampling",
        "mixture of experts token routing load balancing communication",
        "flashattention tiled softmax register pressure warp scheduling",
        "weight-only int4 activation-aware calibration group quantization",
        "structured 2:4 sparsity pruning fine-tuning recovery",
        "speculative prefetching dram bank conflict memory controller",
        "low-rank lora adapter serving multi-tenant batching",
        "continuous batching paged attention memory fragmentation",
    ]
    refs_dir = tmp_path / "secret_refs_folder"
    refs_dir.mkdir()
    oral_dir = tmp_path / "secret_oral_folder"
    oral_dir.mkdir()
    for i in range(10):
        extra = distinct_topics[i]
        _make_pdf(
            refs_dir / f"secret_ref_author_{i}.pdf",
            f"Abstract\nPeerStudy{i} transformer attention quantization {extra} evaluation results.\n\n"
            f"1 Introduction\nPeerStudy{i} experiments on {extra}.",
            n_pages=6,
        )
        _make_pdf(
            oral_dir / f"secret_oral_award_{i}.pdf",
            f"Abstract\nOralStudy{i} transformer attention quantization {extra} breakthrough analysis.\n\n"
            f"1 Introduction\nOralStudy{i} experiments on {extra}.",
            n_pages=6,
        )

    oral_prov = {
        f"secret_oral_award_{i}.pdf": {
            "paper_id": f"oral_{i}",
            "title": f"Oral Paper {i}",
            "tier": "award" if i < 3 else "oral",
            "venue": "ICLR",
            "year": 2025,
        }
        for i in range(10)
    }
    (oral_dir / "peer_provenance.json").write_text(json.dumps(oral_prov), encoding="utf-8")

    out_pdf = tmp_path / "out" / "report.pdf"
    subagent_dir = tmp_path / "subagent_stage"
    eval_argv = [
        "evaluate",
        "--candidate",
        str(cand_pdf),
        "--refs-dir",
        str(refs_dir),
        "--oral-refs-dir",
        str(oral_dir),
        "--venue",
        "ICLR",
        "--year",
        "2026",
        "--k",
        "10",
        "--permutations",
        "3",
        "--subagent-dir",
        str(subagent_dir),
        "--no-cache",  # Also verifies CheckpointStore auto-bridge works even with --no-cache
        "--no-pdf",
        "--workers",
        "2",
        "--out",
        str(out_pdf),
    ]

    expected_waves = [
        ("stage_a", 11),  # Stage 1 A
        ("stage_b", 18),  # Stage 1 B (all 3*6 merged into 1 wave since supports_kv_cache=False)
        ("stage_c", 6),   # Stage 1 C
        ("stage_a", 10),  # Stage 2 A (candidate dossier already cached from Stage 1!)
        ("stage_b", 18),  # Stage 2 B
        ("stage_c", 6),   # Stage 2 C
    ]

    tasks_path = subagent_dir / "tasks.json"
    responses_path = subagent_dir / "responses.json"
    for expected_stage, expected_count in expected_waves:
        rc = main(eval_argv)
        assert rc == EXIT_SUBAGENT_PENDING
        bundle_raw = tasks_path.read_text(encoding="utf-8")
        # Strict anti-leakage checks: original filenames/paths must NEVER leak into tasks.json
        assert "secret_cand_draft_filename" not in bundle_raw
        assert "secret_ref_author_" not in bundle_raw
        assert "secret_oral_award_" not in bundle_raw
        assert "secret_refs_folder" not in bundle_raw
        assert "secret_oral_folder" not in bundle_raw

        bundle = json.loads(bundle_raw)
        assert bundle["stage"] == expected_stage
        assert len(bundle["tasks"]) == expected_count
        if expected_stage == "stage_a":
            for t in bundle["tasks"]:
                assert len(t["image_paths"]) >= 1
                assert Path(t["image_paths"][0]).exists()
                assert "item_" in t["image_paths"][0]

        responses = {t["cache_key"]: _solve_subagent_task(t) for t in bundle["tasks"]}
        responses_path.write_text(json.dumps(responses), encoding="utf-8")
        rc_sub = main(
            [
                "submit-subagent-results",
                "--tasks",
                str(tasks_path),
                "--responses",
                str(responses_path),
            ]
        )
        assert rc_sub == 0

    # Final run after all 6 waves completes with exit code 0!
    rc_final = main(eval_argv)
    assert rc_final == 0

    payload = json.loads(out_pdf.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["protocol_audit"]["offline_isolation_mode"] == "host_subagent"
    assert payload["protocol_audit"]["vision"] is True
    assert payload["ranking"]["model"] == "host-subagent:gemini-4-hydrogen"
    assert payload["oral_comparison"]["status"] == "scored"
    assert payload["oral_comparison"]["accepted_score"] > 0.50
    assert payload["oral_comparison"]["accepted_score"] == pytest.approx(payload["oral_comparison"]["overall_percentile"])
    assert "recency_logit_offset" not in payload["oral_comparison"]
    assert payload["calibration"]["positioning"]["tier_key"] == "strong_accept"

    md_text = out_pdf.with_suffix(".md").read_text(encoding="utf-8")
    assert "Host subagent isolated mode" in md_text
