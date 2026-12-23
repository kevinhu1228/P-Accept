"""ICLR 2027 metadata and opt-in ICML comparison. No downloads or inference."""
from collections import Counter
import json
from pathlib import Path
import socket

import pytest
import yaml

from p_accept import cli, oral
from p_accept.blind import RawPaper
from p_accept.pdf_report import build_report_html
from p_accept.presets import (
    PROVISIONAL_TOP, load_preset_papers, provisional_preset, resolve_preset,
)
from p_accept.sanity import tier_ordinal


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("P_ACCEPT_PRESETS_DIR", raising=False)
    def deny(*args, **kwargs):
        pytest.fail("Unexpected network access")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


def test_accepted_snapshot_and_provisional_tier():
    preset = provisional_preset("iclr", 2027)
    assert preset["tiers"] == {"main": 10837, PROVISIONAL_TOP: 39}
    assert preset[PROVISIONAL_TOP]["official"] is False
    papers = load_preset_papers(preset)
    assert len({p["openreview_id"] for p in papers}) == len(papers) == 10876
    proxies = [p for p in papers if p["tier"] == PROVISIONAL_TOP]
    assert Counter(p["review_count"] for p in proxies) == {2: 1, 3: 38}
    assert all(p["proxy_basis"] == "unanimous_4_of_4" for p in proxies)
    assert all("award_name" not in p and "abstract" not in p and "authors" not in p for p in papers)
    assert tier_ordinal(PROVISIONAL_TOP) is None
    assert resolve_preset("ICLR", target_year=2027)["year"] == 2026
    assert resolve_preset("ICLR", target_year=2028)["year"] == 2027
    assert provisional_preset("ICLR", 2028) is None
    assert provisional_preset("ICML", 2027) is None
    assert cli.lookup_venue_params("ICLR", 2027) == (pytest.approx(10876/42762), 4.21, 3.10)
    assert cli.lookup_venue_params("ICLR", 2026)[0] == .274
    info = yaml.safe_load(cli.DEFAULT_VENUES_YAML.read_text())["venues"]["ICLR"]["by_year"][2027]
    assert info["decided_accept_rate"] == pytest.approx(10876/32932)
    assert cli.DEFAULT_VENUES_YAML.read_bytes() == Path(".agents/skills/p-accept/references/venues.yaml").read_bytes()


def test_search_proxies_excludes_self_and_cannot_supply_official_awards(tmp_path, capsys):
    draft = tmp_path / "draft.md"
    draft.write_text("# Novel algorithms for visual learning\nVision transformer alignment")
    assert cli.main(["search-peers", "--candidate", str(draft), "--venue", "ICLR",
                     "--ref-year", "2027", "--oral-only", "--top", "50", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)["matches"]
    assert len(found) == 39
    assert {p["tier"] for p in found} == {PROVISIONAL_TOP}
    cand = RawPaper("draft", found[0]["title"], "Test")
    _, others, _ = oral.search_oral_peers(cand, "ICLR", ref_year=2027, top_k=50)
    assert len(others) == 38 and found[0] not in others
    for tiers in [oral.AWARD_TIERS, oral.ORAL_ONLY_TIERS]:
        assert oral.search_oral_peers(cand, "ICLR", ref_year=2027, allowed_tiers=tiers)[1] == []


def test_provisional_stage2_never_borrows_other_tiers(monkeypatch, tmp_path):
    cand = RawPaper("draft", "Novel language learning", "Evaluation of a language model for reasoning")
    _, peers, _ = oral.search_oral_peers(cand, "ICLR", ref_year=2027)
    first = RawPaper(peers[0]["id"], peers[0]["title"], "An earlier reference")
    def fake_download(preset, matches, k, cache_dir, **kwargs):
        assert preset["year"] == 2027 and preset["venue"] == "ICLR"
        assert all(p["tier"] == PROVISIONAL_TOP and p["id"] != first.paper_id for p in matches)
        return {"pdf_paths": []}
    monkeypatch.setattr(oral, "download_preset_peers", fake_download)
    pool, cohort = oral.oral_references(cand, [first], "ICLR", 2027, directory=tmp_path, fetch=True)
    assert not pool.valid_refs and cohort == PROVISIONAL_TOP
    for i in range(4):
        (tmp_path / f"{i}.pdf").write_bytes(f"paper {i}".encode())
    def fake_pdf(path, **kwargs):
        i = int(path.stem)
        return RawPaper(str(i), peers[i]["title"] if i < 3 else "Unrelated",
                        f"Research on language model {i} {peers[i]['title']}", source_path=str(path))
    monkeypatch.setattr(oral, "is_valid_pdf", lambda *a, **kw: True)
    monkeypatch.setattr(oral, "blind_pdf_file", fake_pdf)
    pool, cohort = oral.oral_references(cand, [first], "ICLR", 2027, directory=tmp_path, fetch=False)
    assert {p.paper_id for p in pool.valid_refs} == {peers[1]["id"], peers[2]["id"]}
    assert all(p.label == PROVISIONAL_TOP for p in pool.valid_refs)
    assert "Provisional" in oral.cohort_tier_summary([cohort])[1]
    assert "provisional" in oral.format_basket_mix({cohort: 2})


@pytest.mark.parametrize(("option", "source", "year"), [([], "ICML", 2026), (["--ref-venue", "ICLR"], "ICLR", 2027)])
def test_one_icml_report_with_selected_peers(tmp_path, monkeypatch, option, source, year):
    calls = []
    def load(path):
        calls.append(path)
        return RawPaper("draft", "Short draft", "Abstract", metadata={"main_body_pages": 2})
    monkeypatch.setattr(cli, "_load_candidate", load)
    out = tmp_path / "report.pdf"
    args = ["evaluate", "--candidate", "short.pdf", "--venue", "ICML", "--year", "2027",
            "--out", str(out), "--no-pdf"]
    assert cli.main(args + option) == 0
    assert calls == [Path("short.pdf")]
    assert {p.name for p in tmp_path.iterdir()} == {"report.json", "report.md"}
    r = json.loads(out.with_suffix(".json").read_text())
    assert (r["venue"], r["year"]) == ("ICML", 2027)
    assert (r["ref_venue"], r["ref_year"]) == (source, year)
    assert r["protocol_audit"]["ref_venue"] == source
    assert r["protocol_audit"]["main_body_page_limit"] == cli.lookup_venue_page_limit("ICML", 2027)
    pi, noise, reviewers = cli.lookup_venue_params("ICML", 2027)
    assert r["calibration"]["venue_accept_rate"] == pi
    assert r["venue_noise_info"] == {"noise_ratio_v": noise, "n_reviewers": reviewers}
    assert f"{source} {year}" in out.with_suffix(".md").read_text()
    # Page-limit rejection skips Stage 2, so the Stage-2 provisional proxy notice must not appear.
    assert "provisional_top" not in r
    assert "provisional Best Paper" not in build_report_html(r)
    assert "暂定参照" not in build_report_html(r, lang="zh")


def test_provisional_notice_only_emitted_when_stage2_uses_provisional_cohort(tmp_path):
    base_args = cli.build_parser().parse_args([
        "evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
        "--ref-venue", "ICLR", "--no-pdf",
    ])
    base_args = cli._resolve_reference_args(base_args)
    preset = provisional_preset("ICLR", 2027)
    assert preset is not None

    for status in (None, {"status": "below_threshold"}, {"status": "disabled"}, {"status": "unavailable"}):
        out = tmp_path / f"no_s2_{status['status'] if status else 'none'}.pdf"
        args = cli.build_parser().parse_args([
            "evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
            "--ref-venue", "ICLR", "--out", str(out), "--no-pdf",
        ])
        args = cli._resolve_reference_args(args)
        payload = {
            "venue": "ICML", "year": 2027, "ref_year": 2027,
            "calibration": {"p_accept": 0.2, "venue_accept_rate": 0.269},
            "ranking": {"k_refs": 10, "n_permutations": 1, "dim_mean_ranks": {"overall": 8.0}},
            "oral_comparison": status,
            "protocol_audit": {"k_refs": 10, "permutations": 1, "ref_venue": "ICLR", "ref_year": 2027, "references": []},
        }
        assert cli._write_evaluation_outputs(args=args, cand_path=Path("draft.pdf"), report_md="# Report", payload=payload) == 0
        saved = json.loads(out.with_suffix(".json").read_text())
        assert "provisional_top" not in saved
        assert "provisional" not in out.with_suffix(".md").read_text().lower()
        assert "provisional Best Paper" not in build_report_html(saved)
        assert "暂定参照" not in build_report_html(saved, lang="zh")

    out_scored = tmp_path / "with_s2.pdf"
    args_scored = cli.build_parser().parse_args([
        "evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
        "--ref-venue", "ICLR", "--out", str(out_scored), "--no-pdf",
    ])
    args_scored = cli._resolve_reference_args(args_scored)
    payload_scored = {
        "venue": "ICML", "year": 2027, "ref_year": 2027,
        "calibration": {"p_accept": 0.85, "venue_accept_rate": 0.269},
        "ranking": {"k_refs": 10, "n_permutations": 1, "dim_mean_ranks": {"overall": 2.0}},
        "oral_comparison": {
            "status": "scored",
            "cohort_tier": PROVISIONAL_TOP,
            "provisional": preset[PROVISIONAL_TOP],
            "k_refs": 10,
            "ref_venue": "ICLR",
            "ref_year": 2027,
        },
        "protocol_audit": {"k_refs": 10, "permutations": 1, "ref_venue": "ICLR", "ref_year": 2027, "references": []},
    }
    assert cli._write_evaluation_outputs(args=args_scored, cand_path=Path("draft.pdf"), report_md="# Report", payload=payload_scored) == 0
    saved_scored = json.loads(out_scored.with_suffix(".json").read_text())
    assert saved_scored["provisional_top"]["official"] is False
    assert "temporary Best Paper / Oral proxies" in out_scored.with_suffix(".md").read_text()
    assert "provisional Best Paper" in build_report_html(saved_scored)
    assert "暂定参照" in build_report_html(saved_scored, lang="zh")


def test_icml_and_cross_venue_search_uses_matching_preset(tmp_path, capsys):
    draft = tmp_path / "draft.md"
    draft.write_text("# A language model for visual learning")
    base = ["search-peers", "--candidate", str(draft), "--venue", "ICML", "--year", "2027", "--json"]
    for source, year in [("ICML", 2026), ("ICLR", 2027)]:
        assert cli.main(base + ["--ref-venue", source]) == 0
        preview = json.loads(capsys.readouterr().out)
        assert (preview["preset"]["venue"], preview["preset"]["year"]) == (source, year)
        assert preview["main_body_page_limit"] == cli.lookup_venue_page_limit("ICML", 2027)
    # Cross-venue selection works for other bundled presets and keeps the target venue's page limit.
    assert cli.main(base + ["--ref-venue", "ICLR", "--ref-year", "2026"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview["preset"]["venue"], preview["preset"]["year"]) == ("ICLR", 2026)
    assert preview["main_body_page_limit"] == cli.lookup_venue_page_limit("ICML", 2027)

    assert cli.main([
        "search-peers", "--candidate", str(draft), "--venue", "NeurIPS", "--year", "2027",
        "--ref-venue", "ICLR", "--ref-year", "2027", "--json",
    ]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert (preview["preset"]["venue"], preview["preset"]["year"]) == ("ICLR", 2027)
    assert preview["main_body_page_limit"] == cli.lookup_venue_page_limit("NeurIPS", 2027)

    # Non-existent preset venue or missing exact ref-year still fails cleanly.
    assert cli.main(base + ["--ref-venue", "ICLR", "--ref-year", "2020"]) == 2
    assert cli.main(base + ["--ref-venue", "NONEXISTENT_CONF"]) == 2


def test_comparison_keeps_local_paths_and_stage_two_source(tmp_path, monkeypatch):
    args = cli.build_parser().parse_args(["evaluate", "--venue", "ICML", "--year", "2027", "--candidate", "d.pdf",
        "--ref-venue", "ICLR", "--refs-dir", str(tmp_path), "--accept-rate", "0.11"])
    args = cli._resolve_reference_args(args)
    assert args.venue == "ICML" and args.accept_rate == .11 and Path(args.refs_dir) == tmp_path
    sources = []
    def check_peers(cand, refs, venue, year, **kwargs):
        sources.append((venue, year, kwargs["directory"], kwargs["fetch"]))
        return cli.PoolAuditResult(valid_refs=[], peer_audits=[], mean_topic_similarity=0, min_topic_similarity=0), PROVISIONAL_TOP
    monkeypatch.setattr(cli, "oral_references", check_peers)
    result = cli._run_stage2_oral_cohort(
        args=args, cand=RawPaper("draft", "Draft", "Abstract"), cand_path=Path("d.pdf"),
        stage1_refs=[], refs_dir=tmp_path, prior_yr=args.ref_year,
        cal_pred={"positioning":{"tier_key":"accept", "label":"Accept"}, "p_accept":.8},
        models_to_run=["host"], use_v2=True, prompt_ver="v4_1", max_chars=70000,
        use_vision=True, use_indep=True, use_pairwise=True, use_bidir=True, workers=1, ckpt=None)
    assert result["status"] == "unavailable"
    assert sources == [("ICLR", 2027, tmp_path / "oral", False)]


def test_comparison_filters_foreign_cached_papers_and_wrong_years():
    preset = provisional_preset("ICLR", 2027)
    record = load_preset_papers(preset)[0]
    candidate = RawPaper("good", record["title"], "Local manuscript")
    foreign = RawPaper("elsewhere", "Unlisted preprint", "Unlisted manuscript")
    stale = RawPaper("wrong", record["title"], "Earlier version", source_path="old.pdf")
    meta = {"old.pdf": {"year": 2026}}
    assert list(cli._catalog_peers([foreign, stale, candidate], preset, meta)) == [candidate]
    assert candidate.metadata["tier"] == record["tier"]

    # Non-OpenReview presets (without openreview_id) must also work cleanly in _catalog_peers.
    cvpr = resolve_preset("CVPR", ref_year=2025)
    cvpr_rec = load_preset_papers(cvpr)[0]
    assert "openreview_id" not in cvpr_rec
    cvpr_cand = RawPaper("cvpr_good", cvpr_rec["title"], "Local CVPR manuscript", source_path="cvpr.pdf")
    cvpr_meta = {"cvpr.pdf": {"paper_id": cvpr_rec["id"], "venue": "CVPR", "year": 2025}}
    assert list(cli._catalog_peers([cvpr_cand], cvpr, cvpr_meta)) == [cvpr_cand]


def test_unavailable_snapshot_stops_before_evaluation(monkeypatch):
    monkeypatch.setattr(cli, "resolve_preset", lambda *a, **kw: {"year": 2026})
    assert cli.main(["evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
                     "--ref-venue", "ICLR"]) == 2


@pytest.mark.parametrize(("reply","source"), [("", "ICML"), ("2", "ICLR")])
def test_wizard_selects_one_pool(monkeypatch, reply, source):
    answers = iter(["draft.pdf", "ICML", "2027", reply, "a", "auto", "", ""])
    prompts = []
    def respond(prompt):
        prompts.append(prompt)
        return next(answers)
    monkeypatch.setattr("builtins.input", respond)
    calls = []
    monkeypatch.setattr(cli, "cmd_evaluate", lambda ns: calls.append(ns) or 0)
    assert cli.main(["wizard"]) == 0
    assert "ICLR 2027" in prompts[3] and "ICML 2026" in prompts[3]
    assert len(calls) == 1 and calls[0].venue == "ICML" and calls[0].ref_venue == source
