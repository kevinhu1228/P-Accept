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


def test_icml_suggests_without_running_then_isolates_comparison(monkeypatch, tmp_path, capsys):
    runs = []
    monkeypatch.setattr(cli, "_evaluate_single_venue", lambda args: runs.append(args) or 0)
    args = ["evaluate", "--candidate", "paper.pdf", "--venue", "icml", "--year", "2027",
            "--refs-dir", "icml", "--oral-refs-dir", "local-oral", "--main-page-limit", "8",
            "--accept-rate", "0.12", "--recency-offset", "-.3", "--out", str(tmp_path/"a.pdf")]
    assert cli.main(args) == 0
    assert len(runs) == 1 and "--compare-iclr-2027" in capsys.readouterr().out
    assert cli.main(args + ["--compare-iclr-2027", "--iclr-2027-refs-dir", "iclr"]) == 0
    assert len(runs) == 3
    primary, secondary = runs[1:]
    assert primary.venue == "icml" and primary.refs_dir == "icml" and primary.accept_rate == .12
    assert secondary.venue == "ICLR" and secondary.ref_year == secondary.year == 2027
    assert secondary.refs_dir == Path("iclr") and secondary.oral_refs_dir is None
    assert secondary.main_page_limit is secondary.accept_rate is secondary.recency_offset is None
    assert secondary.out == tmp_path/"a_iclr2027.pdf"
    assert not secondary.compare_iclr_2027
    assert cli.main(args + ["--compare-iclr-2027", "--iclr-2027-refs-dir", "icml"]) == 2
    assert cli.main(args + ["--venue", "NeurIPS", "--compare-iclr-2027"]) == 2
    assert cli.main(args + ["--year", "2026", "--compare-iclr-2027"]) == 2
    assert len(runs) == 3
    capsys.readouterr()
    assert cli.main(args + ["--year", "2026"]) == 0
    assert "--compare-iclr-2027" not in capsys.readouterr().out


def test_comparison_filters_foreign_cached_papers_and_wrong_years():
    preset = provisional_preset("ICLR", 2027)
    record = load_preset_papers(preset)[0]
    candidate = RawPaper("good", record["title"], "Local manuscript")
    foreign = RawPaper("elsewhere", "Unlisted preprint", "Unlisted manuscript")
    stale = RawPaper("wrong", record["title"], "Earlier version", source_path="old.pdf")
    meta = {"old.pdf": {"year": 2026}}
    assert list(cli._catalog_peers([foreign, stale, candidate], preset, meta)) == [candidate]
    assert candidate.metadata["tier"] == record["tier"]


def test_unavailable_snapshot_preserves_primary(monkeypatch, tmp_path):
    runs = []
    monkeypatch.setattr(cli, "_evaluate_single_venue", lambda args: runs.append(args.venue) or 0)
    monkeypatch.setattr(cli, "resolve_preset", lambda *a, **kw: {"year": 2026})
    status = cli.main(["evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027",
                       "--compare-iclr-2027", "--out", str(tmp_path / "report.pdf")])
    assert status == 2 and runs == ["ICML"]


def test_comparison_does_not_start_while_primary_pending(monkeypatch):
    def pending(args):
        assert args.venue == "ICML"
        return 3
    monkeypatch.setattr(cli, "_evaluate_single_venue", pending)
    assert cli.main(["evaluate", "--candidate", "draft.pdf", "--venue", "ICML", "--year", "2027", "--compare-iclr-2027"]) == 3


def test_independent_reports_and_disclosure_without_model_calls(tmp_path, monkeypatch):
    cand = RawPaper("draft", "A short draft", "Short abstract", metadata={"main_body_pages": 2})
    monkeypatch.setattr(cli, "_load_candidate", lambda path: cand)
    out = tmp_path/"result.pdf"
    args = ["evaluate", "--candidate", "short.pdf", "--venue", "ICML", "--year", "2027",
            "--out", str(out), "--no-pdf"]
    assert cli.main(args) == 0
    md = out.with_suffix(".md")
    assert "--compare-iclr-2027" in md.read_text()
    assert "--compare-iclr-2027" in build_report_html(json.loads(out.with_suffix(".json").read_text()))
    assert cli.main(args + ["--compare-iclr-2027"]) == 0
    main = json.loads(out.with_suffix(".json").read_text())
    other = json.loads((tmp_path/"result_iclr2027.json").read_text())
    assert main["venue"] == "ICML" and main["ref_year"] == 2026
    assert main["comparison_option"]["requested"]
    assert "provisional_top" not in main
    assert other["venue"] == "ICLR" and other["ref_year"] == 2027
    assert other["provisional_top"]["official"] is False
    assert "temporary Best Paper" in (tmp_path/"result_iclr2027.md").read_text()
    assert "provisional Best Paper" in build_report_html(other)
    assert "暂定参照" in build_report_html(other, lang="zh")


@pytest.mark.parametrize(("reply", "enabled"), [("", False), ("y", True)])
def test_wizard_offers_a_default_off_icml_comparison(monkeypatch, reply, enabled):
    answers = iter(["draft.pdf", "ICML", "2027", "a", "auto", "", "", reply])
    prompts = []
    def respond(prompt):
        prompts.append(prompt)
        return next(answers)
    monkeypatch.setattr("builtins.input", respond)
    calls = []
    monkeypatch.setattr(cli, "_evaluate_single_venue", lambda ns: calls.append(ns) or 0)
    assert cli.main(["wizard"]) == 0
    assert "ICLR 2027" in prompts[-1] and "[y/N]" in prompts[-1]
    assert calls[0].compare_iclr_2027 == enabled
    assert len(calls) == 1 + int(enabled)
