"""Stage 2 does not fill a basket with main-track papers when no Best/Award or Oral peer exists."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from p_accept import cli
from p_accept import oral as oral_mod
from p_accept.blind import RawPaper
from p_accept.presets import _PEER_SIDECAR

CAND = RawPaper(
    paper_id="cand",
    title="A Study of Reasoning in Language Models",
    abstract="We study large language models, attention, training dynamics and reasoning benchmarks.",
    raw_text="A Study of Reasoning in Language Models. " * 20,
)


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    tiers: list[str] = []

    def _fake_download(preset, matches, k, cache_dir, **kwargs):
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        sidecar = cache_dir / _PEER_SIDECAR
        prov = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        paths = []
        for m in matches[:k]:
            safe = str(m["id"]).replace("/", "_")
            path = cache_dir / f"{safe}.pdf"
            path.write_bytes(f"%PDF-1.4\n%{safe}\n".encode())
            paths.append(path)
            tiers.append(m["tier"])
            prov[path.name] = {
                "paper_id": m["id"],
                "title": m["title"],
                "tier": m["tier"],
                "venue": preset["venue"],
                "year": preset["year"],
            }
        sidecar.write_text(json.dumps(prov), encoding="utf-8")
        return {"pdf_paths": paths}

    def _fake_blind(path: Path, venue: str = "", label: str = "oral", **kwargs):
        meta = json.loads((path.parent / _PEER_SIDECAR).read_text(encoding="utf-8"))[path.name]
        body = f"{meta['title']}. Large language models, attention and reasoning benchmarks. " * 20
        return RawPaper(paper_id=path.stem, title=meta["title"], abstract=body[:600], raw_text=body, source_path=str(path), label=label)

    monkeypatch.setattr(oral_mod, "download_preset_peers", _fake_download)
    monkeypatch.setattr(oral_mod, "blind_pdf_file", _fake_blind)
    monkeypatch.setattr(oral_mod, "is_valid_pdf", lambda b, min_pages=1: True)
    return tiers


@pytest.mark.parametrize("venue,year", [("AAAI", 2025), ("COLM", 2025), ("KDD", 2024), ("EMNLP", 2024)])
def test_no_top_tier_peers_gives_empty_pool(downloads: list[str], tmp_path: Path, venue: str, year: int) -> None:
    pool, _ = oral_mod.oral_references(CAND, [], venue, year, directory=tmp_path / "oral", fetch=True, k=10, award_quota=3)
    assert pool.valid_refs == []
    assert downloads == []


def test_award_peers_still_topped_up_with_main_track(downloads: list[str], tmp_path: Path) -> None:
    pool, cohort_tier = oral_mod.oral_references(CAND, [], "ACL", 2025, directory=tmp_path / "oral", fetch=True, k=10, award_quota=3)
    assert Counter(r.label for r in pool.valid_refs) == {"award": 8, "main": 2}
    assert cohort_tier == "award_and_main"


def test_cli_reports_stage2_unavailable(downloads: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_ranking(**kwargs):
        raise AssertionError("Stage 2 ranked a basket without top-tier peers")

    monkeypatch.setattr(cli, "_run_blind_cohort_pipeline", _no_ranking)
    args = SimpleNamespace(
        venue="AAAI", oral_k=10, oral_awards=3, oral_refs_dir=None, refs_dir=None, no_oral=False, permutations=1, seed=0
    )
    result = cli._run_stage2_oral_cohort(
        args=args,
        cand=CAND,
        cand_path=tmp_path / "cand.pdf",
        stage1_refs=[],
        refs_dir=tmp_path / "refs",
        prior_yr=2025,
        cal_pred={"positioning": {"tier_key": "accept", "label": "Accept"}, "p_accept": 0.8},
        models_to_run=["claude"],
        prompt_ver="v3_full_veto",
        max_chars=1000,
        use_vision=False,
        use_indep=False,
        use_pairwise=False,
        use_bidir=False,
        workers=1,
        ckpt=None,
    )
    assert result["status"] == "unavailable"
    assert result["n_valid"] == 0
