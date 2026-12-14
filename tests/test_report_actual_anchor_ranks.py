"""Reports print the blind ranks of SRSWOR pairwise anchors that were actually dueled."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

from p_accept.ranking import DirectPairwiseResult, select_pairwise_anchors
from p_accept.report import _anchor_ranks, format_report_markdown

PAYLOAD = json.loads(Path("examples/example_report_ICLR2025_Oral.json").read_text(encoding="utf-8"))


def _pool(k: int, *, seed: int = 42) -> tuple[list[str], list[str]]:
    keys = [f"p{i:02d}" for i in range(1, k + 1)]
    return keys, [key for key, _ in select_pairwise_anchors(keys, {key: "" for key in keys}, seed=seed)]


def _markdown(ranking: dict, pairwise: dict | None, oral: dict | None) -> str:
    return format_report_markdown(
        "Draft",
        PAYLOAD["venue"],
        SimpleNamespace(**ranking),
        PAYLOAD["calibration"],
        PAYLOAD["dossier"],
        pairwise_res=DirectPairwiseResult(**pairwise) if pairwise else None,
        oral_comparison=oral,
    )


def test_stage1_srswor_anchor_ranks_for_k12() -> None:
    keys, anchors = _pool(12, seed=42)
    expected_str = _anchor_ranks(keys, anchors)
    pw = copy.deepcopy(PAYLOAD["pairwise"])
    pw["anchor_keys"] = anchors
    for detail, key in zip(pw["anchor_details"], anchors):
        detail["ref_key"] = key
    md = _markdown(dict(PAYLOAD["ranking"], ref_ordered_keys=keys, k_refs=12), pw, None)
    assert f"SRSWOR Accepted Anchors (`{expected_str}`)" in md


def test_stage2_srswor_anchor_ranks_for_oral_k6() -> None:
    keys, anchors = _pool(6, seed=7)
    expected_str = _anchor_ranks(keys, anchors)
    oral = copy.deepcopy(PAYLOAD["oral_comparison"])
    oral["k_refs"] = 6
    oral["references"] = oral["references"][:6]
    oral["ranking"]["ref_ordered_keys"] = keys
    oral["pairwise"]["anchor_keys"] = anchors
    for detail, key in zip(oral["pairwise"]["anchor_details"], anchors):
        detail["ref_key"] = key
    md = _markdown(PAYLOAD["ranking"], None, oral)
    assert f"Head-to-Head Duels (`{expected_str}` SRSWOR Anchors)" in md


def test_anchor_rank_fallback_when_ordered_keys_missing() -> None:
    ranking = {k: v for k, v in PAYLOAD["ranking"].items() if k != "ref_ordered_keys"}
    oral = copy.deepcopy(PAYLOAD["oral_comparison"])
    del oral["pairwise"]["anchor_keys"]
    md = _markdown(ranking, PAYLOAD["pairwise"], oral)
    assert "SRSWOR Accepted Anchors (`" in md
    assert "Head-to-Head Duels (`SRSWOR` SRSWOR Anchors)" in md
