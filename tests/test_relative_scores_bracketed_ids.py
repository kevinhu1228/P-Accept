import re
from types import SimpleNamespace

import pytest

from p_accept import ranking
from p_accept.dossier import TechnicalDossier

TRUE_SCORE = {"TAG_CAND": 8.8, **{f"TAG_REF{i:02d}": 4.0 + 0.4 * i for i in range(10)}}


def _dossiers():
    cand = TechnicalDossier("CAND", "m", {"research_area": "TAG_CAND", "fatal_flaw_severity": "minor"})
    refs = [
        TechnicalDossier(f"REF{i}", "m", {"research_area": f"TAG_REF{i:02d}", "fatal_flaw_severity": "minor"})
        for i in range(10)
    ]
    return cand, refs


def _scripted_evaluator(fmt):
    """Rank by a fixed true score and echo paper IDs in the format produced by `fmt`."""

    def complete_json(system_prompt, user_prompt, **kwargs):
        blocks = re.findall(r"### \[(Paper_\d+)\]\n- \*\*Area:\*\* (TAG_\w+)", user_prompt)
        order = [fmt(aid) for aid, _ in sorted(blocks, key=lambda b: -TRUE_SCORE[b[1]])]
        parsed = {
            "ranking": order,
            "rankings": {dim: order for dim in ranking.DIMENSIONS},
            "relative_scores": {fmt(aid): TRUE_SCORE[tag] for aid, tag in blocks},
            "brief_rationales": {fmt(aid): f"rationale for {tag}" for aid, tag in blocks},
        }
        return SimpleNamespace(parsed=parsed, prompt_tokens=0, completion_tokens=0, latency_s=0.0)

    return SimpleNamespace(provider="test", model="test", complete_json=complete_json)


def _run(fmt, independent_dims):
    cand, refs = _dossiers()
    return ranking.run_comparative_ranking(
        cand,
        refs,
        _scripted_evaluator(fmt),
        n_permutations=3,
        prompt_version="v3_full_veto",
        independent_dims=independent_dims,
    )


@pytest.mark.parametrize("independent_dims", [True, False])
@pytest.mark.parametrize("fmt", [lambda a: f"[{a}]", lambda a: a.replace("_", " ")], ids=["bracketed", "spaced"])
def test_relative_scores_accept_bracketed_and_spaced_ids(fmt, independent_dims):
    plain = _run(lambda a: a, independent_dims)
    echoed = _run(fmt, independent_dims)

    assert plain.rel_score_candidate == pytest.approx(8.8)
    assert plain.rel_score_z > 2.0
    assert echoed.rel_score_candidate == pytest.approx(plain.rel_score_candidate)
    assert echoed.rel_score_z == pytest.approx(plain.rel_score_z)
    assert len(echoed.candidate_rationales) == len(plain.candidate_rationales) == 3
