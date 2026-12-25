"""Comprehensive offline cross-validation tests for the built-in v4_rubric prompt suite."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from p_accept import cli
from p_accept.dossier import extract_dossier
from p_accept.evaluators import EXIT_SUBAGENT_PENDING
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.ranking import DIMENSIONS_V2, run_comparative_ranking
from p_accept.rubric import (
    BENCHMARK_NOVELTY_AXIS_MAX,
    FIVE_DIM_SUBAXES,
    PROMPT_FILENAMES,
    RUBRIC_PROMPT_VERSION,
    derive_fatal_flaw_and_champion,
    evaluate_paper_rubric,
    load_prompt_text,
    render_five_dimensions_prompts,
    render_novelty_prompts,
    render_unified_rubric_prompts,
    rubric_prompt_digest,
    rubric_to_dossier,
    validate_five_dimensions_payload,
    validate_novelty_payload,
    validate_unified_rubric_payload,
)


def _make_pdf(path: Path, text: str, n_pages: int = 6) -> Path:
    doc = pymupdf.open()
    for i in range(n_pages):
        pg = doc.new_page()
        page_body = (
            text
            if i == 0
            else f"{i + 1} Experiments Part {i}\nParagraph {i} evaluation metrics benchmark throughput detail_{i}."
        )
        pg.insert_textbox(pymupdf.Rect(72, 72, 540, 720), f"Page {i + 1}\n{page_body}")
    doc.save(str(path))
    doc.close()
    return path


def _novelty_payload(
    *,
    is_benchmark: bool = False,
    routing_mode: str = "strict_novelty_ruler",
    new_problem: int = 2,
    new_paradigm: int = 2,
    insight: int = 2,
    new_scenario: int | None = 2,
    new_algorithm: int | None = 2,
    field_impact: int | None = None,
    gate_b: bool = False,
    pioneer_bonus: int = 0,
    penalty_textbook: int = 0,
    penalty_artificial: int = 0,
    penalty_zero_gain: int = 0,
    penalty_total: int | None = None,
    benchmark_scores: tuple[int, int, int, int, int] | None = None,
    total_score: int = 10,
    novelty_tier: str = "T4_Paradigm_Leap (9-10)",
    mechanical_ab: bool = False,
    core_claim: str = "Anonymous method providing strict invariance guarantees.",
    verdict: str = "Strong framing with clear structural insight.",
) -> dict[str, Any]:
    if is_benchmark:
        if benchmark_scores is None:
            rem = max(0, min(10, total_score))
            vals: list[int] = []
            for max_sc in BENCHMARK_NOVELTY_AXIS_MAX.values():
                take = min(rem, max_sc)
                vals.append(take)
                rem -= take
            b_vals = tuple(vals)
        else:
            b_vals = benchmark_scores
        bench_block = {
            axis: {"score": sc, "evidence": f"{axis} scored {sc}/{max_sc}."}
            for (axis, max_sc), sc in zip(BENCHMARK_NOVELTY_AXIS_MAX.items(), b_vals)
        }
        return {
            "is_benchmark_paper": True,
            "paper_core_claim": core_claim,
            "slop_and_polish_trap_check": {
                "surface_rigor_vs_real_delta": "Substantive curation beyond surface polish.",
                "is_mechanical_ab_or_patchwork": False,
                "hype_claims_debunked": "None",
            },
            "core_axes_preliminary": {
                "new_problem": {"score": None, "evidence": None},
                "new_paradigm": {"score": None, "evidence": None},
                "insight": {"score": None, "prior_intuition": None, "why_counter_intuitive_or_clever": None},
            },
            "analytical_channel_gate_check": {
                "gate_a_three_axis_sum": None,
                "gate_a_passed": False,
                "gate_b_is_major_research_problem": False,
                "gate_b_justification": "Benchmark creation route.",
                "channel_unlocked": False,
            },
            "routing_mode": "fallback_default",
            "route_specific_axes": {
                "new_scenario": {"score": None, "evidence": None},
                "new_algorithm": {"score": None, "evidence": None},
                "field_impact": {"score": None, "evidence": None},
            },
            "pioneer_bonus": {"score": None, "evidence": None},
            "novelty_penalties": {
                "textbook_assembly_exercise": {"deduction": None, "evidence": None},
                "artificial_closed_assumption_tautology": {"deduction": None, "evidence": None},
                "zero_gain_overcomplexity": {"deduction": None, "evidence": None},
                "total_deduction": None,
            },
            "benchmark_axes": bench_block,
            "fallback_default_assessment": "Strong new curated evaluation suite filling a real diagnostic gap.",
            "total_novelty_score": total_score,
            "novelty_tier": "Benchmark_Default_Route",
            "human_reviewer_verdict": verdict,
        }

    core_sum = new_problem + new_paradigm + insight
    unlocked = routing_mode == "analytical_diagnostic_route"
    return {
        "is_benchmark_paper": False,
        "paper_core_claim": core_claim,
        "slop_and_polish_trap_check": {
            "surface_rigor_vs_real_delta": "Clean delta" if not mechanical_ab else "20 pages masking routine delta.",
            "is_mechanical_ab_or_patchwork": mechanical_ab,
            "hype_claims_debunked": "None" if total_score >= 6 else "Overstates routine covariance refinement.",
        },
        "core_axes_preliminary": {
            "new_problem": {"score": new_problem, "evidence": f"Problem evidence ({new_problem}/2)."},
            "new_paradigm": {"score": new_paradigm, "evidence": f"Paradigm evidence ({new_paradigm}/2)."},
            "insight": {
                "score": insight,
                "prior_intuition": "Standard expert intuition.",
                "why_counter_intuitive_or_clever": "Subverts prior expectation." if insight == 2 else "Routine.",
            },
        },
        "analytical_channel_gate_check": {
            "gate_a_three_axis_sum": core_sum,
            "gate_a_passed": core_sum >= 5,
            "gate_b_is_major_research_problem": gate_b,
            "gate_b_justification": "Foundational field pillar." if gate_b else "Sub-field scope.",
            "channel_unlocked": unlocked,
        },
        "routing_mode": routing_mode,
        "route_specific_axes": {
            "new_scenario": {
                "score": new_scenario,
                "evidence": f"Scenario ({new_scenario}/2)." if new_scenario is not None else None,
            },
            "new_algorithm": {
                "score": new_algorithm,
                "evidence": f"Algorithm ({new_algorithm}/2)." if new_algorithm is not None else None,
            },
            "field_impact": {
                "score": field_impact,
                "evidence": f"Impact ({field_impact}/4)." if field_impact is not None else None,
            },
        },
        "pioneer_bonus": {
            "score": pioneer_bonus,
            "evidence": "First method bridging two distinct subfields." if pioneer_bonus > 0 else "Not a cross-domain pioneer.",
        },
        "novelty_penalties": {
            "textbook_assembly_exercise": {
                "deduction": penalty_textbook,
                "evidence": "Textbook assembly." if penalty_textbook > 0 else "None",
            },
            "artificial_closed_assumption_tautology": {
                "deduction": penalty_artificial,
                "evidence": "Artificial closed assumptions." if penalty_artificial > 0 else "None",
            },
            "zero_gain_overcomplexity": {
                "deduction": penalty_zero_gain,
                "evidence": "Negligible gain vs one-line baseline." if penalty_zero_gain > 0 else "None",
            },
            "total_deduction": (
                min(2, penalty_textbook + penalty_artificial + penalty_zero_gain)
                if penalty_total is None
                else penalty_total
            ),
        },
        "fallback_default_assessment": None,
        "benchmark_axes": None,
        "total_novelty_score": total_score,
        "novelty_tier": novelty_tier,
        "human_reviewer_verdict": verdict,
    }


def _five_dims_payload(
    dim_scores: dict[str, list[int]],
    *,
    evidence_paradigm: str = "hybrid",
    compute_regime: str = "heavy_compute",
    positioning_verdict: str = "Strong_Accept",
    primary_veto_risks: list[str] | None = None,
    cross_arch_or_scale_bonus: int = 0,
    cross_domain_dataset_bonus: int = 0,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "routing_and_regime": {
            "evidence_paradigm": evidence_paradigm,
            "compute_regime": compute_regime,
            "compute_regime_justification": f"Classified as {compute_regime} based on training footprint.",
        },
        "forensic_trap_scan": {
            "formula_intimidation_or_fragile_assumptions": "Assumptions checked.",
            "table_stuffing_or_unfair_baselines": "Baselines matched.",
            "auto_slop_polish_illusion": "Substance matches polish.",
        },
    }
    for dim, subkeys in FIVE_DIM_SUBAXES.items():
        vals = dim_scores[dim]
        subs = {
            sk: {"score": val, "evidence": f"{dim}.{sk} scored {val}/2."}
            for sk, val in zip(subkeys, vals)
        }
        raw_sum = sum(vals)
        block: dict[str, Any] = {
            "sub_scores": subs,
            "total_score": raw_sum,
            "summary": f"{dim} summary ({raw_sum}/10).",
        }
        if dim == "experiments":
            block["generalization_bonus"] = {
                "cross_arch_or_scale_bonus": cross_arch_or_scale_bonus,
                "cross_domain_dataset_bonus": cross_domain_dataset_bonus,
                "evidence": (
                    "Cross-architecture/domain transfer checks."
                    if (cross_arch_or_scale_bonus or cross_domain_dataset_bonus)
                    else "None"
                ),
            }
            block["total_score"] = min(10, raw_sum + cross_arch_or_scale_bonus + cross_domain_dataset_bonus)
            block["summary"] = f"{dim} summary ({block['total_score']}/10)."
        if dim == "veto_resistance":
            block["primary_veto_risks"] = primary_veto_risks or ["None"]
        elif dim == "overall":
            block.pop("summary")
            block["positioning_verdict"] = positioning_verdict
            block["human_pc_chair_summary"] = f"PC Chair verdict: {positioning_verdict} ({sum(vals)}/10)."
        out[dim] = block
    return out


def test_prompt_files_load_and_render_safely_with_latex_braces() -> None:
    forbidden_leaks = (
        "One Order, Many Queries",
        "MovieLens",
        "BEIR",
        "McSherry",
        "Najork",
        "Nordberg",
        "PLAIN-634",
        "PLAIN-3131",
        "SeedSequence(20271213)",
        "5c38ec7c405e",
        "NumPy 2.5.4",
        "46,416",
        "120,720",
        "592,958",
        "154/135",
        "bge-small-en-v1.5",
        "Sign64",
        "ITQ64",
        "NFCorpus",
        "SciFact",
        "7.31%",
        "0.406 pp",
    )
    for key in PROMPT_FILENAMES:
        text = load_prompt_text(key)
        assert len(text) > 1000
        for leak in forbidden_leaks:
            assert leak not in text, f"Forbidden specimen leak {leak!r} found in {key}"

    # Unified single-call prompt suite stays compact (much smaller than legacy 93 KB 2-step prompts)
    uni_sys_raw = load_prompt_text("rubric_system")
    uni_usr_raw = load_prompt_text("rubric_user")
    assert len(uni_sys_raw) + len(uni_usr_raw) < 38000
    assert len(rubric_prompt_digest()) == 12

    latex_body = (
        "Abstract\nWe compute $\\mathcal{F}_\\epsilon$ via $\\frac{\\gamma}{2}$ "
        "and test literal {paper_text} and {novelty_context} tokens safely."
    )
    uni_sys, uni_usr = render_unified_rubric_prompts(latex_body, use_vision=True)
    assert "Unified Calibrated Forensic Evaluation" in uni_sys
    assert "Exogenous Necessity vs. Endogenous Toy Puzzle" in uni_sys
    assert "Causal / Generative Mechanism vs. Retrospective Accounting" in uni_sys
    assert "Anti-Decomposition Bias" in uni_sys
    assert "Honest-Boundary Protection" in uni_sys
    assert "Anti-Hindsight" in uni_sys
    assert "Minimal Canonical Protection" in uni_sys
    assert "Static-Accounting Cap" in uni_sys
    assert "SINGLE-LOCUS GUARD" in uni_sys
    assert "Cross-Subfield Pioneer" in uni_sys
    assert "Macro-Field Pioneer" in uni_sys
    assert "Benchmark Novelty Ruler" in uni_sys
    assert "Anti-Simplicity-Bias" in uni_sys
    assert "Default Baseline = 0" in uni_sys
    assert "Single-Locus" in uni_sys
    assert "novelty_penalties" in uni_usr
    assert "benchmark_axes" in uni_usr
    assert "ATTACHED VISUAL PAGES:" in uni_usr
    assert "\\mathcal{F}_\\epsilon" in uni_usr
    assert "literal {paper_text} and {novelty_context}" in uni_usr

    nov_sys, nov_usr = render_novelty_prompts(latex_body, use_vision=True)
    assert "0-10 Innovation Ruler" in nov_sys
    assert "Benchmark Novelty Ruler" in nov_sys
    assert "Exogenous Necessity vs. Endogenous Toy Puzzle" in nov_sys
    assert "Anti-Decomposition Bias" in nov_sys
    assert "Honest-Boundary Protection" in nov_sys
    assert "Anti-Hindsight" in nov_sys
    assert "Minimal Canonical Protection" in nov_sys
    assert "Shock Value" in nov_sys
    assert "Cross-Subfield Pioneer" in nov_sys
    assert "Macro-Field Pioneer" in nov_sys
    assert "DISCRETIONARY NOVELTY PENALTIES" in nov_sys
    assert "Anti-Simplicity-Bias" in nov_sys
    assert "Default Baseline = 0" in nov_sys
    assert "Single-Locus Penalty" in nov_sys
    assert "novelty_penalties" in nov_usr
    assert "benchmark_axes" in nov_usr
    assert "ATTACHED VISUAL PAGES:" in nov_usr
    assert "\\mathcal{F}_\\epsilon" in nov_usr
    assert "literal {paper_text} and {novelty_context}" in nov_usr

    five_sys, five_usr = render_five_dimensions_prompts(
        latex_body, novelty_context={"total_novelty_score": 10}, use_vision=False
    )
    assert "5 Orthogonal Non-Novelty Dimensions" in five_sys
    assert "Static-Archive Guard" in five_sys
    assert "STATIC-ACCOUNTING CAP" in five_sys
    assert "SINGLE-LOCUS GUARD" in five_sys
    assert "Single-Locus Rule" in five_sys
    assert "Honest-Boundary Protection" in five_sys
    assert "ATTACHED VISUAL PAGES:" not in five_usr
    assert '"total_novelty_score": 10' in five_usr
    assert "\\frac{\\gamma}{2}" in five_usr

    overfit_ban = (
        "POSITIVE SHIELD",
        "7–9 Positive Structural Archetypes",
        "Clean Minimalist Breakthrough",
        "Controlled Falsification",
        "Discretionary Tie-Breaker",
        "Proactive Fair Repair",
        "Auditing f-DP",
        "TransNAR",
        "machine unlearning",
        "Dreamer",
    )
    for key in PROMPT_FILENAMES:
        txt = load_prompt_text(key)
        for banned in overfit_ban:
            assert banned not in txt, f"Overfit rule/anchor {banned!r} still present in {key}"


def test_novelty_validator_routes_gates_and_rejects_inconsistencies() -> None:
    # 1. Route 3 strong positive (constrained-prediction profile: 8/10)
    pos = validate_novelty_payload(
        _novelty_payload(new_scenario=1, insight=1, total_score=8, novelty_tier="T3_Strong_Breakthrough (7-8)")
    )
    assert pos["total_novelty_score"] == 8
    assert pos["novelty_tier"] == "T3_Strong_Breakthrough (7-8)"

    # 1b. Pioneer bonus adds 1-2 points and caps total at 10
    pioneer_capped = validate_novelty_payload(
        _novelty_payload(new_scenario=1, pioneer_bonus=2, total_score=10, novelty_tier="T4_Paradigm_Leap (9-10)")
    )
    assert pioneer_capped["total_novelty_score"] == 10
    with pytest.raises(ValueError, match="pioneer_bonus"):
        validate_novelty_payload(_novelty_payload(pioneer_bonus=3, total_score=10))

    # 1c. Novelty penalties cap deduction at 2 and floor total_novelty_score at 0
    penalized = validate_novelty_payload(
        _novelty_payload(
            new_problem=1,
            new_paradigm=1,
            insight=1,
            new_scenario=0,
            new_algorithm=1,
            penalty_textbook=1,
            penalty_artificial=1,
            penalty_zero_gain=1,
            total_score=2,
            novelty_tier="T1_Incremental_Patch (2-4)",
        )
    )
    assert penalized["novelty_penalties"]["total_deduction"] == 2
    assert penalized["total_novelty_score"] == 2

    floored = validate_novelty_payload(
        _novelty_payload(
            new_problem=0,
            new_paradigm=0,
            insight=0,
            new_scenario=0,
            new_algorithm=1,
            penalty_zero_gain=2,
            total_score=0,
            novelty_tier="T0_Zero_or_AutoSlop (0-1)",
        )
    )
    assert floored["total_novelty_score"] == 0

    with pytest.raises(ValueError, match="novelty_penalties.total_deduction"):
        validate_novelty_payload(_novelty_payload(penalty_textbook=1, penalty_total=2, total_score=8))
    with pytest.raises(ValueError, match="novelty_penalties.total_deduction"):
        validate_novelty_payload(_novelty_payload(penalty_textbook=2, penalty_artificial=1, penalty_total=3, total_score=7))

    # 2. Route 3 negative auto-slop trap (high-polish routine derivation: 0/10)
    neg = validate_novelty_payload(
        _novelty_payload(
            new_problem=0,
            new_paradigm=0,
            insight=0,
            new_scenario=0,
            new_algorithm=0,
            total_score=0,
            novelty_tier="T0_Zero_or_AutoSlop (0-1)",
            mechanical_ab=True,
        )
    )
    assert neg["total_novelty_score"] == 0

    # 3. Route 2 unlocked (Attention Is All You Need: 2+2+2+4=10)
    r2 = validate_novelty_payload(
        _novelty_payload(
            routing_mode="analytical_diagnostic_route",
            new_scenario=None,
            new_algorithm=None,
            field_impact=4,
            gate_b=True,
            total_score=10,
            novelty_tier="T4_Paradigm_Leap (9-10)",
        )
    )
    assert r2["routing_mode"] == "analytical_diagnostic_route"

    # 4. Route 1 benchmark paper (0-10 Benchmark Novelty Ruler: 2+3+2+1+2=10)
    r1 = validate_novelty_payload(_novelty_payload(is_benchmark=True, total_score=8))
    assert r1["routing_mode"] == "fallback_default"
    assert r1["novelty_tier"] == "Benchmark_Default_Route"
    r1_dossier = rubric_to_dossier(
        r1,
        _five_dims_payload(
            {dim: [2, 2, 2, 1, 1] for dim in FIVE_DIM_SUBAXES},
            positioning_verdict="Accept",
        ),
    )
    assert "Benchmark axes: [task_normativity=2/2, metric_discriminability=3/3" in r1_dossier["novelty_and_delta_audit"]
    r1_zero = validate_novelty_payload(
        _novelty_payload(is_benchmark=True, benchmark_scores=(0, 0, 0, 0, 0), total_score=0)
    )
    assert r1_zero["total_novelty_score"] == 0
    with pytest.raises(ValueError, match="does not match benchmark_axes sum"):
        validate_novelty_payload(
            _novelty_payload(is_benchmark=True, benchmark_scores=(2, 3, 2, 1, 2), total_score=8)
        )
    for bad_idx, bad_val in enumerate((3, 4, 3, 2, 3)):
        bad_scores = [0, 0, 0, 0, 0]
        bad_scores[bad_idx] = bad_val
        with pytest.raises(ValueError, match="out of range"):
            validate_novelty_payload(
                _novelty_payload(is_benchmark=True, benchmark_scores=tuple(bad_scores), total_score=bad_val)  # type: ignore[arg-type]
            )

    # 5. Reject Gate A violation in Route 2 (sum 4 < 5)
    bad_gate_a = _novelty_payload(
        routing_mode="analytical_diagnostic_route",
        new_problem=2,
        new_paradigm=1,
        insight=1,
        new_scenario=None,
        new_algorithm=None,
        field_impact=4,
        gate_b=True,
        total_score=8,
        novelty_tier="T3_Strong_Breakthrough (7-8)",
    )
    with pytest.raises(ValueError, match="Gate A"):
        validate_novelty_payload(bad_gate_a)

    # 6. Reject Gate B violation in Route 2
    bad_gate_b = _novelty_payload(
        routing_mode="analytical_diagnostic_route",
        new_scenario=None,
        new_algorithm=None,
        field_impact=3,
        gate_b=False,
        total_score=9,
    )
    with pytest.raises(ValueError, match="gate_b"):
        validate_novelty_payload(bad_gate_b)

    # 7. Reject arithmetic mismatch and bool masquerading as int
    bad_sum = _novelty_payload(total_score=9)
    with pytest.raises(ValueError, match="does not match"):
        validate_novelty_payload(bad_sum)

    bad_bool = _novelty_payload()
    bad_bool["core_axes_preliminary"]["new_problem"]["score"] = True
    with pytest.raises(ValueError, match="integer"):
        validate_novelty_payload(bad_bool)


def test_five_dimensions_validator_and_veto_champion_mapping() -> None:
    strong_5d = validate_five_dimensions_payload(
        _five_dims_payload(
            {
                "methodology": [2, 2, 2, 2, 2],
                "experiments": [2, 2, 2, 2, 2],
                "clarity": [2, 2, 2, 2, 1],
                "veto_resistance": [2, 2, 2, 2, 2],
                "overall": [2, 2, 2, 2, 2],
            },
            evidence_paradigm="hybrid",
            compute_regime="heavy_compute",
            positioning_verdict="Strong Accept",
        )
    )
    assert strong_5d["overall"]["positioning_verdict"] == "Strong_Accept"
    assert strong_5d["clarity"]["total_score"] == 9

    sev, _, champ, _ = derive_fatal_flaw_and_champion(_novelty_payload(), strong_5d)
    assert sev == "none"
    assert champ == "best_paper_caliber"

    # Negative auto-slop trap: Clarity=6, Methodology=5, Experiments=5, Veto=3, Overall=2
    weak_5d = validate_five_dimensions_payload(
        _five_dims_payload(
            {
                "methodology": [2, 0, 1, 1, 1],
                "experiments": [1, 0, 2, 0, 2],
                "clarity": [1, 1, 2, 2, 0],
                "veto_resistance": [0, 1, 1, 0, 1],
                "overall": [0, 1, 0, 1, 0],
            },
            compute_regime="light_or_medium_compute",
            positioning_verdict="Reject",
            primary_veto_risks=["Moot uniform-key premise; over-formalized incremental note"],
        )
    )
    weak_nov = validate_novelty_payload(
        _novelty_payload(
            new_problem=0,
            new_paradigm=0,
            insight=0,
            new_scenario=0,
            new_algorithm=0,
            total_score=0,
            novelty_tier="T0_Zero_or_AutoSlop (0-1)",
            mechanical_ab=True,
        )
    )
    w_sev, _, w_champ, _ = derive_fatal_flaw_and_champion(weak_nov, weak_5d)
    assert w_sev == "major"
    assert w_champ == "none"

    # Enforce generalization bonus bounds (0/1 each, capped at 10) and reject sum mismatch
    gen_5d = validate_five_dimensions_payload(
        _five_dims_payload(
            {
                "methodology": [2, 2, 2, 1, 1],
                "experiments": [2, 2, 1, 2, 1],
                "clarity": [2, 2, 2, 1, 1],
                "veto_resistance": [2, 2, 2, 1, 1],
                "overall": [2, 2, 1, 2, 1],
            },
            cross_arch_or_scale_bonus=1,
            cross_domain_dataset_bonus=1,
        )
    )
    assert gen_5d["experiments"]["total_score"] == 10

    bad_gen = copy.deepcopy(gen_5d)
    bad_gen["experiments"]["generalization_bonus"]["cross_arch_or_scale_bonus"] = 2
    with pytest.raises(ValueError, match="cross_arch_or_scale_bonus"):
        validate_five_dimensions_payload(bad_gen)

    bad_5d = copy.deepcopy(strong_5d)
    bad_5d["methodology"]["total_score"] = 9
    with pytest.raises(ValueError, match="does not match"):
        validate_five_dimensions_payload(bad_5d)


class _ScriptedRubricPipelineEval(BaseOfflineEvaluator):
    """Deterministic evaluator simulating v4_rubric (Step 1+2), Stage B, and Stage C."""

    provider = "test"
    model = "rubric-mock"
    supports_vision = True

    def __init__(self, *, fail_first_novelty_once: bool = False) -> None:
        self.fail_first_novelty_once = fail_first_novelty_once
        self.calls: list[str] = []

    def _classify(self, prompt: str) -> str:
        if "STRONG_CAND_TOK" in prompt:
            return "strong_cand"
        if "AUTOSLOP_CAND_TOK" in prompt:
            return "slop_cand"
        if "ORAL_PEER_TOK" in prompt:
            return "oral"
        return "poster"

    def complete_json(self, system_prompt: str, user_prompt: str, **kwargs) -> EvalResponse:
        def _nov_for(kind: str) -> dict[str, Any]:
            if kind == "strong_cand":
                return _novelty_payload(total_score=10, core_claim="Anonymous breakthrough method.")
            if kind == "slop_cand":
                return _novelty_payload(
                    new_problem=0,
                    new_paradigm=0,
                    insight=0,
                    new_scenario=0,
                    new_algorithm=0,
                    total_score=0,
                    novelty_tier="T0_Zero_or_AutoSlop (0-1)",
                    mechanical_ab=True,
                    core_claim="Routine tie-break variance formula over existing metrics.",
                    verdict="High-polish mathematical triviality.",
                )
            if kind == "oral":
                return _novelty_payload(
                    new_scenario=1,
                    new_algorithm=2,
                    total_score=9,
                    novelty_tier="T4_Paradigm_Leap (9-10)",
                    core_claim="Strong oral peer breakthrough.",
                )
            return _novelty_payload(
                new_problem=1,
                new_paradigm=1,
                insight=1,
                new_scenario=1,
                new_algorithm=1,
                total_score=5,
                novelty_tier="T2_Solid_Research (5-6)",
                core_claim="Solid accepted poster contribution.",
            )

        def _five_for(kind: str) -> dict[str, Any]:
            if kind == "strong_cand":
                return _five_dims_payload(
                    {
                        "methodology": [2, 2, 2, 2, 2],
                        "experiments": [2, 2, 2, 2, 2],
                        "clarity": [2, 2, 2, 2, 1],
                        "veto_resistance": [2, 2, 2, 2, 2],
                        "overall": [2, 2, 2, 2, 2],
                    },
                    positioning_verdict="Strong_Accept",
                )
            if kind == "slop_cand":
                return _five_dims_payload(
                    {
                        "methodology": [2, 0, 1, 1, 1],
                        "experiments": [1, 0, 2, 0, 2],
                        "clarity": [1, 1, 2, 2, 0],
                        "veto_resistance": [0, 1, 0, 0, 1],
                        "overall": [0, 1, 0, 1, 0],
                    },
                    compute_regime="light_or_medium_compute",
                    positioning_verdict="Reject",
                    primary_veto_risks=["Fatal premise & auto-slop triviality trap"],
                )
            if kind == "oral":
                return _five_dims_payload(
                    {
                        "methodology": [2, 2, 2, 2, 1],
                        "experiments": [2, 2, 2, 2, 2],
                        "clarity": [2, 2, 2, 2, 2],
                        "veto_resistance": [2, 2, 2, 2, 1],
                        "overall": [2, 2, 2, 2, 1],
                    },
                    positioning_verdict="Strong_Accept",
                )
            return _five_dims_payload(
                {
                    "methodology": [1, 2, 1, 2, 1],
                    "experiments": [1, 1, 2, 1, 1],
                    "clarity": [2, 1, 2, 1, 1],
                    "veto_resistance": [2, 1, 2, 1, 2],
                    "overall": [1, 1, 1, 2, 2],
                },
                positioning_verdict="Accept",
            )

        if "Unified Calibrated Forensic Evaluation" in system_prompt:
            self.calls.append("unified_rubric")
            kind = self._classify(user_prompt)
            if self.fail_first_novelty_once:
                self.fail_first_novelty_once = False
                bad_uni = {"novelty": _novelty_payload(total_score=7), "five_dimensions": _five_for(kind)}
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=bad_uni)
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={"novelty": _nov_for(kind), "five_dimensions": _five_for(kind)},
                metadata={"vision_used": bool(kwargs.get("image_paths"))},
            )

        if "Novelty & Intellectual Insight" in system_prompt:
            self.calls.append("novelty")
            if self.fail_first_novelty_once:
                self.fail_first_novelty_once = False
                # Deliberately return invalid arithmetic to verify retry recovery
                bad = _novelty_payload(total_score=7)
                return EvalResponse(model=self.model, provider=self.provider, raw_text="{}", parsed=bad)
            kind = self._classify(user_prompt)
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed=_nov_for(kind),
                metadata={"vision_used": bool(kwargs.get("image_paths"))},
            )

        if "5 Orthogonal Non-Novelty Dimensions" in system_prompt:
            self.calls.append("five_dims")
            # Confirm upstream novelty JSON was injected into {novelty_context}
            assert '"total_novelty_score":' in user_prompt
            kind = self._classify(user_prompt)
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed=_five_for(kind),
                metadata={"vision_used": bool(kwargs.get("image_paths"))},
            )

        if "Advocate + Skeptic head-to-head comparison" in user_prompt:
            self.calls.append("stage_c")
            text_a = user_prompt.split("[Paper_B]", 1)[0]
            cand_in_a = "STRONG_CAND_TOK" in text_a or "AUTOSLOP_CAND_TOK" in text_a
            is_strong = "STRONG_CAND_TOK" in user_prompt
            if is_strong:
                winner = "A" if cand_in_a else "B"
                margin = 3 if cand_in_a else -3
            else:
                winner = "B" if cand_in_a else "A"
                margin = -3 if cand_in_a else 3
            return EvalResponse(
                model=self.model,
                provider=self.provider,
                raw_text="{}",
                parsed={
                    "advocate_A": "Strong point A",
                    "advocate_B": "Strong point B",
                    "skeptic_A": "Check A",
                    "skeptic_B": "Check B",
                    "winner": winner,
                    "margin_A_minus_B": margin,
                    "verdict_reason": "Clear technical separation",
                },
            )

        # Stage B ranking: rank using the rendered Rubric Scorecard
        self.calls.append("stage_b")
        blocks = re.findall(r"### \[(Paper_\d+)\](.*?)(?=### \[Paper_|\Z)", user_prompt, flags=re.S)
        scored: list[tuple[int, str]] = []
        for aid, body in blocks:
            m = re.search(r"Overall (\d+)/10", body)
            ov = int(m.group(1)) if m else 5
            scored.append((ov, aid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        ranked = [aid for _, aid in scored]
        rel = {aid: round(2.0 + 0.7 * ov, 2) for ov, aid in scored}
        return EvalResponse(
            model=self.model,
            provider=self.provider,
            raw_text="{}",
            parsed={
                "ranking": ranked,
                "rankings": {"overall": ranked},
                "relative_scores": rel,
                "brief_rationales": {aid: f"Overall={ov}/10" for ov, aid in scored},
            },
        )


def test_rubric_retry_cache_and_ranking_v4_dimensions(tmp_path: Path) -> None:
    ckpt = CheckpointStore(tmp_path / "rubric_ckpt.jsonl")
    ev = _ScriptedRubricPipelineEval(fail_first_novelty_once=True)

    # Default single-call unified mode: retry recovers from invalid novelty sum and caches result
    res1 = evaluate_paper_rubric("p1", "STRONG_CAND_TOK body", ev, checkpoint=ckpt)
    assert res1 is not None
    assert "calibration_note" in res1
    assert res1["scores"]["novelty"] == 10
    assert res1["scores"]["overall"] == 10
    assert ev.calls == ["unified_rubric", "unified_rubric"]

    # Cache hit skips LLM calls
    res2 = evaluate_paper_rubric("p1", "STRONG_CAND_TOK body", ev, checkpoint=ckpt)
    assert res2 == res1
    assert ev.calls == ["unified_rubric", "unified_rubric"]

    # Stage A + Stage B integration with v4_rubric uses all 6 DIMENSIONS_V2 (with veto_resistance)
    d_cand = extract_dossier("cand", "# [Paper_01]\n\nSTRONG_CAND_TOK body", ev, checkpoint=ckpt, prompt_version=RUBRIC_PROMPT_VERSION)
    d_ref = extract_dossier("ref1", "# [Paper_02]\n\nPOSTER_PEER_TOK body", ev, checkpoint=ckpt, prompt_version=RUBRIC_PROMPT_VERSION)
    rendered = d_cand.render_for_comparison("Paper_01")
    assert "Calibrated Rubric Scorecard (0-10):" in rendered
    assert "Novelty 10/10" in rendered
    assert "Verdict=Strong_Accept" in rendered

    rk = run_comparative_ranking(
        d_cand, [d_ref], ev, n_permutations=2, seed=42, checkpoint=ckpt, prompt_version=RUBRIC_PROMPT_VERSION
    )
    assert tuple(rk.dim_percentiles.keys()) == DIMENSIONS_V2
    assert rk.dim_percentiles["overall"] == pytest.approx(1.0)
    assert rk.dim_percentiles["veto_resistance"] == pytest.approx(1.0)


def _make_peer_pool(root: Path) -> Path:
    refs_dir = root / "refs"
    refs_dir.mkdir(exist_ok=True)
    topics = [
        "kv cache eviction token compression autoregressive generation",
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
    prov = {}
    for i, top in enumerate(topics):
        tier = "oral" if i < 2 else "poster"
        marker = "ORAL_PEER_TOK" if tier == "oral" else "POSTER_PEER_TOK"
        fname = f"peer_{i:02d}.pdf"
        _make_pdf(
            refs_dir / fname,
            f"Abstract\n{marker} transformer attention quantization kernel latency {top} evaluation.\n\n"
            f"1 Introduction\n{marker} transformer attention quantization {top} evaluation.",
        )
        prov[fname] = {
            "paper_id": f"peer_{i:02d}",
            "title": f"Peer {i:02d}: {top}",
            "tier": tier,
            "provenance": "official_proceedings",
        }
    (refs_dir / "peer_provenance.json").write_text(json.dumps(prov), encoding="utf-8")
    return refs_dir


def test_cross_validation_positive_vs_negative_evaluate_v4_rubric_and_pdf(tmp_path: Path, monkeypatch, capsys) -> None:
    """Legacy v4_rubric CLI evaluate flag is disabled; internal evaluate_paper_rubric API still scores cleanly."""
    strong_pdf = _make_pdf(
        tmp_path / "strong_cand.pdf",
        "Abstract\nSTRONG_CAND_TOK transformer attention quantization kernel latency scaling evaluation.\n\n"
        "1 Introduction\nSTRONG_CAND_TOK transformer attention quantization theorems and benchmarks.",
    )
    slop_pdf = _make_pdf(
        tmp_path / "slop_cand.pdf",
        "Abstract\nAUTOSLOP_CAND_TOK transformer attention quantization kernel latency scaling evaluation.\n\n"
        "1 Introduction\nAUTOSLOP_CAND_TOK transformer attention quantization routine incremental derivation.",
    )
    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--candidate", str(strong_pdf), "--venue", "ICLR", "--prompt-version", "v4_rubric"])
    rc_direct = cli.cmd_evaluate(type("Args", (), {"pipeline": "v2", "prompt_version": "v4_rubric"})())
    assert rc_direct == 2
    assert "Disabled review route" in capsys.readouterr().err

    ev = _ScriptedRubricPipelineEval()
    ckpt = CheckpointStore(tmp_path / "unit_rub.jsonl")
    r_strong = evaluate_paper_rubric("strong", "STRONG_CAND_TOK " + strong_pdf.name, ev, checkpoint=ckpt)
    r_slop = evaluate_paper_rubric("slop", "AUTOSLOP_CAND_TOK " + slop_pdf.name, ev, checkpoint=ckpt)
    assert r_strong["scores"]["novelty"] == 10 and r_slop["scores"]["novelty"] == 0
    assert r_strong["scores"]["mean_6dim"] > r_slop["scores"]["mean_6dim"]


def test_host_subagent_v4_rubric_waves_zero_leak_and_standalone_cli(tmp_path: Path, monkeypatch, capsys) -> None:
    """Standalone 'p-accept rubric' and '--prompt-version v4_rubric' CLI routes are disabled while internal API guards weak/blind."""
    cand_pdf = _make_pdf(
        tmp_path / "secret_cand_v4_filename.pdf",
        "Abstract\nSTRONG_CAND_TOK transformer attention quantization kernel latency scaling evaluation.\n\n"
        "1 Introduction\nSTRONG_CAND_TOK transformer attention quantization theorems and benchmarks.",
    )
    with pytest.raises(SystemExit):
        cli.main(["rubric", "--candidate", str(cand_pdf)])
    assert cli.cmd_rubric(type("Args", (), {})()) == 2
    assert "Disabled review route" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        cli.main(["evaluate", "--candidate", str(cand_pdf), "--venue", "ICLR", "--prompt-version", "v4_rubric"])


def test_v1_rejects_v4_rubric_flag(tmp_path: Path, capsys) -> None:
    cand = _make_pdf(tmp_path / "c.pdf", "Abstract\nTest.")
    with pytest.raises(SystemExit):
        cli.main(
            [
                "evaluate",
                "--candidate",
                str(cand),
                "--venue",
                "ICLR",
                "--pipeline",
                "v1",
                "--prompt-version",
                "v4_rubric",
            ]
        )
    assert cli.cmd_evaluate(type("Args", (), {"pipeline": "v1", "prompt_version": "auto"})()) == 2
    assert "Disabled review route" in capsys.readouterr().err


def test_rubric_vision_fallback_and_no_blind_markdown(tmp_path: Path, monkeypatch, capsys) -> None:
    class _VisionFallbackEval(_ScriptedRubricPipelineEval):
        def complete_json(self, system_prompt: str, user_prompt: str, **kwargs) -> EvalResponse:
            resp = super().complete_json(system_prompt, user_prompt, **kwargs)
            self.supports_vision = False
            resp.metadata["vision_used"] = False
            return resp

    img = tmp_path / "page_m1.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0dummy")
    ckpt = CheckpointStore(tmp_path / "vis_fb.jsonl")
    ev = _VisionFallbackEval()
    res = evaluate_paper_rubric("p_vis", "STRONG_CAND_TOK body", ev, checkpoint=ckpt, image_paths=[img])
    assert res is not None and res["usage"]["vision_used"] is False
    res_txt = evaluate_paper_rubric("p_vis", "STRONG_CAND_TOK body", ev, checkpoint=ckpt)
    assert res_txt == res
    assert len(ev.calls) == 1

    md_cand = tmp_path / "sanitized.md"
    md_cand.write_text("# [Paper_01]\n\nSTRONG_CAND_TOK pre-sanitized draft.", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["rubric", "--candidate", str(md_cand), "--no-blind", "--json"])


def test_extract_json_object_preserves_quoted_commas_during_repair() -> None:
    from p_accept.evaluators.base import extract_json_object

    summary = 'Examples: ", ]" and {a,} with a backslash \\,]'
    raw = '{"summary": ' + json.dumps(summary) + ', "scores": [1, 2, ], }'
    expected = {"summary": summary, "scores": [1, 2]}
    assert extract_json_object(raw) == expected
    # An extra closing brace triggers the structural repair pass as well.
    assert extract_json_object(raw + "}") == expected


def test_extract_json_object_repairs_subscores_and_eof_brace_slips() -> None:
    from p_accept.evaluators.base import extract_json_object

    base_obj = {
        "novelty": _novelty_payload(),
        "five_dimensions": _five_dims_payload(
            {
                "methodology": [2, 2, 2, 2, 2],
                "experiments": [2, 2, 2, 2, 2],
                "clarity": [2, 2, 2, 2, 2],
                "veto_resistance": [2, 2, 2, 2, 2],
                "overall": [2, 2, 2, 2, 2],
            }
        ),
    }
    raw = json.dumps(base_obj, separators=(",", ":"))

    # 1. Missing closing brace at EOF (depth=1)
    assert validate_unified_rubric_payload(extract_json_object(raw[:-1])) == validate_unified_rubric_payload(base_obj)

    # 2. Missing closing brace after sub_scores across all 5 dimensions (t16/t39 pattern)
    broken_subscores = raw
    for key in ('"total_score"', '"generalization_bonus"'):
        broken_subscores = broken_subscores.replace("}," + key, "," + key)
    assert broken_subscores.count("{") - broken_subscores.count("}") == 5
    repaired = extract_json_object(broken_subscores)
    assert validate_unified_rubric_payload(repaired) == validate_unified_rubric_payload(base_obj)

    # 3. Stray object wrapper inside sub_scores (t50 pattern: },{"specification_completeness":)
    stray_obj = raw.replace(',"specification_completeness":', ',{"specification_completeness":')
    repaired_stray = extract_json_object(stray_obj)
    assert validate_unified_rubric_payload(repaired_stray) == validate_unified_rubric_payload(base_obj)

    # 4. Genuinely corrupt non-brace syntax still fails cleanly with ValueError
    with pytest.raises(ValueError, match="Invalid JSON object"):
        extract_json_object('{"a": 1, "b": bad_token}')
