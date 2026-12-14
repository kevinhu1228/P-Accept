"""Unit and integration tests for symmetric Borda, Firth calibration, unlearning, screening, and SRSWOR Stage C."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, logit

from p_accept.blind import _strip_terminal_sections
from p_accept.calibration import (
    DEFAULT_BORDA_DENOM,
    MinMarginalScreener,
    MonotoneBordaCalibrator,
    ProvenanceUnlearningDAG,
    bayes_optimal_decision,
    classify_positioning,
    compute_paired_bridge_offset,
    expected_calibration_error,
)
from p_accept.dossier import TechnicalDossier, extract_dossier, validate_dossier_payload
from p_accept.evaluators.base import BaseOfflineEvaluator, CheckpointStore, EvalResponse
from p_accept.ranking import (
    DIMENSIONS,
    DirectPairwiseResult,
    _head_tail_excerpt,
    compute_symmetric_borda,
    exact_hypergeometric_ci,
    run_comparative_ranking,
    run_direct_pairwise_verification,
    select_pairwise_anchors,
    summarize_stage_c,
)
from p_accept.report import format_report_markdown


def test_symmetric_borda_and_sufficient_statistics_compression() -> None:
    pcts = {
        "novelty": 0.9,
        "methodology": 0.8,
        "experiments": 0.6,
        "clarity": 0.7,
        "veto_resistance": 0.85,
        "overall": 0.8,
    }
    res = compute_symmetric_borda(pcts, dims=DIMENSIONS, k_refs=10, n_perms=3)
    assert res.bin_denom == 180
    expected_num = int(round(sum(pcts.values()) / 6.0 * 180))
    assert res.bin_num == expected_num
    assert res.mean_score == pytest.approx(expected_num / 180.0, abs=1e-12)

    rng = np.random.default_rng(7)
    scores = np.round(rng.uniform(0.0, 1.0, size=120) * 180) / 180.0
    y = (scores > 0.5).astype(int)
    cal_raw = MonotoneBordaCalibrator.fit(scores, y, denom=180, mode="firth")
    xg, n_k, a_k = MonotoneBordaCalibrator.build_sufficient_stats(scores, y, denom=180)
    cal_ss = MonotoneBordaCalibrator.from_sufficient_stats(xg, n_k, a_k, denom=180, mode="firth")
    assert cal_raw.b == pytest.approx(cal_ss.b, abs=1e-12)
    assert cal_raw.s == pytest.approx(cal_ss.s, abs=1e-12)


def test_firth_analytical_gradient_and_complete_separation_finiteness() -> None:
    from p_accept.calibration import _fisher_info_inv, _solve_firth_from_stats

    rng = np.random.default_rng(19)
    scores = np.linspace(0.05, 0.95, 50)
    y = (rng.uniform(0.0, 1.0, size=50) < expit(-1.5 + 3.5 * scores)).astype(int)
    xg, n_k, a_k = MonotoneBordaCalibrator.build_sufficient_stats(scores, y, denom=180)
    mask = n_k > 0
    x_act, ng, ag = xg[mask], n_k[mask], a_k[mask]

    def _firth_val_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, s = float(params[0]), float(params[1])
        z = b + s * x_act
        ll = float(np.sum(ng * np.logaddexp(0.0, z) - ag * z))
        pr = expit(z)
        wt = np.maximum(ng * pr * (1.0 - pr), 1e-15)
        i00 = float(np.sum(wt))
        i01 = float(np.sum(wt * x_act))
        i11 = float(np.sum(wt * x_act * x_act))
        det = i00 * i11 - i01 * i01
        h = wt * ((i11 - 2.0 * i01 * x_act + i00 * x_act * x_act) / det)
        score = (ng * pr - ag) + h * (pr - 0.5)
        return ll - 0.5 * math.log(det), np.array([float(np.sum(score)), float(np.sum(score * x_act))])

    eps = 1e-6
    for p0 in (np.array([-1.2, 2.5]), np.array([-2.1, 4.3])):
        _, g_ana = _firth_val_grad(p0)
        g_num = np.zeros(2)
        for j in range(2):
            dp = np.zeros(2)
            dp[j] = eps
            f_plus, _ = _firth_val_grad(p0 + dp)
            f_minus, _ = _firth_val_grad(p0 - dp)
            g_num[j] = (f_plus - f_minus) / (2.0 * eps)
        assert np.max(np.abs(g_ana - g_num)) < 1e-8

    # Complete separation must produce strictly finite Firth parameters and bounded interior probabilities.
    sep_scores = np.linspace(0.0, 1.0, 30)
    sep_y = (sep_scores >= 0.5).astype(int)
    cal_sep = MonotoneBordaCalibrator.fit(sep_scores, sep_y, denom=180, mode="firth")
    assert cal_sep.separated is True
    assert cal_sep.converged is True
    assert math.isfinite(cal_sep.b) and 0.0 < cal_sep.s < 50.0
    p_sep = cal_sep.predict_proba(sep_scores)
    assert np.all((p_sep > 0.0) & (p_sep < 1.0))


def test_exact_candidate_and_reference_dag_unlearning(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    n = 150
    scores = np.clip(rng.uniform(0.0, 1.0, size=n), 0.0, 1.0)
    scores = np.rint(scores * 180) / 180.0
    y = (rng.uniform(0.0, 1.0, size=n) < expit(-1.6 + 3.6 * scores)).astype(int)

    cal_full = MonotoneBordaCalibrator.fit(scores, y, denom=180, mode="firth")
    forget_idx = np.arange(0, 30)
    keep_idx = np.arange(30, n)

    cal_unlearned = cal_full.unlearn_candidates(scores[forget_idx], y[forget_idx])
    cal_scratch = MonotoneBordaCalibrator.fit(scores[keep_idx], y[keep_idx], denom=180, mode="firth")
    assert abs(cal_unlearned.b - cal_scratch.b) == pytest.approx(0.0, abs=1e-10)
    assert abs(cal_unlearned.s - cal_scratch.s) == pytest.approx(0.0, abs=1e-10)

    loo = cal_full.exact_loo_sensitivity(scores[:20], target_prior=0.25)
    assert 0.0 <= loo["max_prob_shift"] < 0.05

    # Persistence round-trip
    wpath = tmp_path / "weights.json"
    cal_full.save(wpath)
    cal_reloaded = MonotoneBordaCalibrator.load(wpath)
    np.testing.assert_allclose(cal_full.predict_proba(scores, target_prior=0.25), cal_reloaded.predict_proba(scores, target_prior=0.25), atol=1e-12)

    # Provenance DAG reference unlearning matches full from-scratch retraining identically
    dag = ProvenanceUnlearningDAG(denom=180, mode="firth")
    ref_map = {f"c{i}": [f"r{i % 5}", f"r{(i + 1) % 5}", f"r{(i + 2) % 5}"] for i in range(40)}
    score_map = {f"c{i}": float(scores[i]) for i in range(40)}
    y_map = {f"c{i}": int(y[i]) for i in range(40)}
    for cid in score_map:
        dag.register_candidate(cid, y_accept=y_map[cid], ref_ids=ref_map[cid], borda_mean=score_map[cid])

    recomputed = {"r5_replacement": "r99"}

    def _recompute(cid: str, remaining_refs: list[str]) -> tuple[list[str], float]:
        new_refs = remaining_refs + [recomputed["r5_replacement"]]
        new_score = round(min(1.0, score_map[cid] + 1.0 / 180.0), 6)
        score_map[cid] = new_score
        ref_map[cid] = new_refs
        return new_refs, new_score

    out = dag.unlearn_reference("r0", _recompute)
    assert out["affected_count"] == sum(1 for cid in score_map if cid in out["affected_ids"]) and out["affected_count"] > 0

    scratch_scores = np.array([score_map[f"c{i}"] for i in range(40)], dtype=float)
    scratch_ys = np.array([y_map[f"c{i}"] for i in range(40)], dtype=int)
    cal_dag_scratch = MonotoneBordaCalibrator.fit(scratch_scores, scratch_ys, denom=180, mode="firth")
    assert out["calibrator"].b == pytest.approx(cal_dag_scratch.b, abs=1e-10)
    assert out["calibrator"].s == pytest.approx(cal_dag_scratch.s, abs=1e-10)


def test_paired_bridge_prior_transfer_and_shipped_n400_weights() -> None:
    root = Path(__file__).resolve().parents[1]
    shipped_path = root / "configs" / "calibration_weights.json"
    cal = MonotoneBordaCalibrator.load(shipped_path)
    n400 = json.loads((root / "results" / "v2" / "v2_iclr23_cal_N400_codex_gpt-6.2-sol.json").read_text(encoding="utf-8"))
    rows = n400["rows"]
    scores = np.array([compute_symmetric_borda(r["dim_percentiles"], dims=DIMENSIONS).mean_score for r in rows])
    ys = np.array([int(r["y_accept"]) for r in rows])

    assert int(cal.n_counts.sum()) == 400 and int(cal.a_counts.sum()) == 163
    assert cal.train_prevalence == pytest.approx(ys.mean(), abs=1e-6)
    p_train = cal.predict_proba(scores, target_prior=cal.train_prevalence)
    assert abs(float(np.mean(p_train)) - float(ys.mean())) < 0.005
    assert expected_calibration_error(ys, p_train) < 0.06

    # Monotone prior-odds shift
    p_strict = cal.predict_proba(scores, target_prior=0.18)
    p_lenient = cal.predict_proba(scores, target_prior=0.45)
    assert np.all(p_strict < p_train) and np.all(p_lenient > p_train)

    # Closed-form paired bridge shift
    delta = compute_paired_bridge_offset(scores[:50], scores[:50] - 0.08)
    assert delta == pytest.approx(-0.08, abs=1e-12)
    pred = cal.predict_with_ci(0.75, target_prior=0.25, perm_std=0.04, n_permutations=3)
    assert 0.0 < pred["ci_low"] < pred["p_accept"] < pred["ci_high"] < 1.0
    assert pred["positioning"]["label"] in {
        "Reject", "Borderline Reject", "Borderline Accept", "Accept", "Strong Accept"
    }
    assert bayes_optimal_decision(pred["p_accept"])["decision"] in (0, 1)


def test_min_marginal_screener_zero_flip_and_regret_bound() -> None:
    screener_exact = MinMarginalScreener(b=-1.87, s=4.01, prior_shift=0.0, c_fp=1.0, c_fn=1.0, epsilon=0.0)
    rng = np.random.default_rng(9)
    for _ in range(100):
        vals = rng.uniform(0.0, 1.0, size=6)
        full_p = float(expit(-1.87 + 4.01 * float(np.mean(vals))))
        full_dec = 1 if full_p > 0.5 else 0
        for t in range(1, 7):
            cert = screener_exact.evaluate_prefix(vals[:t].tolist(), 6)
            assert cert.p_lo <= full_p + 1e-12 and full_p <= cert.p_hi + 1e-12
            if cert.can_stop:
                assert cert.decision == full_dec
                assert cert.worst_case_regret == 0.0

    screener_eps = MinMarginalScreener(b=-1.87, s=4.01, prior_shift=0.0, c_fp=1.0, c_fn=1.0, epsilon=0.05)
    cert_eps = screener_eps.evaluate_prefix([0.9, 0.9, 0.85], 6)
    if cert_eps.can_stop:
        assert cert_eps.worst_case_regret <= 0.05 + 1e-12


def test_srswor_anchors_stage_c_hypergeometric_coverage_and_ordering() -> None:
    keys = [f"ref_{i:02d}" for i in range(1, 11)]
    bmap = {k: f"body {k}" for k in keys}
    a1 = [k for k, _ in select_pairwise_anchors(keys, bmap, n_anchors=3, seed=42)]
    a2 = [k for k, _ in select_pairwise_anchors(keys, bmap, n_anchors=3, seed=42)]
    assert a1 == a2 and len(a1) == 3 and len(set(a1)) == 3

    # Exact 66-state trinomial multivariate hypergeometric coverage for K=10, a=3, alpha=0.10
    import itertools

    k_tot, a_draw, alpha = 10, 3, 0.10
    min_cov = 1.0
    for pop0 in range(k_tot + 1):
        for pop_h in range(k_tot - pop0 + 1):
            pop1 = k_tot - pop0 - pop_h
            q_true = (2 * pop1 + pop_h) / float(2 * k_tot)
            pop = [0.0] * pop0 + [0.5] * pop_h + [1.0] * pop1
            cov = 0
            total = math.comb(k_tot, a_draw)
            for samp in itertools.combinations(pop, a_draw):
                ci = exact_hypergeometric_ci(samp, k_tot, alpha=alpha)
                if ci["ci_low"] - 1e-12 <= q_true <= ci["ci_high"] + 1e-12:
                    cov += 1
            min_cov = min(min_cov, cov / total)
    assert min_cov >= 1.0 - alpha - 1e-12

    summary = summarize_stage_c([1.0, 0.5, 0.0], 10, alpha=0.10)
    assert summary["q_hat"] == pytest.approx(0.5)
    assert summary["var_hat"] == pytest.approx((1.0 - 0.3) * 0.25 / 3.0)
    assert summary["n_total_states"] == 66


def test_strict_dossier_validation_and_excerpt_stripping(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_dossier_payload({"research_area": "ML"}, prompt_version="v3_full_veto")
    with pytest.raises(ValueError):
        validate_dossier_payload(
            {
                "research_area": "ML",
                "novelty_and_delta_audit": "x",
                "methodology_and_soundness_audit": "x",
                "full_evaluation_and_visual_audit": "x",
                "writing_and_presentation_audit": "x",
                "fatal_flaw_severity": "catastrophic",
                "fatal_flaw_reason": "x",
                "champion_strength": "solid",
                "champion_reason": "x",
                "key_strengths": ["a"],
                "key_weaknesses_and_gaps": ["b"],
            },
            prompt_version="v3_full_veto",
        )

    body = "a" * 15000 + "\n4 Experiments\n" + "e" * 19000 + "\nConclusion"
    blind_text = "# [Paper_01]\n" + body + "\n8\nREFERENCES\n" + "r" * 22000
    assert _head_tail_excerpt(blind_text) == body
    strip_body = "Main-body evidence.\n" * 30
    assert _strip_terminal_sections(strip_body + "R E F E R E N C E S\nBack matter.") == strip_body.strip()


def test_end_to_end_ranking_borda_stage_c_and_report(tmp_path: Path) -> None:
    ckpt = CheckpointStore(tmp_path / "cache.jsonl")
    valid_dossier = {
        "research_area": "ML Systems",
        "novelty_and_delta_audit": "Novel contribution",
        "methodology_and_soundness_audit": "Sound derivations",
        "full_evaluation_and_visual_audit": "Strong benchmarks",
        "writing_and_presentation_audit": "Clear prose",
        "fatal_flaw_severity": "minor",
        "fatal_flaw_reason": "Minor missing ablation",
        "champion_strength": "solid",
        "champion_reason": "Strong practical speedup",
        "key_strengths": ["Fast kernel"],
        "key_weaknesses_and_gaps": ["Need larger sweep"],
    }

    class _DossierEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            return EvalResponse(model="m1", provider="mock", raw_text="{}", parsed=dict(valid_dossier))

    d_c = extract_dossier("cand", "# [Paper_01]\n\nCandidate text.", _DossierEval(), checkpoint=ckpt)
    refs = [TechnicalDossier(f"ref_{i}", "m1", dict(valid_dossier)) for i in range(4)]

    class _RankEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            ids = [f"Paper_{i:02d}" for i in range(1, 6)]
            if "OVERALL MERIT" in user_prompt:
                return EvalResponse(
                    model="m1",
                    provider="mock",
                    raw_text="{}",
                    parsed={
                        "ranking": ids,
                        "relative_scores": {aid: 9.0 - i for i, aid in enumerate(ids)},
                        "brief_rationales": {aid: "Ranked" for aid in ids},
                    },
                )
            return EvalResponse(model="m1", provider="mock", raw_text="{}", parsed={"ranking": ids})

    rk = run_comparative_ranking(d_c, refs, _RankEval(), n_permutations=2, seed=42, prompt_version="v3_full_veto")
    assert rk.ref_ordered_keys == sorted(rk.ref_mean_ranks_overall.keys(), key=lambda k: (rk.ref_mean_ranks_overall[k], k))

    class _PwEval(BaseOfflineEvaluator):
        provider, model = "mock", "m1"

        def complete_json(self, system_prompt, user_prompt, **kwargs):
            cand_first = user_prompt.index("CAND_BODY") < user_prompt.index("REF0")
            return EvalResponse(
                model="m1",
                provider="mock",
                raw_text="{}",
                parsed={
                    "advocate_A": "a", "advocate_B": "b", "skeptic_A": "s", "skeptic_B": "s",
                    "winner": "A" if cand_first else "B",
                    "margin_A_minus_B": 2 if cand_first else -2,
                    "verdict_reason": "Clear advantage",
                },
            )

    pw = run_direct_pairwise_verification(
        "cand", "# [Paper_01]\n\nCAND_BODY", [("ref_0", "# [Paper_02]\n\nREF0")], _PwEval(), k_refs=4, checkpoint=ckpt
    )
    assert pw.pw_win_rate == pytest.approx(1.0)
    assert 0.0 <= pw.ci_low <= pw.pw_win_rate <= pw.ci_high <= 1.0

    cal_pred = MonotoneBordaCalibrator.load(Path(__file__).resolve().parents[1] / "configs" / "calibration_weights.json").predict_with_ci(
        rk.borda_mean, target_prior=0.25
    )
    md = format_report_markdown("draft.pdf", "ICLR", rk, cal_pred, d_c.dossier, pairwise_res=pw)
    assert "Calibrated Observable" in md
    assert "Independent SRSWOR Channel" in md
