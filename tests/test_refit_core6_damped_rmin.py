"""The shipped Core6 calibrator, fed features the way Stage B serves them, keeps E[P] at the training base rate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.fit_v27_calibrators import served_v2
from p_accept.calibration import PriorAdjustedCalibrator
from p_accept.ranking import ComparativeRankResult

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "results" / "v26" / "v26_iclr23_lw_topic_matched_N200_codex_gpt-6.2-sol.json"


def served_features(row: dict) -> dict[str, float]:
    stored = row["features_v2"]
    result = ComparativeRankResult(
        candidate_key=row["paper_id"],
        model="codex:gpt-6.2-sol",
        k_refs=10,
        n_permutations=3,
        dim_percentiles=row["dim_percentiles"],
        dim_mean_ranks={},
        pl_theta_candidate=0.0,
        pl_margin=stored["pl_margin"],
        rel_score_candidate=0.0,
        rel_score_ref_mean=0.0,
        rel_score_ref_std=1.0,
        rel_score_z=stored["rel_score_z"],
        perm_std_overall=0.0,
        champion_delta=stored["champion_delta"],
        veto_delta=stored["veto_delta"],
    )
    return result.feature_dict_v2()


def test_offline_features_match_stage_b_without_mutating_the_cache() -> None:
    for row in json.loads(TRAINING.read_text(encoding="utf-8"))["rows"]:
        original = row["features_v2"].copy()
        assert served_v2(row["features_v2"]) == served_features(row)
        assert row["features_v2"] == original


@pytest.mark.parametrize("filename", ["calibration_weights.json", "calibration_weights_v2_codex_gpt-6.2-sol.json"])
def test_shipped_core6_mean_prediction_matches_training_base_rate(filename: str) -> None:
    rows = json.loads(TRAINING.read_text(encoding="utf-8"))["rows"]
    cal = PriorAdjustedCalibrator.load(ROOT / "configs" / filename)
    X = np.array([[served_features(row)[name] for name in cal.feature_names] for row in rows])
    y = np.array([row["y_accept"] for row in rows])

    probabilities = cal.predict_proba(X, cal.train_prevalence)

    assert len(rows) == 200 and cal.train_prevalence == pytest.approx(y.mean())
    assert abs(probabilities.mean() - y.mean()) < 0.005
