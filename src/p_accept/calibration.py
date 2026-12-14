"""Convex sufficient-statistic calibration, exact unlearning, B-TreeWM screening, and Bayes decisions.

Implements Stage D probability calibration via a two-parameter monotone logistic model fitted on
discrete symmetric Borda sufficient statistics (Firth-Jeffreys penalized likelihood by default,
always finite under complete separation), closed-form paired protocol-bridge alignment,
exact (epsilon=0, delta=0) candidate & dependency-DAG reference unlearning, and certified
min-marginal anytime early stopping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from scipy import optimize, stats
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

DEFAULT_BORDA_DENOM: int = 180

POSITIONING_TIERS: tuple[dict[str, Any], ...] = (
    {
        "key": "reject",
        "label": "Reject",
        "short": "Reject",
        "zh": "拒稿风险高",
        "min_llr": float("-inf"),
        "color": "#c0392b",
        "summary": "Substantially below prior-year accepted peers; major technical or empirical rework is recommended before submission.",
    },
    {
        "key": "borderline_reject",
        "label": "Borderline Reject",
        "short": "Borderline Rej.",
        "zh": "边缘拒稿",
        "min_llr": -0.45,
        "color": "#d97706",
        "summary": "Below the typical accepted-peer bar; targeted experiments or stronger technical justification are needed to cross the cutoff.",
    },
    {
        "key": "borderline_accept",
        "label": "Borderline Accept",
        "short": "Borderline Acc.",
        "zh": "边缘录用",
        "min_llr": 0.20,
        "color": "#2563eb",
        "summary": "Right around the venue cutoff; outcome will depend heavily on reviewer assignment and rebuttal execution.",
    },
    {
        "key": "accept",
        "label": "Accept",
        "short": "Accept",
        "zh": "建议录用",
        "min_llr": 0.90,
        "color": "#0d9488",
        "summary": "Comfortably above the venue's typical acceptance bar and competitive against prior-year accepted papers.",
    },
    {
        "key": "strong_accept",
        "label": "Strong Accept",
        "short": "Strong Accept",
        "zh": "强烈推荐录用",
        "min_llr": 1.40,
        "color": "#15803d",
        "summary": "Top-tier standing well above accepted peers (competitive for Oral / Spotlight / Best Paper recognition).",
    },
)


def clip_prob(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    """Clip probabilities symmetrically away from 0 and 1 for stable log/logit evaluation."""
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def bayes_optimal_decision(
    p_accept: float,
    *,
    c_fp: float = 1.0,
    c_fn: float = 1.0,
) -> dict[str, float | int]:
    """Return the minimum-expected-risk binary accept/reject decision for cost ratio (c_fp, c_fn)."""
    if c_fp <= 0.0 or c_fn <= 0.0:
        raise ValueError(f"Bayes costs c_fp and c_fn must be > 0, got ({c_fp}, {c_fn}).")
    p = float(clip_prob(p_accept))
    tau = float(c_fp / (c_fp + c_fn))
    dec = 1 if p > tau else 0
    return {
        "decision": dec,
        "threshold": round(tau, 6),
        "expected_risk_accept": round(c_fp * (1.0 - p), 6),
        "expected_risk_reject": round(c_fn * p, 6),
    }


def classify_positioning(p_accept: float, venue_accept_rate: float) -> dict[str, Any]:
    """Map calibrated observable P(Accept) and venue base rate pi_v to a 5-tier positioning band."""
    p = float(clip_prob(p_accept, eps=1e-4))
    pi_v = float(clip_prob(venue_accept_rate, eps=1e-4))
    llr = float(logit(p) - logit(pi_v))
    lift = float(p / pi_v)
    odds_ratio = float((p / (1.0 - p)) / (pi_v / (1.0 - pi_v)))

    tier = POSITIONING_TIERS[0]
    tier_idx = 0
    for idx, entry in enumerate(POSITIONING_TIERS):
        if llr >= entry["min_llr"]:
            tier = entry
            tier_idx = idx

    cutoffs = {
        entry["key"]: (float(expit(logit(pi_v) + entry["min_llr"])) if np.isfinite(entry["min_llr"]) else 0.0)
        for entry in POSITIONING_TIERS
    }
    return {
        "tier_key": tier["key"],
        "tier_index": tier_idx,
        "label": tier["label"],
        "short_label": tier["short"],
        "label_zh": tier["zh"],
        "color": tier["color"],
        "summary": tier["summary"],
        "llr_vs_prior": round(llr, 4),
        "lift_vs_prior": round(lift, 3),
        "odds_ratio_vs_prior": round(odds_ratio, 3),
        "venue_cutoffs": cutoffs,
    }


def _solve_mle_from_stats(
    xg: np.ndarray,
    ng: np.ndarray,
    ag: np.ndarray,
    prev: float,
) -> tuple[float, float, bool]:
    init = np.array([float(logit(prev)), 1.0], dtype=float)

    def _obj_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, s = float(params[0]), float(params[1])
        z = b + s * xg
        ll = float(np.sum(ng * np.logaddexp(0.0, z) - ag * z))
        diff = ng * expit(z) - ag
        return ll, np.array([float(np.sum(diff)), float(np.sum(diff * xg))], dtype=float)

    res = optimize.minimize(
        _obj_grad,
        init,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None), (0.0, None)],
        options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-11},
    )
    return float(res.x[0]), float(res.x[1]), bool(res.success)


def _solve_firth_from_stats(
    xg: np.ndarray,
    ng: np.ndarray,
    ag: np.ndarray,
    prev: float,
) -> tuple[float, float, bool]:
    if len(xg) < 2:
        return _solve_mle_from_stats(xg, ng, ag, prev)

    def _obj_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        b, s = float(params[0]), float(params[1])
        z = b + s * xg
        ll = float(np.sum(ng * np.logaddexp(0.0, z) - ag * z))
        pr = expit(z)
        wt = np.maximum(ng * pr * (1.0 - pr), 1e-15)
        i00 = float(np.sum(wt))
        i01 = float(np.sum(wt * xg))
        i11 = float(np.sum(wt * xg * xg))
        det = i00 * i11 - i01 * i01
        if det <= 1e-24:
            return 1e15, np.array([0.0, 0.0], dtype=float)
        h = wt * ((i11 - 2.0 * i01 * xg + i00 * xg * xg) / det)
        score = (ng * pr - ag) + h * (pr - 0.5)
        obj = ll - 0.5 * math.log(det)
        return float(obj), np.array([float(np.sum(score)), float(np.sum(score * xg))], dtype=float)

    best_res = None
    prior_logit = float(logit(prev))
    for s0 in (1.0, 3.0):
        init = np.array([prior_logit - 0.5 * s0, s0], dtype=float)
        res = optimize.minimize(
            _obj_grad,
            init,
            jac=True,
            method="L-BFGS-B",
            bounds=[(None, None), (0.0, None)],
            options={"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-11},
        )
        if best_res is None or res.fun < best_res.fun:
            best_res = res
    assert best_res is not None
    return float(best_res.x[0]), float(best_res.x[1]), bool(best_res.success)


def _fisher_info_inv(xg: np.ndarray, ng: np.ndarray, b: float, s: float) -> list[list[float]]:
    pr = expit(b + s * xg)
    wt = ng * pr * (1.0 - pr)
    i00 = float(np.sum(wt))
    i01 = float(np.sum(wt * xg))
    i11 = float(np.sum(wt * xg * xg))
    info = np.array([[i00, i01], [i01, i11]], dtype=float)
    det = i00 * i11 - i01 * i01
    if det > 1e-18:
        inv = np.array([[i11 / det, -i01 / det], [-i01 / det, i00 / det]], dtype=float)
    else:
        inv = np.linalg.pinv(info + 1e-6 * np.eye(2))
    return inv.tolist()


@dataclass
class MonotoneBordaCalibrator:
    """Two-parameter monotone logistic calibrator on discrete symmetric Borda sufficient statistics.

    Model:
        logit P(Accept | m; pi_v) = b + s * (m - delta_protocol) + logit(pi_v) - logit(pi_train),  s >= 0.
    """

    b: float
    s: float
    train_prevalence: float
    denom: int
    mode: str
    protocol_offset: float
    x_grid: np.ndarray
    n_counts: np.ndarray
    a_counts: np.ndarray
    fisher_inv: list[list[float]] = field(default_factory=lambda: [[0.0, 0.0], [0.0, 0.0]])
    converged: bool = True
    separated: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def build_sufficient_stats(
        scores: Sequence[float] | np.ndarray,
        y: Sequence[int | float] | np.ndarray,
        *,
        sample_weight: Sequence[float] | np.ndarray | None = None,
        denom: int = DEFAULT_BORDA_DENOM,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compress observations (m_i, y_i, w_i) into exact discrete bin sufficient statistics."""
        s = np.asarray(scores, dtype=float).ravel()
        yt = np.asarray(y, dtype=float).ravel()
        w = np.ones_like(s) if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
        if s.shape != yt.shape or s.shape != w.shape:
            raise ValueError("scores, y, and sample_weight must have identical length.")
        k_idx = np.clip(np.rint(s * denom).astype(int), 0, denom)
        n_counts = np.zeros(denom + 1, dtype=float)
        a_counts = np.zeros(denom + 1, dtype=float)
        np.add.at(n_counts, k_idx, w)
        np.add.at(a_counts, k_idx, w * yt)
        x_grid = np.arange(denom + 1, dtype=float) / float(denom)
        return x_grid, n_counts, a_counts

    @classmethod
    def fit(
        cls,
        scores: Sequence[float] | np.ndarray,
        y: Sequence[int | float] | np.ndarray,
        *,
        sample_weight: Sequence[float] | np.ndarray | None = None,
        denom: int = DEFAULT_BORDA_DENOM,
        mode: str = "firth",
        protocol_offset: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> "MonotoneBordaCalibrator":
        """Fit 2D monotone logistic calibration from raw Borda mean scores and binary labels."""
        x_grid, n_counts, a_counts = cls.build_sufficient_stats(
            scores, y, sample_weight=sample_weight, denom=denom
        )
        return cls.from_sufficient_stats(
            x_grid,
            n_counts,
            a_counts,
            denom=denom,
            mode=mode,
            protocol_offset=protocol_offset,
            metadata=metadata,
        )

    @classmethod
    def from_sufficient_stats(
        cls,
        x_grid: np.ndarray,
        n_counts: np.ndarray,
        a_counts: np.ndarray,
        *,
        denom: int = DEFAULT_BORDA_DENOM,
        mode: str = "firth",
        protocol_offset: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> "MonotoneBordaCalibrator":
        """Fit directly from sufficient statistic arrays (x_k, N_k, A_k)."""
        n_arr = np.array(n_counts, dtype=float, copy=True)
        a_arr = np.array(a_counts, dtype=float, copy=True)
        mask = n_arr > 0.0
        xg, ng, ag = x_grid[mask], n_arr[mask], a_arr[mask]
        tot_n = float(np.sum(ng))
        tot_a = float(np.sum(ag))
        if tot_n <= 0.0 or len(xg) == 0:
            raise ValueError("Cannot fit calibrator with zero total weight.")

        prev = float(clip_prob(tot_a / tot_n))
        pos_bins = xg[ag > 0.0]
        neg_bins = xg[(ng - ag) > 0.0]
        separated = (
            len(pos_bins) == 0
            or len(neg_bins) == 0
            or float(np.min(pos_bins)) >= float(np.max(neg_bins))
        )

        if mode == "firth":
            b, s, conv = _solve_firth_from_stats(xg, ng, ag, prev)
        elif mode == "mle":
            b, s, conv = _solve_mle_from_stats(xg, ng, ag, prev)
        else:
            raise ValueError(f"Unsupported calibration mode {mode!r}; expected 'firth' or 'mle'.")

        f_inv = _fisher_info_inv(xg, ng, b, s)
        return cls(
            b=b,
            s=s,
            train_prevalence=prev,
            denom=int(denom),
            mode=mode,
            protocol_offset=float(protocol_offset),
            x_grid=np.array(x_grid, dtype=float, copy=True),
            n_counts=n_arr,
            a_counts=a_arr,
            fisher_inv=f_inv,
            converged=conv,
            separated=bool(separated),
            metadata=dict(metadata or {}),
        )

    def predict_proba(
        self,
        scores: np.ndarray | float,
        *,
        target_prior: float | None = None,
        protocol_offset: float | None = None,
    ) -> np.ndarray:
        """Predict prior-shifted calibrated acceptance probabilities."""
        eff_off = self.protocol_offset if protocol_offset is None else float(protocol_offset)
        x = np.asarray(scores, dtype=float) - eff_off
        shift = 0.0
        if target_prior is not None:
            pi_t = float(clip_prob(target_prior))
            shift = float(logit(pi_t) - logit(self.train_prevalence))
        return expit(self.b + self.s * x + shift)

    def predict_with_ci(
        self,
        borda_mean: float,
        *,
        target_prior: float,
        alpha: float = 0.10,
        perm_std: float = 0.0,
        n_permutations: int = 3,
        protocol_offset: float | None = None,
    ) -> dict[str, Any]:
        """Predict calibrated P(Accept) and closed-form Fisher/delta-method (1-alpha) CI."""
        pi_v = float(clip_prob(target_prior, eps=1e-4))
        eff_off = self.protocol_offset if protocol_offset is None else float(protocol_offset)
        x_val = float(borda_mean) - eff_off
        prior_shift = float(logit(pi_v) - logit(self.train_prevalence))
        eta = self.b + self.s * x_val + prior_shift
        p_accept = float(expit(eta))

        grad = np.array([1.0, x_val], dtype=float)
        f_inv = np.asarray(self.fisher_inv, dtype=float)
        var_fit = max(0.0, float(grad @ f_inv @ grad))
        var_perm = (self.s ** 2) * (float(perm_std) ** 2) / max(1, int(n_permutations))
        logit_se = float(math.sqrt(var_fit + var_perm))
        z_alpha = float(stats.norm.ppf(1.0 - 0.5 * float(alpha)))
        ci_low = float(expit(eta - z_alpha * logit_se))
        ci_high = float(expit(eta + z_alpha * logit_se))

        return {
            "p_accept": p_accept,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_level": round(1.0 - float(alpha), 4),
            "ci_alpha": float(alpha),
            "borda_mean": float(borda_mean),
            "venue_accept_rate": pi_v,
            "protocol_offset": eff_off,
            "logit": eta,
            "logit_se": logit_se,
            "prior_shift": prior_shift,
            "positioning": classify_positioning(p_accept, pi_v),
            "bayes_decision": bayes_optimal_decision(p_accept),
        }

    def unlearn_candidates(
        self,
        forget_scores: Sequence[float] | np.ndarray,
        forget_y: Sequence[int | float] | np.ndarray,
        *,
        forget_weight: Sequence[float] | np.ndarray | None = None,
    ) -> "MonotoneBordaCalibrator":
        """Exact (epsilon=0, delta=0) retraining-equivalent deletion via sufficient statistics."""
        _, dn, da = self.build_sufficient_stats(
            forget_scores, forget_y, sample_weight=forget_weight, denom=self.denom
        )
        n_new = np.maximum(0.0, self.n_counts - dn)
        a_new = np.clip(self.a_counts - da, 0.0, n_new)
        return self.from_sufficient_stats(
            self.x_grid,
            n_new,
            a_new,
            denom=self.denom,
            mode=self.mode,
            protocol_offset=self.protocol_offset,
            metadata=self.metadata,
        )

    def exact_loo_sensitivity(
        self,
        query_scores: Sequence[float] | np.ndarray,
        *,
        target_prior: float | None = None,
    ) -> dict[str, Any]:
        """Exact leave-one-candidate-out max probability and parameter sensitivity across all active bins."""
        q = np.asarray(query_scores, dtype=float)
        p_full = self.predict_proba(q, target_prior=target_prior)
        max_dp = 0.0
        max_db = 0.0
        max_ds = 0.0
        worst: dict[str, Any] = {}
        for k_idx in range(len(self.n_counts)):
            nv, av = float(self.n_counts[k_idx]), float(self.a_counts[k_idx])
            for y_val, present in ((1.0, av >= 1.0 - 1e-12), (0.0, (nv - av) >= 1.0 - 1e-12)):
                if not present:
                    continue
                n_new = self.n_counts.copy()
                a_new = self.a_counts.copy()
                n_new[k_idx] = max(0.0, n_new[k_idx] - 1.0)
                a_new[k_idx] = max(0.0, min(n_new[k_idx], a_new[k_idx] - y_val))
                cal_loo = self.from_sufficient_stats(
                    self.x_grid,
                    n_new,
                    a_new,
                    denom=self.denom,
                    mode=self.mode,
                    protocol_offset=self.protocol_offset,
                )
                dp = float(np.max(np.abs(p_full - cal_loo.predict_proba(q, target_prior=target_prior))))
                if dp > max_dp:
                    max_dp = dp
                    max_db = abs(self.b - cal_loo.b)
                    max_ds = abs(self.s - cal_loo.s)
                    worst = {
                        "deleted_bin": k_idx,
                        "deleted_score": float(self.x_grid[k_idx]),
                        "deleted_y": int(y_val),
                    }
        return {
            "max_prob_shift": max_dp,
            "max_b_shift": max_db,
            "max_s_shift": max_ds,
            "worst_case": worst,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrator and sparse sufficient statistics for reproducible persistence."""
        sparse_bins = [
            [int(k), float(self.n_counts[k]), float(self.a_counts[k])]
            for k in range(len(self.n_counts))
            if self.n_counts[k] > 0.0
        ]
        return {
            "schema_version": 1,
            "mode": self.mode,
            "denom": self.denom,
            "b": self.b,
            "s": self.s,
            "train_prevalence": self.train_prevalence,
            "protocol_offset": self.protocol_offset,
            "fisher_inv": self.fisher_inv,
            "converged": self.converged,
            "separated": self.separated,
            "sufficient_stats_bins": sparse_bins,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "MonotoneBordaCalibrator":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "b" not in data or "s" not in data or "denom" not in data:
            raise ValueError(f"Unsupported calibration weights format in {path}.")
        denom = int(data["denom"])
        x_grid = np.arange(denom + 1, dtype=float) / float(denom)
        n_counts = np.zeros(denom + 1, dtype=float)
        a_counts = np.zeros(denom + 1, dtype=float)
        for k_idx, nk, ak in data.get("sufficient_stats_bins", []):
            n_counts[int(k_idx)] = float(nk)
            a_counts[int(k_idx)] = float(ak)
        return cls(
            b=float(data["b"]),
            s=float(data["s"]),
            train_prevalence=float(data["train_prevalence"]),
            denom=denom,
            mode=str(data.get("mode", "firth")),
            protocol_offset=float(data.get("protocol_offset", 0.0)),
            x_grid=x_grid,
            n_counts=n_counts,
            a_counts=a_counts,
            fisher_inv=data.get("fisher_inv") or _fisher_info_inv(
                x_grid[n_counts > 0], n_counts[n_counts > 0], float(data["b"]), float(data["s"])
            ),
            converged=bool(data.get("converged", True)),
            separated=bool(data.get("separated", False)),
            metadata=dict(data.get("metadata") or {}),
        )


def compute_paired_bridge_offset(
    scores_source_protocol: Sequence[float] | np.ndarray,
    scores_target_protocol: Sequence[float] | np.ndarray,
) -> float:
    """Closed-form OLS additive protocol shift delta_{s->t} = mean(m^(t) - m^(s)) using unlabeled pairs."""
    src = np.asarray(scores_source_protocol, dtype=float)
    tgt = np.asarray(scores_target_protocol, dtype=float)
    if src.shape != tgt.shape or len(src) == 0:
        raise ValueError("Source and target paired score arrays must be non-empty and identically shaped.")
    return float(np.mean(tgt - src))


class ProvenanceUnlearningDAG:
    """Exact dependency-frontier unlearning DAG for shared reference cohorts.

    Deleting a reference paper r_j changes cohort orderings non-composably; this DAG tracks the exact
    candidate frontier depending on r_j, invalidates and recomputes only those frontier candidates,
    and refits the exact sufficient-statistic calibrator matching full from-scratch retraining.
    """

    def __init__(self, *, denom: int = DEFAULT_BORDA_DENOM, mode: str = "firth") -> None:
        self.denom = int(denom)
        self.mode = mode
        self.candidates: dict[str, dict[str, Any]] = {}
        self.ref_to_cands: dict[str, set[str]] = {}

    def register_candidate(
        self,
        cand_id: str,
        *,
        y_accept: int,
        ref_ids: Sequence[str],
        borda_mean: float,
    ) -> None:
        """Record a candidate evaluation and its reference cohort dependencies."""
        self.candidates[cand_id] = {
            "y": int(y_accept),
            "ref_ids": list(ref_ids),
            "borda_mean": float(borda_mean),
        }
        for rid in set(ref_ids):
            self.ref_to_cands.setdefault(rid, set()).add(cand_id)

    def fit_calibrator(self) -> MonotoneBordaCalibrator:
        """Fit a MonotoneBordaCalibrator over all currently registered candidates."""
        scores = np.array([entry["borda_mean"] for entry in self.candidates.values()], dtype=float)
        ys = np.array([entry["y"] for entry in self.candidates.values()], dtype=int)
        return MonotoneBordaCalibrator.fit(scores, ys, denom=self.denom, mode=self.mode)

    def unlearn_reference(
        self,
        ref_id: str,
        recompute_fn: Callable[[str, list[str]], tuple[list[str], float]],
    ) -> dict[str, Any]:
        """Invalidate only candidates whose reference cohort contained `ref_id` and recompute them."""
        affected = sorted(self.ref_to_cands.pop(ref_id, set()))
        for cid in affected:
            entry = self.candidates[cid]
            for old_rid in entry["ref_ids"]:
                if old_rid in self.ref_to_cands:
                    self.ref_to_cands[old_rid].discard(cid)
            new_refs, new_borda = recompute_fn(cid, [r for r in entry["ref_ids"] if r != ref_id])
            if ref_id in new_refs:
                raise ValueError(f"Recomputed cohort for {cid} still contains deleted reference {ref_id}.")
            self.register_candidate(
                cid,
                y_accept=entry["y"],
                ref_ids=new_refs,
                borda_mean=new_borda,
            )
        return {
            "deleted_ref": ref_id,
            "affected_count": len(affected),
            "total_candidates": len(self.candidates),
            "affected_ids": affected,
            "calibrator": self.fit_calibrator(),
        }


@dataclass(frozen=True)
class ScreeningCertificate:
    """Certified B-TreeWM min-marginal early-stopping certificate."""

    can_stop: bool
    decision: int | None
    p_lo: float
    p_hi: float
    rho_1: float
    rho_0: float
    worst_case_regret: float
    units_evaluated: int
    units_total: int


class MinMarginalScreener:
    """B-TreeWM min-marginal completion bounds and hard Bayes-regret wall screener.

    At epsilon = 0.0, guarantees zero decision flips relative to completing all units.
    At epsilon > 0.0, bounds pointwise expected Bayes regret strictly by <= epsilon.
    """

    def __init__(
        self,
        b: float,
        s: float,
        *,
        prior_shift: float = 0.0,
        c_fp: float = 1.0,
        c_fn: float = 1.0,
        epsilon: float = 0.0,
    ) -> None:
        if s < 0.0:
            raise ValueError("Monotone slope s must be >= 0.")
        if c_fp <= 0.0 or c_fn <= 0.0:
            raise ValueError("Bayes costs c_fp and c_fn must be > 0.")
        if epsilon < 0.0:
            raise ValueError("Hard regret wall epsilon must be >= 0.")
        self.b = float(b)
        self.s = float(s)
        self.prior_shift = float(prior_shift)
        self.c_fp = float(c_fp)
        self.c_fn = float(c_fn)
        self.epsilon = float(epsilon)
        self.tau = float(c_fp / (c_fp + c_fn))

    def evaluate_prefix(self, observed_values: Sequence[float], total_units: int) -> ScreeningCertificate:
        """Compute exact [p_lo, p_hi] completion bounds and regret certificate after t of T units."""
        t = len(observed_values)
        total = int(total_units)
        if t > total or total <= 0:
            raise ValueError(f"Invalid prefix length t={t} for total_units={total}.")
        sum_obs = float(sum(observed_values))
        m_lo = sum_obs / float(total)
        m_hi = (sum_obs + float(total - t)) / float(total)
        p_lo = float(expit(self.b + self.s * m_lo + self.prior_shift))
        p_hi = float(expit(self.b + self.s * m_hi + self.prior_shift))

        denom_c = self.c_fp + self.c_fn
        rho_1 = max(0.0, self.c_fp - denom_c * p_lo)
        rho_0 = max(0.0, denom_c * p_hi - self.c_fp)
        wc_regret = min(rho_0, rho_1)

        if self.epsilon == 0.0:
            if p_lo > self.tau:
                return ScreeningCertificate(True, 1, p_lo, p_hi, rho_1, rho_0, 0.0, t, total)
            if p_hi <= self.tau:
                return ScreeningCertificate(True, 0, p_lo, p_hi, rho_1, rho_0, 0.0, t, total)
            return ScreeningCertificate(False, None, p_lo, p_hi, rho_1, rho_0, wc_regret, t, total)

        if wc_regret <= self.epsilon:
            dec = 1 if rho_1 <= rho_0 else 0
            return ScreeningCertificate(True, dec, p_lo, p_hi, rho_1, rho_0, wc_regret, t, total)
        return ScreeningCertificate(False, None, p_lo, p_hi, rho_1, rho_0, wc_regret, t, total)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute fixed-bin Expected Calibration Error (ECE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    n = len(yt)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(yt[mask])) - float(np.mean(yp[mask])))
    return float(ece)


def reliability_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> dict[str, list[float]]:
    """Return reliability diagram bin statistics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1)))
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_confs, bin_accs, bin_counts = [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == len(edges) - 2 else yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            bin_confs.append(float(np.mean(yp[mask])))
            bin_accs.append(float(np.mean(yt[mask])))
            bin_counts.append(cnt)
    return {"mean_pred": bin_confs, "empirical_rate": bin_accs, "counts": bin_counts}


def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Any,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point estimate and paired bootstrap (1 - alpha) confidence interval."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    ys = np.asarray(y_score)
    point = float(metric_fn(yt, ys))
    vals: list[float] = []
    n = len(yt)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = yt[idx]
        if len(np.unique(yb)) < 2:
            continue
        vals.append(float(metric_fn(yb, ys[idx])))
    if not vals:
        return point, point, point
    return point, float(np.quantile(vals, alpha / 2.0)), float(np.quantile(vals, 1.0 - alpha / 2.0))


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    true_venue_rate: float | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Compute discrimination and calibration metrics with bootstrap CIs."""
    yt = np.asarray(y_true, dtype=int)
    yp = clip_prob(y_prob)

    auc_pt, auc_lo, auc_hi = bootstrap_ci(yt, yp, roc_auc_score, n_boot=n_boot)
    prauc_pt, prauc_lo, prauc_hi = bootstrap_ci(yt, yp, average_precision_score, n_boot=n_boot)
    brier_pt, brier_lo, brier_hi = bootstrap_ci(yt, yp, brier_score_loss, n_boot=n_boot)
    ece_pt, ece_lo, ece_hi = bootstrap_ci(yt, yp, expected_calibration_error, n_boot=n_boot)
    ll = float(log_loss(yt, yp))
    emp_rate = float(np.mean(yt))
    pred_rate = float(np.mean(yp))
    ref_rate = float(true_venue_rate) if true_venue_rate is not None else emp_rate

    return {
        "n": int(len(yt)),
        "empirical_accept_rate": emp_rate,
        "mean_pred_prob": pred_rate,
        "rate_abs_error": abs(pred_rate - ref_rate),
        "roc_auc": auc_pt,
        "roc_auc_ci95": [auc_lo, auc_hi],
        "pr_auc": prauc_pt,
        "pr_auc_ci95": [prauc_lo, prauc_hi],
        "brier": brier_pt,
        "brier_ci95": [brier_lo, brier_hi],
        "ece": ece_pt,
        "ece_ci95": [ece_lo, ece_hi],
        "log_loss": ll,
        "reliability": reliability_curve(yt, yp, n_bins=10),
    }
