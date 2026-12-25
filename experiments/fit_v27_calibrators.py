"""Reproduce v2.7 benchmarks offline from the cached features in results/."""

from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import islice
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from p_accept.calibration import (
    CORE6_FEATURE_COLUMNS,
    FEATURE_COLUMNS_V2,
    PriorAdjustedCalibrator,
    bootstrap_ci,
    evaluate_predictions,
    oracle_merit_probability,
)
from p_accept.ranking import damped_min_core

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "v27"
CONFIGS = ROOT / "configs"
PW_COLUMNS = ("pw_win_rate", "pw_margin_mean")
ALPHA_PW = 0.35
SEED = 42
ICLR25 = {"venue_accept_rate": 0.317, "venue_noise_ratio": 3.15, "venue_n_reviewers": 3.7}
ARCH_NOISE = {"venue_noise_ratio": 2.0, "venue_n_reviewers": 5.0}
MODEL_PREFIX = "codex_gpt-6.2-"
LW_PATH = CONFIGS / f"calibration_weights_v2_{MODEL_PREFIX}sol.json"
PW_PATH = CONFIGS / "calibration_weights_v25_pairwise_sol.json"
MATCH_KEYS = ("paper_id", "pdf_sha256", "tier", "avg_rating", "y_accept")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def index_rows(rows, n, prefix=""):
    indexed = {row["paper_id"]: row for row in rows}
    if len(rows) != n or len(indexed) != n or not all(pid.startswith(prefix) for pid in indexed):
        raise ValueError(f"Expected {n} unique papers with ID prefix {prefix!r}")
    return indexed


def matrix(rows, columns):
    return np.array([[row[c] for c in columns] for row in rows], dtype=float)


def served_v2(features):
    """Apply Stage B's current definition without changing the historical feature cache."""
    core = damped_min_core(features["r_novelty"], features["r_methodology"], features["r_experiments"])
    return {**features, "r_min_core": core}


def labels(rows):
    return np.array([row["y_accept"] for row in rows], dtype=int)


def metrics(rows, probabilities, venue_rate=None, *, n_boot=2000):
    return evaluate_predictions(
        labels(rows), probabilities, ratings=matrix(rows, ("avg_rating",)).ravel(),
        true_venue_rate=venue_rate, n_boot=n_boot,
    )


def shipped_calibrators():
    """Use the same Core6 and pairwise weights as the evaluation CLI."""
    if read_json(LW_PATH) != read_json(CONFIGS / "calibration_weights.json"):
        raise ValueError(f"CLI weights in {LW_PATH.name} differ from calibration_weights.json")
    return PriorAdjustedCalibrator.load(LW_PATH), PriorAdjustedCalibrator.load(PW_PATH)


def fit_training(*, refit=True, n_boot=2000):
    """Reproduce out-of-fold metrics using temporary fits on the five training splits."""
    lw_path = RESULTS / "v26" / f"v26_iclr23_lw_topic_matched_N200_{MODEL_PREFIX}sol.json"
    pw_path = RESULTS / "v26" / f"v26_iclr23_pw_topic_matched_N120_{MODEL_PREFIX}sol.json"
    lw_index = index_rows(read_json(lw_path)["rows"], 200, "ICLR2023_")
    pw_index = index_rows(read_json(pw_path)["rows"], 120, "ICLR2023_")
    if any(pid not in lw_index or row["y_accept"] != lw_index[pid]["y_accept"]
           or row["features_v2"] != lw_index[pid]["features_v2"] for pid, row in pw_index.items()):
        raise ValueError("Pairwise training papers must match their listwise records")

    lw_rows = list(lw_index.values())
    x_lw = matrix([served_v2(r["features_v2"]) for r in lw_rows], FEATURE_COLUMNS_V2)
    x_pw = np.full((len(lw_rows), len(PW_COLUMNS)), np.nan)
    has_pw = np.array([pid in pw_index for pid in lw_index])
    x_pw[has_pw] = matrix([pw_index[pid] for pid in lw_index if pid in pw_index], PW_COLUMNS)
    y = labels(lw_rows)

    def fit_lw(indices, **kwargs):
        return PriorAdjustedCalibrator.fit_equal_weight(
            x_lw[indices], y[indices], FEATURE_COLUMNS_V2,
            active_features=CORE6_FEATURE_COLUMNS, seed=SEED, **kwargs,
        )

    def fit_pw(indices, **kwargs):
        return PriorAdjustedCalibrator.fit_equal_weight(
            x_pw[indices], y[indices], PW_COLUMNS, active_features=PW_COLUMNS, seed=SEED, **kwargs,
        )

    oof_lw = np.empty(len(y))
    oof_fused = np.full(len(y), np.nan)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in folds.split(x_lw, y):
        lw = fit_lw(tr, n_boot=0)
        pw = fit_pw(tr[has_pw[tr]], n_boot=0)
        oof_lw[va] = lw.predict_proba(x_lw[va])
        matched = va[has_pw[va]]
        ll_lw = lw.predict_log_likelihood_ratio(x_lw[matched])
        ll_pw = pw.predict_log_likelihood_ratio(x_pw[matched])
        oof_fused[matched] = expit(logit(lw.train_prevalence) + (1 - ALPHA_PW) * ll_lw + ALPHA_PW * ll_pw)

    def metadata(path, active, n):
        return {"version": "2.7", "method": "Dawes equal-weight", "source": str(path.relative_to(ROOT)),
                "model": "codex:gpt-6.2-sol", "active_features": list(active), "n_training": n}

    if refit:
        lw = fit_lw(np.arange(len(y)), metadata=metadata(lw_path, CORE6_FEATURE_COLUMNS, 200))
        pw = fit_pw(has_pw, metadata=metadata(pw_path, PW_COLUMNS, 120))
    else:
        lw, pw = shipped_calibrators()
    return lw, pw, {
        "listwise": metrics(lw_rows, oof_lw, n_boot=n_boot),
        "fused": metrics([lw_index[pid] for pid in lw_index if pid in pw_index], oof_fused[has_pw], n_boot=n_boot),
        "n_folds": folds.n_splits,
    }


def score(lw, pw, listwise, pairwise, *, venue_accept_rate, venue_noise_ratio, venue_n_reviewers):
    noise = {"venue_noise_ratio": venue_noise_ratio, "venue_n_reviewers": venue_n_reviewers}
    lw_llr = lw.predict_log_likelihood_ratio(matrix([served_v2(listwise)], lw.feature_names), **noise)[0]
    pw_llr = pw.predict_log_likelihood_ratio(matrix([pairwise], pw.feature_names), **noise)[0]
    prior = logit(venue_accept_rate)
    one_shot = float(expit(prior + (1 - ALPHA_PW) * lw_llr + ALPHA_PW * pw_llr))

    def oracle(probability):
        return oracle_merit_probability(
            float(probability), venue_accept_rate, ai_noise_var=lw.ai_noise_var, **noise,
        )

    return {
        "p_1shot_venue": one_shot,
        "p_oracle_venue": oracle(one_shot),
        "p_listwise_venue": oracle(expit(prior + lw_llr)),
        "p_pairwise_venue": oracle(expit(prior + pw_llr)),
    }


def tier_means(rows, key):
    return {tier: float(np.mean([r[key] for r in rows if r["tier"] == tier]))
            for tier in sorted({r["tier"] for r in rows})}


def score_clean(lw, pw, *, n_boot=2000):
    outputs, indices = {}, {}
    keys = {"naive": "naive_p", "oracle": "p_oracle_venue", "1shot": "p_1shot_venue"}
    for model in ("sol", "astra"):
        path = OUT / f"v27_iclr25_clean_N60_{MODEL_PREFIX}{model}.json"
        data = read_json(path)
        rows = data["rows"]
        indices[model] = index_rows(rows, 60, "ICLR2025_")
        if data["model"] != f"codex:gpt-6.2-{model}":
            raise ValueError(f"Unexpected model in {path.name}")
        data["n"] = len(rows)
        data["mean_swap_consistency"] = float(np.mean([r["swap_consistency_rate"] for r in rows]))
        for row in rows:
            row.update(score(lw, pw, row["features_v2"], row, **ICLR25))
        for mode, key in keys.items():
            suffix = mode if mode == "naive" else f"{mode}_venue"
            data[f"metrics_{suffix}"] = metrics(rows, [r[key] for r in rows], ICLR25["venue_accept_rate"], n_boot=n_boot)
        for mode in ("oracle", "1shot"):
            data[f"tier_mean_{mode}"] = tier_means(rows, keys[mode])
        outputs[path] = data

    sol, astra = indices["sol"], indices["astra"]
    if sol.keys() != astra.keys():
        raise ValueError("Sol and Astra must cover the same clean papers")
    rows = []
    for pid in sorted(sol):
        row = {key: sol[pid][key] for key in MATCH_KEYS}
        if any(astra[pid][key] != value for key, value in row.items()) or sol[pid]["ref_ids"] != astra[pid]["ref_ids"]:
            raise ValueError(f"Clean cohort metadata differs for {pid}")
        for model, model_rows in indices.items():
            row[f"{model}_naive_p"] = model_rows[pid]["naive_p"]
            for mode in ("oracle", "1shot"):
                row[f"{model}_p_{mode}"] = model_rows[pid][keys[mode]]
        for mode in ("oracle", "1shot"):
            row[f"ens_p_{mode}"] = (row[f"sol_p_{mode}"] + row[f"astra_p_{mode}"]) / 2
        rows.append(row)

    decided = [r for r in rows if r["tier"] not in {"withdrawn", "desk_rejected"}]
    if len(decided) != 44:
        raise ValueError("Expected 44 papers with peer-reviewed decisions")

    def cohort_metrics(cohort):
        return {
            model: {mode: metrics(cohort, [r[f"{model}_p_{mode}"] for r in cohort], ICLR25["venue_accept_rate"], n_boot=n_boot)
                    for mode in ("1shot", "oracle")}
            for model in ("sol", "astra", "ens")
        }

    inter_model = {"models": [d["model"] for d in outputs.values()]}
    for mode in keys:
        left, right = ("sol_naive_p", "astra_naive_p") if mode == "naive" else (
            f"sol_p_{mode}", f"astra_p_{mode}",
        )
        x, y = matrix(rows, (left, right)).T
        inter_model[mode if mode == "naive" else f"v27_{mode}"] = {
            "mean_gap": float(abs(x.mean() - y.mean())),
            "mae": float(np.mean(np.abs(x - y))),
            "spearman": float(spearmanr(x, y).statistic),
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "x_mean": float(x.mean()),
            "y_mean": float(y.mean()),
        }

    all_metrics = {
        model: {mode: data[f"metrics_{mode}_venue"] for mode in ("1shot", "oracle")}
        for model, data in zip(indices, outputs.values(), strict=True)
    }
    all_metrics["ens"] = {
        mode: metrics(rows, [r[f"ens_p_{mode}"] for r in rows], ICLR25["venue_accept_rate"], n_boot=n_boot)
        for mode in ("1shot", "oracle")
    }
    outputs[OUT / "v27_iclr25_clean_crossmodel_N60.json"] = {
        "n_matched": len(rows),
        "model_summaries": [{k: v for k, v in d.items() if k != "rows"} for d in outputs.values()],
        "ensemble_metrics_oracle": all_metrics["ens"]["oracle"],
        "ensemble_metrics_1shot": all_metrics["ens"]["1shot"],
        "ensemble_tier_mean_oracle": tier_means(rows, "ens_p_oracle"),
        "inter_model": [inter_model],
        "rows": rows,
    }
    return outputs, {"all": all_metrics, "decided": cohort_metrics(decided), "inter_model": inter_model}


def architecture_predictions(lw, pw):
    """Join the 45 matched papers once for the benchmark and both architecture plots."""
    sol = index_rows(read_json(RESULTS / "v2" / f"v2_arch_val_{MODEL_PREFIX}sol.json")["rows"], 45)
    ensemble = index_rows(read_json(RESULTS / "v25" / "v25_arch_val.json")["rows"], 45)
    if sol.keys() != ensemble.keys():
        raise ValueError("Architecture cohorts must match by paper ID")
    predictions = []
    for pid, row in sol.items():
        combined = ensemble[pid]
        for key in ("year", "is_award", "test_venue_key"):
            if row[key] != combined[key]:
                raise ValueError(f"Architecture metadata differs for {pid}")
        venue = {"venue_accept_rate": combined["pi_v"], **ARCH_NOISE}
        predictions.append({
            "paper_id": pid, "year": row["year"], "is_award": row["is_award"],
            "v2": row["p_accept"],  # Original fit, before the v2 weights file was replaced by Core6.
            "sol": score(lw, pw, row["features_v2"], combined, **venue)["p_1shot_venue"],
            "ens": score(lw, pw, combined["features_v25_ens"], combined, **venue)["p_1shot_venue"],
        })
    return predictions


def architecture_metrics(lw, pw, *, n_boot=2000):
    predictions = architecture_predictions(lw, pw)

    def cohort_metrics(cohort):
        y = np.array([r["is_award"] for r in cohort], dtype=int)
        output = {"n": len(cohort), "n_award": int(y.sum())}
        for model in ("sol", "ens"):
            p = matrix(cohort, (model,)).ravel()
            auc, lo, hi = bootstrap_ci(y, p, roc_auc_score, n_boot=n_boot)
            best, regular = p[y == 1], p[y == 0]
            output[model] = {
                "roc_auc": auc, "roc_auc_ci95": [lo, hi],
                "mann_whitney_p": float(mannwhitneyu(best, regular, alternative="greater").pvalue),
                "award_mean_p": float(best.mean()), "regular_mean_p": float(regular.mean()),
                "mean_lift": float(best.mean() - regular.mean()),
            }
        return output

    post_cutoff = [r for r in predictions if r["year"] == 2026]
    return {
        "probability_scale": "1shot",
        "all": cohort_metrics(predictions),
        "post_cutoff_2026": {"selection": "year == 2026", **cohort_metrics(post_cutoff)},
    }


def print_metrics(summary):
    def line(label, m):
        print(f"{label:28} N={m['n']:3}  AUROC={m['roc_auc']:.4f}  "
              f"AP={m['pr_auc']:.4f}  Brier={m['brier']:.4f}  ECE={m['ece']:.4f}  LL={m['log_loss']:.4f}")

    for mode in ("listwise", "fused"):
        line(f"ICLR23 OOF {mode}", summary["iclr2023_oof"][mode])
    clean = summary["iclr2025_clean_v1"]
    for cohort in ("all", "decided"):
        for model, modes in clean[cohort].items():
            for mode, result in modes.items():
                line(f"ICLR25 {cohort} {model} {mode}", result)
    for label in ("naive", "v27_1shot", "v27_oracle"):
        m = clean["inter_model"][label]
        print(f"Inter-model {label:15} Pearson={m['pearson']:.4f}  Spearman={m['spearman']:.4f}  "
              f"MAE={m['mae']:.4f}  mean gap={m['mean_gap']:.4f}")
    for cohort in ("all", "post_cutoff_2026"):
        group = summary["architecture_zero_shot"][cohort]
        for model in ("sol", "ens"):
            m = group[model]
            print(f"Architecture {cohort} {model} N={group['n']}  AUROC={m['roc_auc']:.4f}  "
                  f"Mann-Whitney p={m['mann_whitney_p']:.4g}  mean lift={m['mean_lift']:+.4f}")


def benchmark_outputs(lw, pw, oof, *, n_boot=2000):
    outputs, clean = score_clean(lw, pw, n_boot=n_boot)
    summary = {
        "version": "2.7", "alpha_pw": ALPHA_PW,
        "venue_parameters": {"iclr2025": ICLR25, "architecture": ARCH_NOISE},
        "iclr2023_oof": oof, "iclr2025_clean_v1": clean,
        "architecture_zero_shot": architecture_metrics(lw, pw, n_boot=n_boot),
    }
    outputs[OUT / "v27_benchmark_summary.json"] = summary
    return outputs


def differences(saved, replay, path, *, quick=False):
    """Identify stale JSON fields, allowing for rounding across numerical libraries."""
    if isinstance(replay, dict) and isinstance(saved, dict):
        for key in sorted(saved.keys() ^ replay.keys()):
            yield f"{path}.{key} is {'missing' if key in replay else 'unexpected'}"
        for key in replay:
            if key in saved and not (quick and key.endswith("_ci95")):
                yield from differences(saved[key], replay[key], f"{path}.{key}", quick=quick)
    elif isinstance(replay, list) and isinstance(saved, list):
        if len(saved) != len(replay):
            yield f"{path} has {len(saved)} entries, expected {len(replay)}"
            return
        for i, (a, b) in enumerate(zip(saved, replay)):
            label = b.get("paper_id", i) if isinstance(b, dict) else i
            yield from differences(a, b, f"{path}[{label}]", quick=quick)
    elif isinstance(replay, float) and type(saved) in (int, float):
        if not math.isfinite(replay) or not math.isclose(saved, replay, rel_tol=1e-7, abs_tol=1e-8):
            yield f"{path} saved={saved}, replay={replay}"
    elif type(saved) is not type(replay) or saved != replay:
        yield f"{path} differs"


def check_outputs(outputs, *, quick=False):
    stale = False
    for path, replay in outputs.items():
        if not path.is_file():
            print(f"Missing {path.name}", file=sys.stderr)
            stale = True
            continue
        mismatches = differences(read_json(path), replay, path.name, quick=quick)
        for message in islice(mismatches, 3):
            print(message, file=sys.stderr)
            stale = True
    if stale:
        print("v2.7 replay differs from results/v27. No files were changed.", file=sys.stderr)
        return 1
    coverage = "point estimates only" if quick else "including 95% bootstrap intervals"
    print(f"v2.7 replay OK ({coverage}): {len(outputs)} files match the shipped calibration.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Without a mode, refit and write weights and results.")
    parser.add_argument("--check", action="store_true", help="Verify committed results with shipped weights, read-only.")
    parser.add_argument("--quick", action="store_true", help="Skip bootstrap intervals during --check.")
    args = parser.parse_args(argv)
    if args.quick and not args.check:
        parser.error("--quick requires --check")

    n_boot = 0 if args.quick else 2000
    try:
        lw, pw, oof = fit_training(refit=not args.check, n_boot=n_boot)
        if args.check:
            outputs = benchmark_outputs(lw, pw, oof, n_boot=n_boot)
            return check_outputs(outputs, quick=args.quick)

        lw.save(LW_PATH)
        lw.save(CONFIGS / "calibration_weights.json")
        pw.save(PW_PATH)
        lw, pw = shipped_calibrators()
        outputs = benchmark_outputs(lw, pw, oof)
        for path, data in outputs.items():
            write_json(path, data)
        print_metrics(outputs[OUT / "v27_benchmark_summary.json"])
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"v2.7 benchmark failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
