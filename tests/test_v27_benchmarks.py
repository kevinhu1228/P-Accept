"""Offline regressions for published v2.7 predictions and plot inputs."""

from __future__ import annotations

import json
import re
import shutil
from html import unescape

import pymupdf
import pytest
from sklearn.metrics import auc, roc_auc_score

from experiments import build_hero_charts
from experiments import fit_v27_calibrators as benchmark
from experiments import plot_paper_figures as plots
from experiments.paper_content import build_full_iclr_html
from p_accept.calibration import PriorAdjustedCalibrator, predict_fused_with_ci
from p_accept.cli import (
    DEFAULT_WEIGHTS_PW_JSON,
    DEFAULT_WEIGHTS_V2_JSON,
    lookup_venue_params,
)


def test_check_replays_published_results_without_writing(monkeypatch):
    def forbid_write(*args, **kwargs):
        pytest.fail("Read-only checks must not write weights or results")

    monkeypatch.setattr(PriorAdjustedCalibrator, "save", forbid_write)
    monkeypatch.setattr(benchmark, "write_json", forbid_write)
    assert benchmark.main(["--check", "--quick"]) == 0


def test_check_reports_stale_paper_summary_and_chart_data(tmp_path, monkeypatch, capsys):
    out = shutil.copytree(benchmark.OUT, tmp_path / "v27")
    monkeypatch.setattr(benchmark, "OUT", out)
    model_path = out / "v27_iclr25_clean_N60_codex_gpt-6.2-sol.json"
    data = benchmark.read_json(model_path)
    paper = data["rows"][0]
    paper["p_oracle_venue"] += 0.01
    benchmark.write_json(model_path, data)
    summary_path = out / "v27_benchmark_summary.json"
    summary = benchmark.read_json(summary_path)
    summary["iclr2023_oof"]["fused"]["roc_auc"] += 0.01
    summary["architecture_zero_shot"]["all"]["sol"]["roc_auc"] += 0.01
    benchmark.write_json(summary_path, summary)
    before = {path: path.read_bytes() for path in out.iterdir()}

    assert benchmark.main(["--check", "--quick"]) == 1
    errors = capsys.readouterr().err
    assert f"rows[{paper['paper_id']}].p_oracle_venue" in errors
    assert "iclr2023_oof.fused.roc_auc" in errors
    assert "architecture_zero_shot.all.sol.roc_auc" in errors
    assert before == {path: path.read_bytes() for path in out.iterdir()}


def test_only_quick_check_skips_bootstrap_limits():
    saved = {"roc_auc": 0.8, "roc_auc_ci95": [0.7, 0.9]}
    replay = {"roc_auc": 0.8 + 1e-12, "roc_auc_ci95": [0.7, 0.95]}
    assert not list(benchmark.differences(saved, replay, "metrics", quick=True))
    assert "roc_auc_ci95[1]" in next(benchmark.differences(saved, replay, "metrics"))


def test_quick_cannot_publish_incomplete_intervals():
    with pytest.raises(SystemExit, match="2"):
        benchmark.main(["--quick"])


@pytest.mark.parametrize("model", ["sol", "astra"])
def test_clean_predictions_match_cli_point_estimates(model):
    lw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_V2_JSON)
    pw = PriorAdjustedCalibrator.load(DEFAULT_WEIGHTS_PW_JSON)
    rate, noise, reviewers = lookup_venue_params("ICLR", 2025)
    path = benchmark.OUT / f"v27_iclr25_clean_N60_codex_gpt-6.2-{model}.json"
    for row in json.loads(path.read_text(encoding="utf-8"))["rows"]:
        # Same-year peers in this study. Monte Carlo samples only affect intervals.
        result = predict_fused_with_ci(
            lw, pw, benchmark.served_v2(row["features_v2"]), row, venue_accept_rate=rate,
            venue_noise_ratio=noise, venue_n_reviewers=reviewers, recency_logit_offset=0, n_mc=2,
        )
        assert row["p_1shot_venue"] == pytest.approx(result["p_single_shot"], abs=1e-8)
        assert row["p_oracle_venue"] == pytest.approx(result["p_accept"], abs=1e-8)


def test_architecture_charts_reproduce_benchmark_from_cache(monkeypatch):
    """Exercise the actual plot code, including the heights and ROC curves behind the labels."""
    summary = benchmark.read_json(benchmark.OUT / "v27_benchmark_summary.json")["architecture_zero_shot"]
    axes = {}

    def capture(fig, stem):
        axes[stem] = fig.axes[0]
        plots.plt.close(fig)

    monkeypatch.setattr(plots, "save_fig", capture)
    with plots.plt.rc_context():
        plots.main(["--arch-only"])

    bars = axes["paper_fig6_v25_unfiltered_and_arch"].containers
    for series, group in zip(bars, ("all", "post_cutoff_2026"), strict=True):
        assert series.datavalues[-1] == pytest.approx(summary[group]["sol"]["roc_auc"])

    curves = axes["paper_fig7_arch_zeroshot_detail"].lines
    for label, model in (("v2.7 Full Sol", "sol"), ("v2.7 Sol+Astra Ens", "ens")):
        curve = next(line for line in curves if line.get_label().startswith(label))
        assert auc(*curve.get_data()) == pytest.approx(summary["all"][model]["roc_auc"])


@pytest.fixture(scope="module", params=["html", "pdf"])
def report_text(request, tmp_path_factory):
    """Check both the source and the published PDF, ignoring layout and page headers."""
    if request.param == "html":
        html = build_full_iclr_html(tmp_path_factory.mktemp("figures"))
        text = unescape(re.sub(r"<[^>]+>", "", html.replace("<br/>", " ")))
    else:
        with pymupdf.open(benchmark.ROOT / "docs" / "P_Accept_Technical_Report.pdf") as doc:
            text = " ".join(page.get_text(clip=(0, 50, page.rect.width, page.rect.height - 50)) for page in doc)
    return " ".join(text.split()).replace("- ", "-")


def test_report_distinguishes_historical_tables_from_replay(report_text):
    # Check the prose separately so correct captions cannot hide stale cross-references.
    iclr = report_text.split("Figure 3:")[1].split("Table 6:")[0]
    historical, _, replay = iclr.partition("Figure 4 (right)")
    assert "Table 6" in historical and "v2.5" in historical
    assert "ECE 0.106" in historical and "ρ = 0.493" in historical
    assert "v2.7" in replay and "single-shot ECE 0.143" in replay and "ρ = 0.502" in replay

    summary = benchmark.read_json(benchmark.OUT / "v27_benchmark_summary.json")
    arch = summary["architecture_zero_shot"]
    transfer = report_text.split("Figure 5:")[1].split("Table 9:")[0]
    historical, _, replay = transfer.partition("Figure 6 (left)")
    assert "Tables 9 and 10" in historical and "v2.5" in historical
    assert "0.804 for Sol" in historical and "0.784 for the Sol+Astra ensemble" in historical
    assert "v2.7" in replay and f"{arch['all']['sol']['roc_auc']:.3f} for Sol" in replay
    assert f"{arch['all']['ens']['roc_auc']:.3f} for the Sol+Astra ensemble" in replay
    recent = arch["post_cutoff_2026"]["sol"]
    assert "0.773 with v2.5 (Table 9)" in replay
    assert f"{recent['roc_auc']:.3f} with v2.7 (Figure 4, left)" in replay
    lo, hi = recent["roc_auc_ci95"]
    assert f"[{lo:.3f}, {hi:.3f}]" in replay

    for mode in ("listwise", "fused"):
        m = summary["iclr2023_oof"][mode]
        assert f"v2.7 {mode} (AUC {m['roc_auc']:.3f}, ECE {m['ece']:.3f}, N = {m['n']})" in transfer


def test_report_uses_matched_2026_cohort(report_text):
    rows = benchmark.read_json(benchmark.RESULTS / "v25" / "v25_arch_val.json")["rows"]
    recent = [r for r in rows if r["year"] == 2026]
    n = len(recent)
    assert len({r["paper_id"] for r in recent}) == n
    awards = sum(r["is_award"] for r in recent)
    assert (n, awards, n - awards) == (20, 5, 15)
    assert f"{n} in 2026" in report_text.split("Table 3:")[1].split("Table 4:")[0]
    assert f"{n}-paper 2026 subset" in report_text.split("Figure 4:")[1].split("Table 8:")[0]
    transfer = report_text.split("Figure 5:")[1].split("Table 9:")[0]
    assert f"{n} papers published in 2026" in transfer
    assert f"{awards} award papers and {n - awards} regular papers" in transfer

    # The naive comparator must use the same paper IDs as each reported AUROC.
    full = benchmark.read_json(benchmark.RESULTS / "exp4_arch_validation.json")["codex:gpt-6.2-sol"]["rows"]
    naive = {r["paper_id"]: r["naive_overall_score"] for r in full}
    abstract = report_text.split("Table 1:")[0]
    arch = benchmark.read_json(benchmark.OUT / "v27_benchmark_summary.json")["architecture_zero_shot"]
    for cohort, group in ((rows, "all"), (recent, "post_cutoff_2026")):
        assert len(cohort) == arch[group]["n"]
        score = roc_auc_score([r["is_award"] for r in cohort], [naive[r["paper_id"]] for r in cohort])
        assert f"{arch[group]['sol']['roc_auc']:.3f} vs. {score:.3f} on the {len(cohort)}" in abstract


def test_published_figures_and_report_match_benchmark():
    """The source charts numbered 6 and 7 appear as Figures 4 and 6 in the PDF."""
    summary = benchmark.read_json(benchmark.OUT / "v27_benchmark_summary.json")
    oof = summary["iclr2023_oof"]
    sol = summary["iclr2025_clean_v1"]["all"]["sol"]["1shot"]
    arch = summary["architecture_zero_shot"]
    pooled = arch["all"]["sol"]["roc_auc"]
    recent = arch["post_cutoff_2026"]["sol"]["roc_auc"]
    ensemble = arch["all"]["ens"]["roc_auc"]

    with pymupdf.open(benchmark.ROOT / "docs" / "P_Accept_Technical_Report.pdf") as doc:
        text = " ".join(" ".join(page.get_text().split()) for page in doc)
    fig4 = text.split("Figure 4:")[1].split("Table 8:")[0]
    fig6 = text.split("Figure 6:")[1].split("Table 11:")[0]
    assert f"AUROC {pooled:.3f} and {recent:.3f}" in fig4
    assert "ρ = 0.502" in fig4 and "single-shot ECE is 0.143" in fig4
    assert f"AUROC {pooled:.3f} for Sol and {ensemble:.3f}" in fig6

    # Matplotlib preserves text labels as comments when exporting glyphs as paths.
    def svg(stem):
        path = benchmark.ROOT / "figures" / "paper" / f"paper_{stem}.svg"
        return path.read_text(encoding="utf-8")

    for mode in ("listwise", "fused"):
        score = oof[mode]["roc_auc"]
        assert f"AUC {score:.3f}" in svg("fig3_iclr_calibration")
        assert f"<!-- {score:.3f} -->" in svg("fig5_ablations")
    progression = svg("fig6_v25_unfiltered_and_arch")
    assert "ρ = 0.502 · 1-shot ECE = 0.143" in progression
    assert f"<!-- {pooled:.3f}" in progression
    assert f"<!-- {recent:.3f} -->" in progression
    roc = svg("fig7_arch_zeroshot_detail")
    assert f"v2.7 Full Sol ({pooled:.3f})" in roc
    assert f"v2.7 Sol+Astra Ens ({ensemble:.3f})" in roc
    for language in ("en", "zh"):
        hero = build_hero_charts.make_html(language)
        assert f"AUC {sol['roc_auc']:.3f}" in hero
        assert f"→ {pooled:.3f}" in hero
