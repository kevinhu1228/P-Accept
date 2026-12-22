"""Venue/preset catalog, model discovery, bundled examples, peer search, and v4.1 benchmarks."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any

import yaml

from p_accept.blind import RawPaper, _strip_preamble_keep_from_abstract, blind_pdf_file
from p_accept.calibration import PriorAdjustedCalibrator, load_calibrator
from p_accept.cli import (
    DEFAULT_WEIGHTS_V41_LW_JSON,
    _first_line_title,
    lookup_venue_page_limit,
    lookup_venue_params,
)
from p_accept.evaluators.cli_adapters import CODEX_REASONING_EFFORTS
from p_accept.evaluators.discovery import (
    API_BACKEND_DEFAULTS,
    _has_opencode_key,
    probe_ollama_model,
    resolve_evaluator_spec,
)
from p_accept.gui.contracts import GuiError
from p_accept.gui.files import FileRegistry
from p_accept.oral import search_oral_peers
from p_accept.presets import _presets_dir, list_presets, normalize_venue_name, reference_pool_choice, search_preset_peers
from p_accept.resources import bundled_path
from p_accept.sanity import classify_evaluator_model

_RECOMMENDED_MODELS: list[dict[str, str]] = [
    {"spec": "auto", "label": "Auto-detect best offline backend", "family": "auto", "tier": "auto"},
    {"spec": "host:subagent", "label": "Host Subagents (isolated agent session)", "family": "host", "tier": "unverified"},
    {"spec": "codex:gpt-6.3-astra", "label": "Codex · GPT-6.3 Astra", "family": "codex", "tier": "frontier"},
    {"spec": "codex:gpt-6.2-sol", "label": "Codex · GPT-6.2 Sol", "family": "codex", "tier": "frontier"},
    {"spec": "gemini:gemini-2.5-pro", "label": "Gemini · Gemini 2.5 Pro", "family": "gemini", "tier": "frontier"},
    {"spec": "openai:gpt-4.1", "label": "OpenAI · GPT-4.1", "family": "openai", "tier": "frontier"},
    {"spec": "openrouter:openai/gpt-4.1", "label": "OpenRouter · GPT-4.1", "family": "openrouter", "tier": "frontier"},
    {"spec": "deepseek:deepseek-reasoner", "label": "DeepSeek · Reasoner", "family": "deepseek", "tier": "frontier"},
    {"spec": "claude:default", "label": "Claude Code CLI", "family": "claude", "tier": "unverified"},
]


_CALIBRATOR_LOCK = threading.Lock()
_CACHED_CALIBRATOR: PriorAdjustedCalibrator | None = None


def compute_arbuzov_gamma(noise_ratio_v: float | None, n_reviewers: float | None) -> float | None:
    """Compute Arbuzov et al. (2026) slope multiplier gamma_v via the active v4.1 calibrator."""
    if noise_ratio_v is None or n_reviewers is None:
        return None
    global _CACHED_CALIBRATOR
    with _CALIBRATOR_LOCK:
        if _CACHED_CALIBRATOR is None:
            if not DEFAULT_WEIGHTS_V41_LW_JSON.is_file():
                return None
            loaded = load_calibrator(DEFAULT_WEIGHTS_V41_LW_JSON)
            if not isinstance(loaded, PriorAdjustedCalibrator):
                return None
            _CACHED_CALIBRATOR = loaded
        cal = _CACHED_CALIBRATOR
    return round(float(cal.venue_noise_gamma(float(noise_ratio_v), float(n_reviewers))), 4)


def _enrich_by_year(v_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_year_raw = v_cfg.get("by_year") if isinstance(v_cfg.get("by_year"), dict) else {}
    base_rate = float(v_cfg.get("default_accept_rate", 0.25))
    base_noise = float(v_cfg["noise_ratio_v"]) if v_cfg.get("noise_ratio_v") is not None else None
    base_rev = float(v_cfg["n_reviewers"]) if v_cfg.get("n_reviewers") is not None else None
    base_limit = int(v_cfg["main_body_page_limit"]) if v_cfg.get("main_body_page_limit") is not None else None
    enriched: dict[str, dict[str, Any]] = {}
    for raw_yr, raw_entry in by_year_raw.items():
        if not isinstance(raw_entry, dict):
            continue
        yr_noise = float(raw_entry["noise_ratio_v"]) if raw_entry.get("noise_ratio_v") is not None else base_noise
        yr_rev = float(raw_entry["n_reviewers"]) if raw_entry.get("n_reviewers") is not None else base_rev
        yr_rate = float(raw_entry["accept_rate"]) if raw_entry.get("accept_rate") is not None else base_rate
        yr_limit = int(raw_entry["main_body_page_limit"]) if raw_entry.get("main_body_page_limit") is not None else base_limit
        enriched[str(raw_yr)] = {
            **raw_entry,
            "accept_rate": round(yr_rate, 4),
            "noise_ratio_v": yr_noise,
            "n_reviewers": yr_rev,
            "arbuzov_gamma": compute_arbuzov_gamma(yr_noise, yr_rev),
            "main_body_page_limit": yr_limit,
        }
    return enriched


def _project_peer_match(match: dict[str, Any]) -> dict[str, Any]:
    projected = dict(match)
    pdf_url = str(match.get("pdf_url") or "").strip() or None
    doi = str(match.get("doi") or "").strip() or None
    openreview_id = str(match.get("openreview_id") or "").strip() or None
    arxiv_id = str(match.get("arxiv_id") or "").strip() or None
    raw_url = str(match.get("url") or "").strip() or None
    resolved_url = raw_url or pdf_url
    if not resolved_url and openreview_id:
        resolved_url = f"https://openreview.net/forum?id={openreview_id}"
    elif not resolved_url and doi:
        resolved_url = doi if doi.startswith(("http://", "https://")) else f"https://doi.org/{doi}"
    elif not resolved_url and arxiv_id:
        resolved_url = f"https://arxiv.org/abs/{arxiv_id}"
    if pdf_url:
        projected["pdf_url"] = pdf_url
    if doi:
        projected["doi"] = doi
    if openreview_id:
        projected["openreview_id"] = openreview_id
    if arxiv_id:
        projected["arxiv_id"] = arxiv_id
    if resolved_url:
        projected["url"] = resolved_url
    return projected


class CatalogService:
    """Read-only catalog over venues, presets, models, examples, peers, and benchmarks."""

    def __init__(
        self,
        files: FileRegistry,
        repo_root: Path | None = None,
        *,
        reports: Any = None,
    ) -> None:
        self._files = files
        self._repo_root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
        self._reports = reports
        self._lock = threading.Lock()
        self._benchmarks_cache: dict[str, Any] | None = None

    def get_presets(self, venue: str | None = None, year: int | None = None) -> dict[str, Any]:
        """Return merged `venues.yaml` + `data/presets/manifest.json` catalog metadata."""
        manifest = _load_manifest()
        all_presets: list[dict[str, Any]] = list(manifest.get("presets") or list_presets())
        venues_raw = _load_venues_yaml()

        presets_by_venue: dict[str, list[dict[str, Any]]] = {}
        for entry in all_presets:
            canon = normalize_venue_name(str(entry.get("venue") or ""))
            presets_by_venue.setdefault(canon.casefold(), []).append(entry)

        merged_venues: list[dict[str, Any]] = []
        filter_v = normalize_venue_name(venue).casefold() if venue else None
        seen_keys: set[str] = set()

        for v_name, v_cfg in venues_raw.items():
            if not isinstance(v_cfg, dict):
                continue
            key = normalize_venue_name(v_name).casefold()
            seen_keys.add(key)
            if filter_v and key != filter_v:
                continue
            v_presets = sorted(presets_by_venue.get(key, []), key=lambda p: int(p.get("year") or 0), reverse=True)
            pi_v, noise_v, n_rev = lookup_venue_params(v_name, year=year, warn=False)
            page_limit = lookup_venue_page_limit(v_name, year=year)
            by_year = _enrich_by_year(v_cfg)
            merged_venues.append({
                "venue": v_name,
                "full_name": str(v_cfg.get("full_name") or v_name),
                "domain": str(v_cfg.get("domain") or "general"),
                "open_review": bool(v_cfg.get("open_review", False)),
                "main_body_page_limit": page_limit,
                "default_accept_rate": float(v_cfg.get("default_accept_rate", 0.25)),
                "accept_rate": round(pi_v, 4),
                "noise_ratio_v": noise_v,
                "n_reviewers": n_rev,
                "arbuzov_gamma": compute_arbuzov_gamma(noise_v, n_rev),
                "by_year": by_year,
                "preset_years": [int(p["year"]) for p in v_presets if p.get("year") is not None],
                "paper_total": sum(int(p.get("count") or 0) for p in v_presets),
                "direct_pdf_total": sum(int(p.get("direct_pdf_count") or 0) for p in v_presets),
                "has_presets": bool(v_presets),
                "presets": v_presets,
            })

        # Include preset-only venues not listed in venues.yaml
        for key, v_presets in presets_by_venue.items():
            if key in seen_keys or (filter_v and key != filter_v):
                continue
            canon = normalize_venue_name(str(v_presets[0].get("venue") or key))
            merged_venues.append({
                "venue": canon,
                "full_name": canon,
                "domain": str(v_presets[0].get("domain") or "general"),
                "open_review": False,
                "main_body_page_limit": None,
                "default_accept_rate": 0.25,
                "accept_rate": 0.25,
                "noise_ratio_v": None,
                "n_reviewers": None,
                "arbuzov_gamma": None,
                "by_year": {},
                "preset_years": sorted([int(p["year"]) for p in v_presets if p.get("year") is not None], reverse=True),
                "paper_total": sum(int(p.get("count") or 0) for p in v_presets),
                "direct_pdf_total": sum(int(p.get("direct_pdf_count") or 0) for p in v_presets),
                "has_presets": True,
                "presets": v_presets,
            })

        filtered_presets = [
            p for p in all_presets
            if (not filter_v or normalize_venue_name(str(p.get("venue") or "")).casefold() == filter_v)
            and (year is None or int(p.get("year") or 0) == int(year))
        ]
        total_conf = int(manifest.get("total_conferences") or len(all_presets))
        total_papers = int(manifest.get("total_papers") or sum(int(p.get("count") or 0) for p in all_presets))
        return {
            "venues": merged_venues,
            "presets": filtered_presets,
            "total_conferences": total_conf,
            "total_papers": total_papers,
        }

    def get_models(self) -> dict[str, Any]:
        """Discover available offline evaluator backends and model capability tiers."""
        default_spec, default_reason = resolve_evaluator_spec(
            "auto",
            ollama_probe_fn=lambda: probe_ollama_model(timeout=0.35),
        )
        default_cls = classify_evaluator_model(default_spec)
        detected = _detect_backends()
        return {
            "default_spec": default_spec,
            "default_reason": default_reason,
            "default_classification": default_cls,
            "recommended_models": [
                {**m, "classification": classify_evaluator_model(m["spec"])}
                for m in _RECOMMENDED_MODELS
            ],
            "detected_backends": detected,
            "codex_efforts": list(CODEX_REASONING_EFFORTS),
        }

    def get_examples(self) -> list[dict[str, Any]]:
        """Auto-register bundled `examples/*.json` and matching PDF/MD artifacts."""
        ex_dir = self._find_examples_dir()
        if ex_dir is None or not ex_dir.is_dir():
            return []
        self._files.security.authorize_root(ex_dir)
        results: list[dict[str, Any]] = []
        for json_path in sorted(ex_dir.glob("*.json")):
            try:
                data = json.loads(json_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            json_rec = self._files.register_path(json_path, role="report_json")
            stem = json_path.stem
            pdf_id = self._register_if_exists(ex_dir / f"{stem}.pdf", "report_pdf")
            pdf_zh_id = self._register_if_exists(ex_dir / f"{stem}_zh.pdf", "report_pdf")
            md_id = self._register_if_exists(ex_dir / f"{stem}.md", "report_md")
            report_id = None
            if self._reports is not None:
                try:
                    report_id = self._reports.load_report(json_rec["id"])["report_id"]
                except GuiError:
                    report_id = None
            cal = data.get("calibration") if isinstance(data.get("calibration"), dict) else {}
            pos = cal.get("positioning") if isinstance(cal.get("positioning"), dict) else {}
            results.append({
                "id": stem,
                "report_id": report_id,
                "title": str(data.get("candidate_title") or stem),
                "venue": data.get("venue"),
                "year": data.get("year"),
                "p_accept": cal.get("p_accept"),
                "tier_key": pos.get("tier_key"),
                "tier_label": pos.get("label_en") or pos.get("tier_label") or pos.get("tier_key"),
                "json_id": json_rec["id"],
                "pdf_id": pdf_id,
                "pdf_zh_id": pdf_zh_id,
                "md_id": md_id,
            })
        return results

    def search_peers(
        self,
        candidate_path: Path,
        *,
        venue: str,
        year: int | None = None,
        ref_year: int | None = None,
        ref_venue: str | None = None,
        top: int = 15,
        oral_only: bool = False,
    ) -> dict[str, Any]:
        """Run 0-token local TF-IDF peer search against bundled accepted-paper catalogs."""
        if not candidate_path.is_file():
            raise GuiError(404, "FILE_NOT_FOUND", f"Candidate not found: {candidate_path.name}")
        try:
            ref_venue, ref_year = reference_pool_choice(venue, year, ref_venue, ref_year)
        except ValueError as exc:
            raise GuiError(400, "INVALID_FIELD", str(exc), field="ref_venue") from exc
        clamped_top = max(1, min(50, int(top)))
        candidate = _load_candidate_paper(candidate_path)
        if oral_only:
            preset, matches, _ = search_oral_peers(
                candidate,
                ref_venue,
                target_year=year,
                ref_year=ref_year,
                top_k=clamped_top,
                allow_spotlight_fallback=False,
                min_required=1,
            )
        else:
            query_text = candidate.abstract or candidate.raw_text
            if candidate_path.suffix.lower() == ".pdf" and not candidate.abstract:
                abstract, _, _ = _strip_preamble_keep_from_abstract(candidate.raw_text, title=candidate.title)
                query_text = abstract or candidate.raw_text
            preset, matches = search_preset_peers(
                query_text,
                ref_venue,
                target_year=year,
                ref_year=ref_year,
                top_k=clamped_top,
                candidate_title=candidate.title,
            )
        page_limit = lookup_venue_page_limit(venue, year=year)
        return {
            "preset": preset,
            "main_body_page_limit": page_limit,
            "matches": [_project_peer_match(m) for m in matches],
        }

    def get_benchmarks(self) -> dict[str, Any]:
        """Return verified P-Accept v4.1 benchmark statistics from results/README/RESULTS."""
        with self._lock:
            if self._benchmarks_cache is not None:
                return self._benchmarks_cache
        data = _build_v41_benchmarks(self._repo_root)
        with self._lock:
            self._benchmarks_cache = data
        return data

    def _find_examples_dir(self) -> Path | None:
        for cand in (self._repo_root / "examples", bundled_path("examples")):
            if cand.is_dir():
                return cand.resolve()
        return None

    def _register_if_exists(self, path: Path, role: str) -> str | None:
        if not path.is_file():
            return None
        try:
            return str(self._files.register_path(path, role=role)["id"])
        except GuiError:
            return None


def _load_manifest() -> dict[str, Any]:
    manifest_path = _presets_dir() / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_venues_yaml() -> dict[str, Any]:
    venues_path = bundled_path("configs", "venues.yaml")
    if not venues_path.is_file():
        return {}
    try:
        cfg = yaml.safe_load(venues_path.read_text(encoding="utf-8")) or {}
        venues = cfg.get("venues") if isinstance(cfg, dict) else {}
        return venues if isinstance(venues, dict) else {}
    except (OSError, yaml.YAMLError):
        return {}


def _load_candidate_paper(path: Path) -> RawPaper:
    if path.suffix.lower() == ".pdf":
        return blind_pdf_file(path, paper_id=f"CAND_{path.stem}", label="candidate")
    text = path.read_text(encoding="utf-8", errors="replace")
    title = _first_line_title(text) if path.suffix.lower() in {".txt", ".md"} else ""
    return RawPaper(
        paper_id=f"CAND_{path.stem}",
        title=title or path.stem,
        raw_text=text,
        source_path=str(path),
        label="candidate",
    )


def _detect_backends() -> list[dict[str, Any]]:
    backends: list[dict[str, Any]] = [
        {"id": "host", "label": "Host Subagents", "spec": "host:subagent", "available": True, "detail": "Isolated subagent bridge"},
    ]
    backends.append({
        "id": "codex",
        "label": "Codex CLI",
        "spec": f"codex:{os.environ.get('P_ACCEPT_CODEX_MODEL', 'gpt-6.2-sol')}",
        "available": bool(shutil.which("codex")),
        "detail": "CLI found" if shutil.which("codex") else "not installed",
    })
    for provider, env_var, default_spec, override_var in API_BACKEND_DEFAULTS:
        has_key = bool((os.environ.get(env_var) or "").strip() or _has_opencode_key(provider))
        override_m = (os.environ.get(override_var) or "").strip()
        spec = f"{provider}:{override_m}" if override_m else default_spec
        backends.append({
            "id": provider,
            "label": provider.capitalize(),
            "spec": spec,
            "available": has_key,
            "detail": f"{env_var} set" if has_key else f"{env_var} unset",
        })
    claude_ok = bool(shutil.which("claude"))
    backends.append({
        "id": "claude",
        "label": "Claude Code CLI",
        "spec": "claude:default",
        "available": claude_ok,
        "detail": "CLI found" if claude_ok else "not installed",
    })
    ollama_tag = probe_ollama_model(timeout=0.3)
    backends.append({
        "id": "ollama",
        "label": "Ollama (local)",
        "spec": f"ollama:{ollama_tag}" if ollama_tag else "ollama:auto",
        "available": bool(ollama_tag),
        "detail": f"detected {ollama_tag}" if ollama_tag else "daemon unreachable",
    })
    return backends


def _build_v41_benchmarks(repo_root: Path) -> dict[str, Any]:
    summary_path = repo_root / "results" / "v41" / "v41_cv_summary.json"
    source_label = "results/v41/v41_cv_summary.json"
    raw: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw = loaded
        except (OSError, ValueError):
            raw = {}
    else:
        source_label = "RESULTS.md / README.md"

    return {
        "version": "v4.2",
        "source": source_label,
        "headline": [
            {
                "id": "iclr2023_oof_fused",
                "split": "ICLR 2023 OOF (Fused)",
                "n": 120,
                "metric": "ROC-AUC",
                "value": 0.824,
                "ci95": [0.743, 0.897],
                "notes": "PR-AUC 0.761 · Brier 0.174 · ECE 0.091",
            },
            {
                "id": "iclr2023_oof_listwise",
                "split": "ICLR 2023 OOF (Listwise)",
                "n": 200,
                "metric": "ROC-AUC",
                "value": 0.778,
                "ci95": [0.711, 0.840],
                "notes": "ECE 0.042 · Brier 0.187 · mean pred 0.408 vs empirical 0.410",
            },
            {
                "id": "iclr2025_sol",
                "split": "ICLR 2025 Held-Out (GPT-6.2-Sol)",
                "n": 60,
                "metric": "ROC-AUC",
                "value": 0.723,
                "ci95": [0.581, 0.844],
                "notes": "Spearman ρ = 0.494 (p = 6.0e-5)",
            },
            {
                "id": "iclr2025_ensemble",
                "split": "ICLR 2025 Held-Out (Ensemble)",
                "n": 60,
                "metric": "Inter-Model ρ",
                "value": 0.937,
                "ci95": None,
                "notes": "ROC-AUC 0.713 [0.572, 0.837] · Pearson 0.930 · MAE 0.053",
            },
            {
                "id": "arch_zeroshot",
                "split": "Architecture Zero-Shot (ISCA/ASPLOS/MICRO/HPCA)",
                "n": 45,
                "metric": "ROC-AUC",
                "value": 0.778,
                "ci95": [0.611, 0.912],
                "notes": "Mann-Whitney p = 0.00136 · lift +24.4 pp (naive GPT 0.529)",
            },
            {
                "id": "arch_2026",
                "split": "Architecture 2026 Post-Cutoff",
                "n": 20,
                "metric": "ROC-AUC",
                "value": 0.707,
                "ci95": [0.443, 0.934],
                "notes": "Anti-memorization check · lift +12.1 pp",
            },
            {
                "id": "safe_toy_guard",
                "split": "Safe-Toy Stress Test",
                "n": 243,
                "metric": "Inversion Rate",
                "value": 0.0,
                "ci95": None,
                "notes": "0 / 243 inversions · Real 0.559 vs Toy 0.357 (+0.202)",
            },
        ],
        "iclr2025_tiers": [
            {"tier": "Withdrawn", "p_oracle": 0.0639},
            {"tier": "Desk-Rejected", "p_oracle": 0.2341},
            {"tier": "Reject", "p_oracle": 0.3235},
            {"tier": "Poster", "p_oracle": 0.3686},
            {"tier": "Spotlight", "p_oracle": 0.4484},
            {"tier": "Oral", "p_oracle": 0.7165},
        ],
        "iclr2025_tiers_model": "GPT-6.2-Sol",
        "has_raw_summary": bool(raw),
    }
