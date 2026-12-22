"""Protocol, model-capability, venue, and page-limit preflight validation."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from p_accept.cli import lookup_venue_page_limit, lookup_venue_params
from p_accept.evaluators.discovery import resolve_evaluator_spec
from p_accept.gui.catalog import compute_arbuzov_gamma
from p_accept.gui.contracts import EvaluationRequest
from p_accept.gui.files import FileRegistry
from p_accept.gui.pdf import PdfService
from p_accept.protocol import (
    default_k_for_token_mode,
    default_permutations_for_token_mode,
    normalize_token_mode,
    validate_protocol_args,
)
from p_accept.sanity import classify_evaluator_model, validate_model_gate


class PreflightService:
    """Validates EvaluationRequest against core P-Accept protocol & sanity gates."""

    def __init__(self, files: FileRegistry, pdf: PdfService) -> None:
        self._files = files
        self._pdf = pdf

    def check(self, req: EvaluationRequest) -> dict[str, Any]:
        """Run 0-token preflight checks and return structured warnings, deviations, and CLI preview."""
        cand_rec = self._files.get_record(req.candidate_id)
        cand_path: Path = cand_rec["path"]
        token_mode = normalize_token_mode(req.token_mode)
        eff_k = int(req.k) if req.k is not None else default_k_for_token_mode(token_mode)
        eff_perms = int(req.permutations) if req.permutations is not None else default_permutations_for_token_mode(token_mode)
        eff_oral_k = int(req.oral_k) if req.oral_k is not None else default_k_for_token_mode(token_mode)

        ns = _to_cli_namespace(req, cand_path=cand_path, eff_k=eff_k, eff_perms=eff_perms)
        all_devs = validate_protocol_args(ns)
        explicit_model_devs = set(validate_model_gate(_explicit_models(req)))
        protocol_devs = [d for d in all_devs if d not in explicit_model_devs]

        resolved_model, resolved_reason = resolve_evaluator_spec(req.model or "auto")
        models_to_check = [resolved_model]
        if req.ensemble_model:
            ens_resolved, _ = resolve_evaluator_spec(req.ensemble_model)
            models_to_check.append(ens_resolved)
        model_devs = validate_model_gate(models_to_check)
        model_info = classify_evaluator_model(resolved_model)

        yaml_pi, noise_v, n_rev = lookup_venue_params(req.venue, year=req.year, warn=False)
        eff_pi = float(req.accept_rate) if req.accept_rate is not None else yaml_pi
        venue_known_limit = lookup_venue_page_limit(req.venue, year=req.year)
        eff_limit = req.main_page_limit if req.main_page_limit is not None else venue_known_limit
        page_check = self._pdf.page_check(
            cand_path,
            venue=req.venue,
            year=req.year,
            main_page_limit=eff_limit,
        )

        warnings = _collect_warnings(req, model_info=model_info, page_check=page_check, resolved_model=resolved_model)
        proto_override = bool((req.allow_nonstandard_protocol or "").strip())
        weak_override = bool((req.allow_weak_model or "").strip())
        req_proto_override = bool(protocol_devs) and not proto_override
        req_weak_override = bool(model_devs) and not weak_override

        cli_preview = _build_cli_preview(
            req,
            cand_name=cand_rec["name"],
            refs_name=self._files.public_record(req.refs_id)["name"] if req.refs_id else None,
            oral_refs_name=self._files.public_record(req.oral_refs_id)["name"] if req.oral_refs_id else None,
        )
        return {
            "cli_preview": cli_preview,
            "compliant": (not protocol_devs and not model_devs),
            "protocol_deviations": protocol_devs,
            "model_deviations": model_devs,
            "requires_protocol_override": req_proto_override,
            "requires_weak_override": req_weak_override,
            "warnings": warnings,
            "venue_info": {
                "venue": req.venue,
                "year": req.year,
                "accept_rate": round(eff_pi, 4),
                "default_accept_rate": round(yaml_pi, 4),
                "noise_ratio_v": noise_v if req.noise_scaling else None,
                "n_reviewers": n_rev if req.noise_scaling else None,
                "arbuzov_gamma": compute_arbuzov_gamma(noise_v, n_rev) if req.noise_scaling else 1.0,
                "main_body_page_limit": eff_limit,
            },
            "page_check": page_check,
            "resolved_model": resolved_model,
            "resolved_model_reason": resolved_reason,
            "model_tier": model_info["tier"],
            "effective_k": eff_k,
            "effective_permutations": eff_perms,
            "effective_oral_k": eff_oral_k,
        }


def _explicit_models(req: EvaluationRequest) -> list[str]:
    return [
        str(m).strip()
        for m in (req.model, req.ensemble_model)
        if m and str(m).strip().lower() != "auto"
    ]


def _to_cli_namespace(
    req: EvaluationRequest,
    *,
    cand_path: Path,
    eff_k: int,
    eff_perms: int,
) -> argparse.Namespace:
    return argparse.Namespace(
        candidate=str(cand_path),
        venue=req.venue,
        year=req.year,
        ref_year=req.ref_year,
        ref_selection=req.ref_selection,
        token_mode=req.token_mode,
        k=eff_k,
        permutations=eff_perms,
        pipeline="v2",
        prompt_version="v4_1",
        no_vision=not req.vision,
        no_pairwise=not req.pairwise,
        no_swap_pairwise=not req.swap_pairwise,
        joint_dims=False,
        no_noise_scaling=not req.noise_scaling,
        model=req.model,
        ensemble_model=req.ensemble_model,
    )


def _collect_warnings(
    req: EvaluationRequest,
    *,
    model_info: dict[str, Any],
    page_check: dict[str, Any],
    resolved_model: str,
) -> list[str]:
    warnings: list[str] = []
    if page_check.get("status") in {"reject", "warn"}:
        warnings.append(str(page_check["message"]))
    if model_info["tier"] == "unverified":
        warnings.append(f"Evaluator '{resolved_model}' is unverified; runtime peer-tier sanity check will audit discrimination.")
    if req.token_mode == "min":
        warnings.append("Min token mode uses K=6 peers and M=1 permutation (marked as non-standard override on the receipt).")
    if not req.refs_id:
        warnings.append("Auto-fetching prior-year peers requires network access during Step 1 before offline evaluation begins.")
    if req.compare_iclr_2027:
        warnings.append("The separate ICLR 2027 evaluation fetches its own peers and uses additional quota.")
    return warnings


def _build_cli_preview(
    req: EvaluationRequest,
    *,
    cand_name: str,
    refs_name: str | None,
    oral_refs_name: str | None,
) -> list[str]:
    cmd = ["p-accept", "evaluate", "--candidate", cand_name, "--venue", req.venue]
    if req.year is not None:
        cmd += ["--year", str(req.year)]
    if req.compare_iclr_2027:
        cmd.append("--compare-iclr-2027")
    if refs_name:
        cmd += ["--refs-dir", refs_name]
    if oral_refs_name:
        cmd += ["--oral-refs-dir", oral_refs_name]
    if req.ref_year is not None:
        cmd += ["--ref-year", str(req.ref_year)]
    if req.ref_topic.strip():
        cmd += ["--ref-topic", req.ref_topic.strip()]
    if req.ref_selection != "topic_matched":
        cmd += ["--ref-selection", req.ref_selection]
    if req.accept_rate is not None:
        cmd += ["--accept-rate", f"{req.accept_rate:.4g}"]
    if req.main_page_limit is not None:
        cmd += ["--main-page-limit", str(req.main_page_limit)]
    if req.token_mode != "save":
        cmd += ["--token-mode", req.token_mode]
    if req.k is not None:
        cmd += ["--k", str(req.k)]
    if req.permutations is not None:
        cmd += ["--permutations", str(req.permutations)]
    if req.model and req.model != "auto":
        cmd += ["--model", req.model]
    if req.codex_reasoning_effort:
        cmd += ["--codex-reasoning-effort", req.codex_reasoning_effort]
    if req.ensemble_model:
        cmd += ["--ensemble-model", req.ensemble_model]
    if req.lang != "en":
        cmd += ["--lang", req.lang]
    if not req.vision:
        cmd.append("--no-vision")
    if not req.pairwise:
        cmd.append("--no-pairwise")
    if not req.swap_pairwise:
        cmd.append("--no-swap-pairwise")
    if req.pairwise_alpha != 0.35:
        cmd += ["--pairwise-alpha", f"{req.pairwise_alpha:.3g}"]
    if not req.noise_scaling:
        cmd.append("--no-noise-scaling")
    if not req.oral:
        cmd.append("--no-oral")
    if req.oral_k is not None:
        cmd += ["--oral-k", str(req.oral_k)]
    if req.oral_awards != 3:
        cmd += ["--oral-awards", str(req.oral_awards)]
    if req.recency_offset is not None:
        cmd += ["--recency-offset", f"{req.recency_offset:.3g}"]
    if req.max_chars != 70000:
        cmd += ["--max-chars", str(req.max_chars)]
    if req.workers != 6:
        cmd += ["--workers", str(req.workers)]
    if req.seed != 42:
        cmd += ["--seed", str(req.seed)]
    if not req.use_cache:
        cmd.append("--no-cache")
    if (req.allow_nonstandard_protocol or "").strip():
        cmd += ["--allow-nonstandard-protocol", req.allow_nonstandard_protocol.strip()]
    if (req.allow_weak_model or "").strip():
        cmd += ["--allow-weak-model", req.allow_weak_model.strip()]
    cmd += ["--out", "report.pdf"]
    return cmd
