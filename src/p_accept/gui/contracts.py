"""Shared typed contracts and strict input validation for the P-Accept GUI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from p_accept.presets import reference_pool_choice
from p_accept.protocol import TOKEN_MODES

_REF_SELECTIONS = ("topic_matched", "random")
_LANGS = ("en", "zh")
_CODEX_EFFORTS = ("low", "medium", "high", "xhigh")


class GuiError(Exception):
    """Structured HTTP-layer error returned consistently by the GUI API."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        field: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status = int(status)
        self.code = str(code)
        self.message = str(message)
        self.field = field

    def to_payload(self) -> dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "field": self.field,
            }
        }


def _require_str(raw: dict[str, Any], name: str, *, allow_empty: bool = False) -> str:
    val = raw[name]
    if not isinstance(val, str):
        raise GuiError(400, "INVALID_FIELD", f"{name} must be a string", field=name)
    text = val.strip()
    if not allow_empty and not text:
        raise GuiError(400, "INVALID_FIELD", f"{name} must not be empty", field=name)
    return text


def _opt_str(raw: dict[str, Any], name: str) -> str | None:
    if name not in raw or raw[name] is None:
        return None
    if not isinstance(raw[name], str):
        raise GuiError(400, "INVALID_FIELD", f"{name} must be a string or null", field=name)
    text = raw[name].strip()
    return text or None


def _opt_bool(raw: dict[str, Any], name: str, default: bool) -> bool:
    if name not in raw:
        return default
    val = raw[name]
    if not isinstance(val, bool):
        raise GuiError(400, "INVALID_FIELD", f"{name} must be a boolean", field=name)
    return val


def _check_int(
    val: Any,
    name: str,
    *,
    lo: int,
    hi: int,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise GuiError(400, "INVALID_FIELD", f"{name} must be an integer", field=name)
    if val < lo or val > hi:
        raise GuiError(400, "INVALID_FIELD", f"{name} must be in [{lo}, {hi}]", field=name)
    return val


def _opt_int(raw: dict[str, Any], name: str, bounds: tuple[int, int]) -> int | None:
    if name not in raw or raw[name] is None:
        return None
    return _check_int(raw[name], name, lo=bounds[0], hi=bounds[1])


def _req_int(raw: dict[str, Any], name: str, default: int, bounds: tuple[int, int]) -> int:
    if name not in raw:
        return default
    return _check_int(raw[name], name, lo=bounds[0], hi=bounds[1])


def _opt_float(
    raw: dict[str, Any],
    name: str,
    bounds: tuple[float, float],
    *,
    strict: bool = False,
) -> float | None:
    if name not in raw or raw[name] is None:
        return None
    val = raw[name]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise GuiError(400, "INVALID_FIELD", f"{name} must be a number", field=name)
    num = float(val)
    lo, hi = bounds
    out_of_range = (num <= lo or num >= hi) if strict else (num < lo or num > hi)
    if num != num or out_of_range:
        op = ("(", ")") if strict else ("[", "]")
        raise GuiError(400, "INVALID_FIELD", f"{name} must be in {op[0]}{lo}, {hi}{op[1]}", field=name)
    return num


def _choice(raw: dict[str, Any], name: str, allowed: tuple[str, ...], default: str) -> str:
    if name not in raw:
        return default
    val = _require_str(raw, name)
    if val not in allowed:
        raise GuiError(400, "INVALID_FIELD", f"{name} must be one of {list(allowed)}", field=name)
    return val


@dataclass(frozen=True)
class EvaluationRequest:
    """Strictly validated evaluation configuration shared across HTTP and jobs."""

    candidate_id: str
    venue: str
    year: int | None = None
    refs_id: str | None = None
    oral_refs_id: str | None = None
    ref_year: int | None = None
    ref_topic: str = ""
    ref_selection: str = "topic_matched"
    accept_rate: float | None = None
    main_page_limit: int | None = None
    token_mode: str = "save"
    k: int | None = None
    permutations: int | None = None
    model: str = "auto"
    codex_reasoning_effort: str | None = None
    ensemble_model: str | None = None
    lang: str = "en"
    vision: bool = True
    pairwise: bool = True
    swap_pairwise: bool = True
    pairwise_alpha: float = 0.35
    noise_scaling: bool = True
    oral: bool = True
    oral_k: int | None = None
    oral_awards: int = 3
    recency_offset: float | None = None
    max_chars: int = 70000
    workers: int = 6
    seed: int = 42
    use_cache: bool = True
    allow_nonstandard_protocol: str | None = None
    allow_weak_model: str | None = None
    ref_venue: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "EvaluationRequest":
        """Parse and validate a raw JSON dict, rejecting unknown keys."""
        if not isinstance(raw, dict):
            raise GuiError(400, "INVALID_BODY", "Request body must be a JSON object")
        allowed_keys = set(cls.__dataclass_fields__.keys())
        unknown = sorted(set(raw.keys()) - allowed_keys)
        if unknown:
            raise GuiError(
                400,
                "UNKNOWN_FIELD",
                f"Unknown field(s): {', '.join(unknown)}",
                field=unknown[0],
            )
        for required in ("candidate_id", "venue"):
            if required not in raw:
                raise GuiError(400, "MISSING_FIELD", f"{required} is required", field=required)

        effort = _opt_str(raw, "codex_reasoning_effort")
        if effort is not None and effort not in _CODEX_EFFORTS:
            raise GuiError(
                400,
                "INVALID_FIELD",
                f"codex_reasoning_effort must be one of {list(_CODEX_EFFORTS)}",
                field="codex_reasoning_effort",
            )
        alpha = _opt_float(raw, "pairwise_alpha", (0.0, 1.0)) if "pairwise_alpha" in raw else 0.35
        if alpha is None:
            raise GuiError(400, "INVALID_FIELD", "pairwise_alpha must be a number", field="pairwise_alpha")

        venue = _require_str(raw, "venue")
        year = _opt_int(raw, "year", (1990, 2100))
        ref_venue = _opt_str(raw, "ref_venue")
        ref_year = _opt_int(raw, "ref_year", (1990, 2100))
        if ref_venue:
            try:
                ref_venue, ref_year = reference_pool_choice(venue, year, ref_venue, ref_year)
            except ValueError as exc:
                raise GuiError(400, "INVALID_FIELD", str(exc), field="ref_venue") from exc

        return cls(
            candidate_id=_require_str(raw, "candidate_id"),
            venue=venue,
            year=year,
            ref_venue=ref_venue,
            refs_id=_opt_str(raw, "refs_id"),
            oral_refs_id=_opt_str(raw, "oral_refs_id"),
            ref_year=ref_year,
            ref_topic=_require_str(raw, "ref_topic", allow_empty=True) if "ref_topic" in raw else "",
            ref_selection=_choice(raw, "ref_selection", _REF_SELECTIONS, "topic_matched"),
            accept_rate=_opt_float(raw, "accept_rate", (0.0, 1.0), strict=True),
            main_page_limit=_opt_int(raw, "main_page_limit", (1, 100)),
            token_mode=_choice(raw, "token_mode", TOKEN_MODES, "save"),
            k=_opt_int(raw, "k", (1, 50)),
            permutations=_opt_int(raw, "permutations", (1, 20)),
            model=_require_str(raw, "model") if "model" in raw else "auto",
            codex_reasoning_effort=effort,
            ensemble_model=_opt_str(raw, "ensemble_model"),
            lang=_choice(raw, "lang", _LANGS, "en"),
            vision=_opt_bool(raw, "vision", True),
            pairwise=_opt_bool(raw, "pairwise", True),
            swap_pairwise=_opt_bool(raw, "swap_pairwise", True),
            pairwise_alpha=alpha,
            noise_scaling=_opt_bool(raw, "noise_scaling", True),
            oral=_opt_bool(raw, "oral", True),
            oral_k=_opt_int(raw, "oral_k", (1, 50)),
            oral_awards=_req_int(raw, "oral_awards", 3, (0, 20)),
            recency_offset=_opt_float(raw, "recency_offset", (-5.0, 5.0)),
            max_chars=_req_int(raw, "max_chars", 70000, (1000, 300000)),
            workers=_req_int(raw, "workers", 6, (1, 32)),
            seed=_req_int(raw, "seed", 42, (0, 2_147_483_647)),
            use_cache=_opt_bool(raw, "use_cache", True),
            allow_nonstandard_protocol=_opt_str(raw, "allow_nonstandard_protocol"),
            allow_weak_model=_opt_str(raw, "allow_weak_model"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LaunchConfig:
    """Resolved CLI launch configuration for the local GUI server."""

    host: str = "127.0.0.1"
    port: int = 0
    workspace: Path = Path(".p_accept_gui")
    open_browser: bool = True
    background: bool = False
    candidate: Path | None = None
    refs_dir: Path | None = None
    venue: str | None = None
    year: int | None = None
    report: Path | None = None
    cwd: Path = field(default_factory=Path.cwd)


__all__ = ["EvaluationRequest", "GuiError", "LaunchConfig"]
