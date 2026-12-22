"""REST and SSE route dispatch for the P-Accept local GUI workbench."""

from __future__ import annotations

import json
import re
import threading
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from p_accept import __version__
from p_accept.gui.contracts import EvaluationRequest, GuiError
from p_accept.protocol import (
    DEFAULT_TOKEN_MODE,
    LOW_TOKEN_MODE_PERMUTATIONS,
    MIN_MODE_K,
    STANDARD_MIN_K,
    STANDARD_MIN_PERMUTATIONS,
    TOKEN_MODES,
)

_MAX_JSON_BYTES = 2 * 1024 * 1024
_MAX_UPLOAD_BYTES = 100 * 1024 * 1024
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

_RE_FILE = re.compile(r"^/api/files/([^/]+)$")
_RE_FILE_CONTENT = re.compile(r"^/api/files/([^/]+)/content$")
_RE_FILE_PAGE = re.compile(r"^/api/files/([^/]+)/pages/([0-9]+)$")
_RE_FILE_PAGE_CHECK = re.compile(r"^/api/files/([^/]+)/page-check$")
_RE_FILE_BLIND_PREVIEW = re.compile(r"^/api/files/([^/]+)/blind-preview$")
_RE_JOB = re.compile(r"^/api/jobs/([^/]+)$")
_RE_JOB_CANCEL = re.compile(r"^/api/jobs/([^/]+)/cancel$")
_RE_JOB_HANDOFF = re.compile(r"^/api/jobs/([^/]+)/handoff$")
_RE_JOB_WATCH = re.compile(r"^/api/jobs/([^/]+)/watch$")
_RE_REPORT = re.compile(r"^/api/reports/([^/]+)$")
_RE_REPORT_RENDER = re.compile(r"^/api/reports/([^/]+)/render$")


def _validate_id(raw: str, label: str = "id") -> str:
    val = unquote(raw)
    if not _SAFE_ID_RE.match(val):
        raise GuiError(400, "INVALID_ID", f"Invalid {label}: {raw!r}", field=label)
    return val


def _query_one(qs: dict[str, list[str]], key: str) -> str | None:
    vals = qs.get(key)
    if not vals:
        return None
    val = vals[0].strip()
    return val if val else None


def _query_int(qs: dict[str, list[str]], key: str, default: int | None = None) -> int | None:
    raw = _query_one(qs, key)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise GuiError(400, "INVALID_QUERY", f"Query parameter {key!r} must be an integer", field=key) from None


def _read_json_body(handler: Any) -> dict[str, Any]:
    raw_len = handler.headers.get("Content-Length")
    if raw_len is None:
        return {}
    try:
        length = int(raw_len)
    except ValueError:
        raise GuiError(400, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header") from None
    if length < 0:
        raise GuiError(400, "INVALID_CONTENT_LENGTH", "Content-Length must be non-negative")
    if length > _MAX_JSON_BYTES:
        raise GuiError(413, "PAYLOAD_TOO_LARGE", f"JSON body exceeds {_MAX_JSON_BYTES} bytes")
    if length == 0:
        handler._body_consumed = True
        return {}
    body = handler.rfile.read(length)
    handler._body_consumed = True
    try:
        parsed = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GuiError(400, "INVALID_JSON", f"Malformed JSON request body: {exc}") from None
    if not isinstance(parsed, dict):
        raise GuiError(400, "INVALID_BODY", "Request body must be a JSON object")
    return parsed


def _require_session(handler: Any, ctx: Any) -> None:
    cookie_hdr = handler.headers.get("Cookie")
    token_hdr = handler.headers.get("X-P-Accept-Token")
    if not ctx.security.verify_session(cookie_hdr, token_header=token_hdr):
        raise GuiError(401, "UNAUTHORIZED", "Valid session cookie required")


def _require_csrf(handler: Any, ctx: Any) -> None:
    csrf_hdr = handler.headers.get("X-CSRF-Token")
    if not ctx.security.verify_csrf(csrf_hdr):
        raise GuiError(403, "INVALID_CSRF", "Missing or invalid X-CSRF-Token header")


def _handle_session(handler: Any, ctx: Any) -> None:
    body = _read_json_body(handler)
    token = body.get("token", "")
    if not isinstance(token, str):
        raise GuiError(400, "INVALID_FIELD", "token must be a string", field="token")
    cookie_val, csrf = ctx.security.exchange_bootstrap_token(token)
    cookie_hdr = f"{ctx.security.session_cookie_name}={cookie_val}; HttpOnly; SameSite=Strict; Path=/"
    handler.send_json(200, {"csrf_token": csrf}, extra_headers={"Set-Cookie": cookie_hdr})


def _config_payload(ctx: Any) -> dict[str, Any]:
    return {
        "version": __version__,
        "defaults": {
            "token_mode": DEFAULT_TOKEN_MODE,
            "k": STANDARD_MIN_K,
            "min_k": MIN_MODE_K,
            "permutations": LOW_TOKEN_MODE_PERMUTATIONS,
            "standard_permutations": STANDARD_MIN_PERMUTATIONS,
            "token_modes": list(TOKEN_MODES),
            "ref_selection": "topic_matched",
            "model": "auto",
            "lang": "en",
            "vision": True,
            "pairwise": True,
            "swap_pairwise": True,
            "pairwise_alpha": 0.35,
            "noise_scaling": True,
            "oral": True,
            "oral_awards": 3,
            "max_chars": 70000,
            "workers": 6,
            "seed": 42,
            "use_cache": True,
        },
        "limits": {
            "max_upload_bytes": _MAX_UPLOAD_BYTES,
            "max_json_bytes": _MAX_JSON_BYTES,
            "page_width_min": 240,
            "page_width_max": 1600,
        },
        "prefill": dict(ctx.prefill),
        "workspace_files": ctx.files.list_workspace_files(),
        "cwd_name": ctx.config.cwd.resolve().name or str(ctx.config.cwd),
    }


def _handle_upload(handler: Any, ctx: Any, qs: dict[str, list[str]]) -> None:
    role = _query_one(qs, "role") or "candidate"
    filename = _query_one(qs, "filename") or ""
    pool_id = _query_one(qs, "pool_id")
    if role not in ("candidate", "ref"):
        raise GuiError(400, "INVALID_FIELD", "role must be 'candidate' or 'ref'", field="role")
    if not filename:
        raise GuiError(400, "MISSING_FIELD", "filename query parameter is required", field="filename")
    raw_len = handler.headers.get("Content-Length")
    if raw_len is None:
        raise GuiError(411, "LENGTH_REQUIRED", "Content-Length header is required for uploads")
    try:
        content_length = int(raw_len)
    except ValueError:
        raise GuiError(400, "INVALID_CONTENT_LENGTH", "Invalid Content-Length header") from None
    if content_length <= 0 or content_length > _MAX_UPLOAD_BYTES:
        raise GuiError(
            413 if content_length > _MAX_UPLOAD_BYTES else 400,
            "INVALID_UPLOAD_SIZE",
            f"Upload size must be between 1 and {_MAX_UPLOAD_BYTES} bytes",
        )
    res = ctx.files.save_upload(
        filename,
        handler.rfile,
        content_length,
        role=role,
        pool_id=pool_id,
    )
    handler._body_consumed = True
    handler.send_json(201, res)


def _handle_peers_search(handler: Any, ctx: Any) -> None:
    body = _read_json_body(handler)
    candidate_id = body.get("candidate_id")
    venue = body.get("venue")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise GuiError(400, "MISSING_FIELD", "candidate_id is required", field="candidate_id")
    if not isinstance(venue, str) or not venue.strip():
        raise GuiError(400, "MISSING_FIELD", "venue is required", field="venue")
    rec = ctx.files.get_record(_validate_id(candidate_id.strip(), "candidate_id"))
    year = body.get("year")
    ref_year = body.get("ref_year")
    ref_venue = body.get("ref_venue")
    if ref_venue is not None and not isinstance(ref_venue, str):
        raise GuiError(400, "INVALID_FIELD", "ref_venue must be a string", field="ref_venue")
    top = body.get("top", 15)
    oral_only = body.get("oral_only", False)
    if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
        raise GuiError(400, "INVALID_FIELD", "year must be an integer", field="year")
    if ref_year is not None and (isinstance(ref_year, bool) or not isinstance(ref_year, int)):
        raise GuiError(400, "INVALID_FIELD", "ref_year must be an integer", field="ref_year")
    if isinstance(top, bool) or not isinstance(top, int) or not (1 <= top <= 50):
        raise GuiError(400, "INVALID_FIELD", "top must be an integer in [1, 50]", field="top")
    if not isinstance(oral_only, bool):
        raise GuiError(400, "INVALID_FIELD", "oral_only must be a boolean", field="oral_only")
    res = ctx.catalog.search_peers(
        rec["path"],
        venue=venue.strip(),
        year=year,
        ref_year=ref_year,
        ref_venue=ref_venue,
        top=top,
        oral_only=oral_only,
    )
    handler.send_json(200, res)


def _handle_get_api(handler: Any, ctx: Any, path: str, qs: dict[str, list[str]]) -> bool:
    if path == "/api/session":
        handler.send_json(
            200,
            {"authenticated": True, "csrf_token": ctx.security.csrf_token},
            extra_headers={"Cache-Control": "no-store"},
        )
        return True
    if path == "/api/config":
        handler.send_json(200, _config_payload(ctx))
        return True
    if path == "/api/presets":
        handler.send_json(
            200,
            ctx.catalog.get_presets(venue=_query_one(qs, "venue"), year=_query_int(qs, "year")),
        )
        return True
    if path == "/api/models":
        handler.send_json(200, ctx.catalog.get_models())
        return True
    if path == "/api/examples":
        handler.send_json(
            200,
            {"examples": ctx.catalog.get_examples(), "benchmarks": ctx.catalog.get_benchmarks()},
        )
        return True
    if path == "/api/benchmarks":
        handler.send_json(200, ctx.catalog.get_benchmarks())
        return True
    if path == "/api/jobs":
        handler.send_json(200, {"jobs": ctx.jobs.list_jobs()})
        return True
    if path == "/api/reports":
        handler.send_json(200, {"reports": ctx.reports.list_reports()})
        return True
    if path == "/api/events":
        job_id = _query_one(qs, "job_id")
        if not job_id:
            raise GuiError(400, "MISSING_FIELD", "job_id query parameter is required", field="job_id")
        handler.serve_sse(_validate_id(job_id, "job_id"), qs)
        return True
    return _handle_get_dynamic(handler, ctx, path, qs)


def _handle_get_dynamic(handler: Any, ctx: Any, path: str, qs: dict[str, list[str]]) -> bool:
    if m := _RE_FILE_CONTENT.match(path):
        rec = ctx.files.get_record(_validate_id(m.group(1), "file_id"))
        handler.serve_file_content(rec["path"])
        return True
    if m := _RE_FILE_PAGE.match(path):
        rec = ctx.files.get_record(_validate_id(m.group(1), "file_id"))
        page_num = int(m.group(2))
        if page_num < 1:
            raise GuiError(400, "INVALID_PAGE", "Page number must be >= 1", field="page")
        width = _query_int(qs, "width", 960) or 960
        png = ctx.pdf.render_page_png(rec["path"], page_num, width=width)
        handler.send_bytes(200, png, "image/png", extra_headers={"Cache-Control": "private, max-age=60"})
        return True
    if m := _RE_FILE.match(path):
        handler.send_json(200, ctx.files.public_record(_validate_id(m.group(1), "file_id")))
        return True
    if m := _RE_JOB_HANDOFF.match(path):
        handler.send_json(200, ctx.jobs.get_handoff(_validate_id(m.group(1), "job_id")))
        return True
    if m := _RE_JOB.match(path):
        handler.send_json(200, ctx.jobs.get_job(_validate_id(m.group(1), "job_id")))
        return True
    if m := _RE_REPORT.match(path):
        handler.send_json(200, ctx.reports.get_report(_validate_id(m.group(1), "report_id")))
        return True
    return False


def _handle_post_api(handler: Any, ctx: Any, path: str, qs: dict[str, list[str]]) -> bool:
    if path == "/api/files/upload":
        _handle_upload(handler, ctx, qs)
        return True
    if path == "/api/files/register":
        body = _read_json_body(handler)
        raw_path = body.get("path")
        role = body.get("role", "candidate")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise GuiError(400, "MISSING_FIELD", "path is required", field="path")
        if not isinstance(role, str) or not role.strip():
            raise GuiError(400, "INVALID_FIELD", "role must be a non-empty string", field="role")
        handler.send_json(201, ctx.files.register_path(raw_path, role=role.strip()))
        return True
    if path == "/api/preflight-check":
        req = EvaluationRequest.from_dict(_read_json_body(handler))
        handler.send_json(200, ctx.preflight.check(req))
        return True
    if path == "/api/peers/search":
        _handle_peers_search(handler, ctx)
        return True
    if path == "/api/jobs":
        req = EvaluationRequest.from_dict(_read_json_body(handler))
        handler.send_json(202, ctx.jobs.start_evaluation(req))
        return True
    if path == "/api/reports/load":
        body = _read_json_body(handler)
        file_id = body.get("file_id")
        if not isinstance(file_id, str) or not file_id.strip():
            raise GuiError(400, "MISSING_FIELD", "file_id is required", field="file_id")
        handler.send_json(200, ctx.reports.load_report(_validate_id(file_id.strip(), "file_id")))
        return True
    if path == "/api/shutdown":
        _read_json_body(handler)
        handler.send_json(200, {"ok": True, "status": "shutting_down"})
        ctx.shutdown_event.set()
        threading.Thread(target=handler.server.shutdown, daemon=True).start()
        return True
    return _handle_post_dynamic(handler, ctx, path)


def _handle_post_dynamic(handler: Any, ctx: Any, path: str) -> bool:
    if m := _RE_FILE_PAGE_CHECK.match(path):
        rec = ctx.files.get_record(_validate_id(m.group(1), "file_id"))
        body = _read_json_body(handler)
        venue = body.get("venue")
        if not isinstance(venue, str) or not venue.strip():
            raise GuiError(400, "MISSING_FIELD", "venue is required", field="venue")
        year = body.get("year")
        limit = body.get("main_page_limit")
        if year is not None and (isinstance(year, bool) or not isinstance(year, int)):
            raise GuiError(400, "INVALID_FIELD", "year must be an integer", field="year")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
            raise GuiError(400, "INVALID_FIELD", "main_page_limit must be a positive integer", field="main_page_limit")
        handler.send_json(200, ctx.pdf.page_check(rec["path"], venue=venue.strip(), year=year, main_page_limit=limit))
        return True
    if m := _RE_FILE_BLIND_PREVIEW.match(path):
        file_id = _validate_id(m.group(1), "file_id")
        body = _read_json_body(handler)
        max_montages = body.get("max_montages", 2)
        if isinstance(max_montages, bool) or not isinstance(max_montages, int) or not (1 <= max_montages <= 4):
            raise GuiError(400, "INVALID_FIELD", "max_montages must be in [1, 4]", field="max_montages")
        handler.send_json(200, ctx.files.generate_blind_preview(file_id, max_montages=max_montages))
        return True
    if m := _RE_JOB_CANCEL.match(path):
        _read_json_body(handler)
        handler.send_json(200, ctx.jobs.cancel_job(_validate_id(m.group(1), "job_id")))
        return True
    if m := _RE_JOB_WATCH.match(path):
        _read_json_body(handler)
        handler.send_json(200, ctx.jobs.attach_watch(_validate_id(m.group(1), "job_id")))
        return True
    if m := _RE_REPORT_RENDER.match(path):
        report_id = _validate_id(m.group(1), "report_id")
        body = _read_json_body(handler)
        lang = body.get("lang", "en")
        title = body.get("title")
        if lang not in ("en", "zh"):
            raise GuiError(400, "INVALID_FIELD", "lang must be 'en' or 'zh'", field="lang")
        if title is not None and not isinstance(title, str):
            raise GuiError(400, "INVALID_FIELD", "title must be a string", field="title")
        handler.send_json(200, ctx.reports.render_pdf(report_id, lang=lang, title=title))
        return True
    return False


def dispatch_api(handler: Any, ctx: Any, method: str) -> None:
    """Authenticate, validate, and dispatch any ``/api/*`` request."""
    parsed = urlparse(handler.path)
    path = parsed.path
    qs = parse_qs(parsed.query, keep_blank_values=False)

    if method == "POST":
        ctx.security.validate_origin(handler.headers.get("Origin"), ctx.bound_port)
        if path == "/api/session":
            _handle_session(handler, ctx)
            return
        _require_session(handler, ctx)
        _require_csrf(handler, ctx)
        if not _handle_post_api(handler, ctx, path, qs):
            raise GuiError(404, "NOT_FOUND", f"Unknown API route: POST {path}")
        return

    if method == "GET":
        _require_session(handler, ctx)
        if not _handle_get_api(handler, ctx, path, qs):
            raise GuiError(404, "NOT_FOUND", f"Unknown API route: GET {path}")
        return

    raise GuiError(405, "METHOD_NOT_ALLOWED", f"Unsupported method {method} for {path}")


__all__ = ["dispatch_api"]
