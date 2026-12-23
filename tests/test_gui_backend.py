"""Comprehensive backend tests for the P-Accept v4.2 local GUI workbench."""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import pymupdf
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CLM = REPO_ROOT / "examples" / "example_report_CLM_ICLR2027.json"
EXAMPLE_ORAL = REPO_ROOT / "examples" / "example_report_ICLR2025_Oral.json"


def _make_academic_pdf(path: Path, *, title: str = "Sparse Transformer Quantization", pages: int = 6) -> Path:
    doc = pymupdf.open()
    for idx in range(pages):
        pg = doc.new_page(width=612, height=792)
        if idx == 0:
            pg.insert_text((72, 72), title, fontsize=14)
            pg.insert_text((72, 100), "Anonymous Authors", fontsize=11)
            pg.insert_text(
                (72, 130),
                "Abstract\nWe introduce sparse quantization for large transformer inference "
                "using structured pruning, dynamic calibration, and low-bit matrix kernels "
                "with strong empirical accuracy and hardware efficiency.",
                fontsize=10,
            )
            pg.insert_text(
                (72, 220),
                "1 Introduction\nAttention latency dominates decoding workloads on modern accelerators. "
                "Our method matches FP16 perplexity on language modeling benchmarks while reducing "
                "memory bandwidth by 3.2x across diverse reasoning tasks.",
                fontsize=10,
            )
        elif idx == pages - 2:
            pg.insert_text(
                (72, 72),
                "5 Conclusion\nWe demonstrated hardware-aware sparse quantization for transformers.",
                fontsize=10,
            )
            pg.insert_text(
                (72, 130),
                "References\n[1] Vaswani et al. Attention Is All You Need. NeurIPS 2017.\n"
                "[2] Dettmers et al. LLM.int8(). NeurIPS 2022.",
                fontsize=10,
            )
        else:
            pg.insert_text(
                (72, 72),
                f"{idx + 1} Method and Experiments\n"
                "We evaluate perplexity, throughput, and memory footprint on Llama-scale models. "
                "Ablation studies confirm that mixed-precision outliers prevent degradation. " * 4,
                fontsize=10,
            )
    doc.save(str(path))
    doc.close()
    return path


class _GuiClient:
    """Tiny stdlib HTTP client bound to a live GUI server."""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self.origin = f"http://{host}:{port}"
        self.cookie: str | None = None
        self.csrf: str | None = None

    def request(
        self,
        method: str,
        path: str,
        *,
        body: bytes | None = None,
        headers: dict[str, str] | None = None,
        include_auth: bool = True,
        include_csrf: bool = True,
        include_origin: bool = True,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=20)
        hdrs: dict[str, str] = {"Host": f"{self.host}:{self.port}"}
        if include_auth and self.cookie:
            hdrs["Cookie"] = self.cookie
        if include_csrf and self.csrf and method in {"POST", "PUT", "PATCH", "DELETE"}:
            hdrs["X-CSRF-Token"] = self.csrf
        if include_origin and method in {"POST", "PUT", "PATCH", "DELETE"}:
            hdrs["Origin"] = self.origin
        if headers:
            hdrs.update(headers)
        try:
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, data
        finally:
            conn.close()

    def get_json(self, path: str) -> tuple[int, dict[str, Any]]:
        status, _hdrs, data = self.request("GET", path)
        return status, json.loads(data.decode("utf-8")) if data else {}

    def post_json(self, path: str, payload: dict[str, Any], **kwargs: Any) -> tuple[int, dict[str, Any]]:
        raw = json.dumps(payload).encode("utf-8")
        hdrs = dict(kwargs.pop("headers", None) or {})
        hdrs.setdefault("Content-Type", "application/json")
        status, _hdrs, data = self.request("POST", path, body=raw, headers=hdrs, **kwargs)
        return status, json.loads(data.decode("utf-8")) if data else {}

    def authenticate(self, token: str) -> None:
        status, hdrs, data = self.request(
            "POST",
            "/api/session",
            body=json.dumps({"token": token}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            include_auth=False,
            include_csrf=False,
            include_origin=True,
        )
        assert status == 200, f"session exchange failed: {status} {data!r}"
        set_cookie = hdrs.get("set-cookie", "")
        assert "HttpOnly" in set_cookie
        assert "SameSite=Strict" in set_cookie
        self.cookie = set_cookie.split(";", 1)[0]
        parsed = json.loads(data.decode("utf-8"))
        self.csrf = parsed["csrf_token"]
        assert isinstance(self.csrf, str) and len(self.csrf) >= 8


def _start_live_server(tmp_path: Path):
    from p_accept.gui.contracts import LaunchConfig
    from p_accept.gui.server import create_server

    workspace = tmp_path / "workspace"
    cwd = tmp_path / "cwd"
    workspace.mkdir(parents=True, exist_ok=True)
    cwd.mkdir(parents=True, exist_ok=True)
    candidate = _make_academic_pdf(cwd / "candidate.pdf", pages=6)

    cfg = LaunchConfig(
        host="127.0.0.1",
        port=0,
        workspace=workspace,
        open_browser=False,
        background=False,
        candidate=candidate,
        cwd=cwd,
    )
    server, ctx = create_server(cfg)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    client = _GuiClient("127.0.0.1", port)
    client.authenticate(ctx.security.bootstrap_token)
    return server, ctx, client, thread, candidate, cwd, workspace


def _stop_live_server(server, ctx, thread: threading.Thread) -> None:
    try:
        if hasattr(ctx, "jobs") and hasattr(ctx.jobs, "shutdown"):
            ctx.jobs.shutdown()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture()
def gui_env(tmp_path: Path):
    server, ctx, client, thread, candidate, cwd, workspace = _start_live_server(tmp_path)
    try:
        yield {
            "server": server,
            "ctx": ctx,
            "client": client,
            "candidate": candidate,
            "cwd": cwd,
            "workspace": workspace,
            "tmp_path": tmp_path,
        }
    finally:
        _stop_live_server(server, ctx, thread)


# ---------------------------------------------------------------------------
# 1. Security & Contract Validation
# ---------------------------------------------------------------------------


def test_security_policy_host_origin_csrf_and_symlinks(tmp_path: Path) -> None:
    from p_accept.gui.contracts import GuiError
    from p_accept.gui.security import SecurityPolicy

    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    inside_file = allowed / "paper.pdf"
    inside_file.write_bytes(b"%PDF-1.4\n")
    secret_file = outside / "secret.pdf"
    secret_file.write_bytes(b"%PDF-1.4\n")
    escape_link = allowed / "escape.pdf"
    escape_link.symlink_to(secret_file)

    policy = SecurityPolicy(allowed_roots=[allowed])

    # Loopback hosts accepted; external hosts & wrong port rejected
    policy.validate_host("127.0.0.1:8123", 8123)
    policy.validate_host("localhost:8123", 8123)
    for bad_host in (None, "", "evil.com:8123", "127.0.0.1:9999", "0.0.0.0:8123"):
        with pytest.raises(GuiError) as exc:
            policy.validate_host(bad_host, 8123)
        assert exc.value.status in (400, 403)

    # Origins
    policy.validate_origin("http://127.0.0.1:8123", 8123)
    policy.validate_origin("http://localhost:8123", 8123)
    for bad_origin in ("https://evil.example", "http://127.0.0.1:9999", "null"):
        with pytest.raises(GuiError) as exc:
            policy.validate_origin(bad_origin, 8123)
        assert exc.value.status in (400, 403)

    # Bootstrap exchange & CSRF
    cookie_val, csrf = policy.exchange_bootstrap_token(policy.bootstrap_token)
    assert policy.verify_session(f"{policy.session_cookie_name}={cookie_val}") is True
    assert policy.verify_session(f"{policy.session_cookie_name}=bogus") is False
    assert policy.verify_csrf(csrf) is True
    assert policy.verify_csrf("wrong-csrf") is False
    with pytest.raises(GuiError) as exc:
        policy.exchange_bootstrap_token("bad-token")
    assert exc.value.status in (401, 403)

    # Path traversal & symlink escape rejected with 403
    assert policy.resolve_authorized_path(inside_file) == inside_file.resolve()
    with pytest.raises(GuiError) as exc:
        policy.resolve_authorized_path(allowed / ".." / "outside" / "secret.pdf")
    assert exc.value.status == 403
    with pytest.raises(GuiError) as exc:
        policy.resolve_authorized_path(escape_link)
    assert exc.value.status == 403


def test_http_security_guards_and_csp(gui_env: dict[str, Any]) -> None:
    client: _GuiClient = gui_env["client"]
    ctx = gui_env["ctx"]
    tmp_path: Path = gui_env["tmp_path"]

    # Static root serves strict CSP
    status, hdrs, body = client.request("GET", "/", include_auth=False, include_origin=False)
    assert status == 200
    csp = hdrs.get("content-security-policy", "")
    assert "default-src 'self'" in csp
    assert "script-src 'self'" in csp
    assert b"<html" in body.lower()

    # Unauthenticated protected GET rejected
    status, _hdrs, _ = client.request("GET", "/api/config", include_auth=False)
    assert status in (401, 403)

    # Forged Origin rejected on POST
    status, _ = client.post_json(
        "/api/preflight-check",
        {"candidate_id": "f_none", "venue": "ICLR"},
        headers={"Origin": "https://evil.example"},
    )
    assert status == 403

    # Missing / invalid CSRF rejected on mutating POST
    status, _ = client.post_json(
        "/api/preflight-check",
        {"candidate_id": "f_none", "venue": "ICLR"},
        include_csrf=False,
    )
    assert status == 403
    status, _ = client.post_json(
        "/api/preflight-check",
        {"candidate_id": "f_none", "venue": "ICLR"},
        headers={"X-CSRF-Token": "invalid"},
    )
    assert status == 403

    # Invalid bootstrap token rejected
    status, _hdrs, _ = client.request(
        "POST",
        "/api/session",
        body=json.dumps({"token": "definitely-wrong"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        include_auth=False,
        include_csrf=False,
    )
    assert status in (401, 403)

    # Unknown JSON field rejected (400 or 422)
    status, data = client.post_json(
        "/api/preflight-check",
        {"candidate_id": "f_none", "venue": "ICLR", "autoresearch": True},
    )
    assert status in (400, 422)
    assert "error" in data

    # Path traversal & symlink escape rejected via /api/files/register
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    secret = outside / "secret.pdf"
    secret.write_bytes(b"%PDF-1.4\nsecret")
    escape = gui_env["cwd"] / "escape_link.pdf"
    escape.symlink_to(secret)

    status, _ = client.post_json("/api/files/register", {"path": "../../etc/passwd", "role": "candidate"})
    assert status == 403
    status, _ = client.post_json("/api/files/register", {"path": str(escape), "role": "candidate"})
    assert status == 403

    # Oversized upload rejected with 413 at FileRegistry boundary
    import io

    with pytest.raises(Exception) as exc:
        ctx.files.save_upload("huge.pdf", io.BytesIO(b""), 101 * 1024 * 1024, role="candidate")
    assert getattr(exc.value, "status", None) == 413

    # And HTTP Content-Length header > 100 MiB rejected with 413 without buffering
    conn = http.client.HTTPConnection(client.host, client.port, timeout=10)
    try:
        conn.putrequest("POST", "/api/files/upload?role=candidate&filename=huge.pdf")
        conn.putheader("Host", f"{client.host}:{client.port}")
        conn.putheader("Origin", client.origin)
        conn.putheader("Cookie", client.cookie or "")
        conn.putheader("X-CSRF-Token", client.csrf or "")
        conn.putheader("Content-Type", "application/pdf")
        conn.putheader("Content-Length", str(105 * 1024 * 1024))
        conn.endheaders()
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 413
    finally:
        conn.close()


def test_evaluation_request_strict_validation() -> None:
    from p_accept.gui.contracts import EvaluationRequest, GuiError

    req = EvaluationRequest.from_dict({"candidate_id": "f_abc", "venue": "ICLR", "year": 2027})
    assert req.token_mode == "save"
    assert req.to_dict()["venue"] == "ICLR"

    for bad_payload in (
        {"candidate_id": "f_abc", "venue": "ICLR", "unknown_field": 1},
        {"candidate_id": "f_abc", "venue": "ICLR", "autoresearch": True},
        {"candidate_id": "f_abc", "venue": "ICLR", "accept_rate": 1.5},
        {"candidate_id": "f_abc", "venue": "ICLR", "lang": "fr"},
        {"candidate_id": "", "venue": "ICLR"},
    ):
        with pytest.raises(GuiError) as exc:
            EvaluationRequest.from_dict(bad_payload)
        assert exc.value.status in (400, 422)


# ---------------------------------------------------------------------------
# 2. Catalog, Preflight, Peers, Page Check & Blinding Preview
# ---------------------------------------------------------------------------


def test_catalog_config_presets_models_examples_benchmarks(gui_env: dict[str, Any]) -> None:
    client: _GuiClient = gui_env["client"]

    status, cfg = client.get_json("/api/config")
    assert status == 200
    assert cfg["prefill"]["candidate_id"]
    assert isinstance(cfg["workspace_files"], list)
    assert any(f["name"] == "candidate.pdf" for f in cfg["workspace_files"])

    status, presets = client.get_json("/api/presets")
    assert status == 200
    assert presets["total_conferences"] == 37
    assert presets["total_papers"] == 66663
    assert len(presets["presets"]) == 37

    status, iclr = client.get_json("/api/presets?venue=ICLR")
    assert status == 200
    assert len(iclr["presets"]) >= 1

    status, models = client.get_json("/api/models")
    assert status == 200
    assert "default_spec" in models
    assert isinstance(models["detected_backends"], list)
    assert isinstance(models["recommended_models"], list)

    status, examples = client.get_json("/api/examples")
    assert status == 200
    ex_list = examples["examples"] if isinstance(examples, dict) else examples
    assert len(ex_list) >= 3
    assert any("CLM" in str(e.get("id", "")) or "CLM" in str(e.get("title", "")) for e in ex_list)
    for ex in ex_list:
        assert ex["report_id"]
        assert ex["json_id"]

    status, bench = client.get_json("/api/benchmarks")
    assert status == 200
    assert isinstance(bench, dict) and len(bench) > 0


def test_preflight_standard_nonstandard_and_weak_model_gate(gui_env: dict[str, Any]) -> None:
    client: _GuiClient = gui_env["client"]
    _, cfg = client.get_json("/api/config")
    cand_id = cfg["prefill"]["candidate_id"]

    # Standard / save protocol passes without override
    status, res = client.post_json(
        "/api/preflight-check",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "save",
            "model": "claude-cli:opus",
        },
    )
    assert status == 200
    assert res["requires_protocol_override"] is False
    assert isinstance(res["cli_preview"], list) and "evaluate" in res["cli_preview"]
    assert res["page_check"]["main_body_pages"] >= 1

    # Nonstandard protocol requires override
    status, nonstd = client.post_json(
        "/api/preflight-check",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "standard",
            "k": 5,
            "pairwise": False,
            "model": "claude-cli:opus",
        },
    )
    assert status == 200
    assert nonstd["requires_protocol_override"] is True
    assert len(nonstd["protocol_deviations"]) >= 2

    # Supplying explicit reason clears gate
    status, nonstd_ok = client.post_json(
        "/api/preflight-check",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "standard",
            "k": 5,
            "pairwise": False,
            "model": "claude-cli:opus",
            "allow_nonstandard_protocol": "Quick smoke check requested by author",
        },
    )
    assert status == 200
    assert nonstd_ok["requires_protocol_override"] is False

    # Weak model gate blocks without reason and passes with reason
    status, weak = client.post_json(
        "/api/preflight-check",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "save",
            "model": "ollama:llama3.2:3b",
        },
    )
    assert status == 200
    assert weak["requires_weak_override"] is True
    assert weak["model_tier"] == "weak"

    status, weak_ok = client.post_json(
        "/api/preflight-check",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "save",
            "model": "ollama:llama3.2:3b",
            "allow_weak_model": "Offline smoke test on local machine",
        },
    )
    assert status == 200
    assert weak_ok["requires_weak_override"] is False


def test_peers_search_page_check_and_blind_preview(gui_env: dict[str, Any]) -> None:
    client: _GuiClient = gui_env["client"]
    _, cfg = client.get_json("/api/config")
    cand_id = cfg["prefill"]["candidate_id"]

    # 0-token TF-IDF peer search
    status, peers = client.post_json(
        "/api/peers/search",
        {"candidate_id": cand_id, "venue": "ICLR", "year": 2027, "top": 10},
    )
    assert status == 200
    assert len(peers["matches"]) >= 5
    assert peers["main_body_page_limit"] is not None

    # Page check
    status, pcheck = client.post_json(
        f"/api/files/{cand_id}/page-check",
        {"venue": "ICLR", "year": 2027},
    )
    assert status == 200
    assert pcheck["total_pages"] == 6
    assert pcheck["main_body_pages"] >= 1
    assert isinstance(pcheck["will_reject"], bool)

    # 0-token blind preview + montage fetch
    status, blind = client.post_json(f"/api/files/{cand_id}/blind-preview", {})
    assert status == 200
    assert isinstance(blind["leakage_passed"], bool)
    assert blind["raw_chars"] > 0
    assert blind["redacted_chars"] > 0
    assert isinstance(blind["montage_ids"], list) and len(blind["montage_ids"]) >= 1

    mid = blind["montage_ids"][0]
    m_status, m_hdrs, m_bytes = client.request("GET", f"/api/files/{mid}/content")
    assert m_status == 200
    ctype = m_hdrs.get("content-type", "")
    assert ("image/jpeg" in ctype and m_bytes.startswith(b"\xff\xd8\xff")) or (
        "image/png" in ctype and m_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    ), f"unexpected montage content-type={ctype!r}, magic={m_bytes[:8]!r}"


# ---------------------------------------------------------------------------
# 3. PDF Upload, Range Streaming, Page Rendering & LRU Cache Bounds
# ---------------------------------------------------------------------------


def test_upload_range_stream_page_render_and_lru_bounds(gui_env: dict[str, Any]) -> None:
    client: _GuiClient = gui_env["client"]
    tmp_path: Path = gui_env["tmp_path"]

    upload_pdf = _make_academic_pdf(tmp_path / "uploaded.pdf", title="Uploaded Draft Paper", pages=4)
    raw = upload_pdf.read_bytes()

    # Candidate upload
    status, _hdrs, body = client.request(
        "POST",
        f"/api/files/upload?{urlencode({'role': 'candidate', 'filename': 'uploaded.pdf'})}",
        body=raw,
        headers={"Content-Type": "application/pdf"},
    )
    assert status in (200, 201)
    rec = json.loads(body.decode("utf-8"))
    fid = rec["id"]
    assert rec["pages"] == 4

    # Local ref upload pool grouping
    status, _hdrs, body = client.request(
        "POST",
        f"/api/files/upload?{urlencode({'role': 'ref', 'filename': 'ref1.pdf'})}",
        body=raw,
        headers={"Content-Type": "application/pdf"},
    )
    assert status in (200, 201)
    ref1 = json.loads(body.decode("utf-8"))
    assert ref1["pool_id"] and ref1["refs_id"] and ref1["pdf_count"] == 1

    status, _hdrs, body = client.request(
        "POST",
        f"/api/files/upload?{urlencode({'role': 'ref', 'filename': 'ref2.pdf', 'pool_id': ref1['pool_id']})}",
        body=raw,
        headers={"Content-Type": "application/pdf"},
    )
    assert status in (200, 201)
    ref2 = json.loads(body.decode("utf-8"))
    assert ref2["pool_id"] == ref1["pool_id"]
    assert ref2["pdf_count"] == 2

    # Metadata endpoint
    status, meta = client.get_json(f"/api/files/{fid}")
    assert status == 200
    assert meta["id"] == fid
    assert meta["name"].endswith("uploaded.pdf")

    # HTTP Range request -> 206 Partial Content
    status, hdrs, part = client.request(
        "GET",
        f"/api/files/{fid}/content",
        headers={"Range": "bytes=0-63"},
    )
    assert status == 206
    assert hdrs.get("accept-ranges") == "bytes"
    assert hdrs.get("content-range", "").startswith(f"bytes 0-63/{len(raw)}")
    assert part == raw[:64]
    assert part.startswith(b"%PDF-")

    # Full content check
    status, hdrs, full = client.request("GET", f"/api/files/{fid}/content")
    assert status == 200
    assert full == raw

    # PNG page rendering + width clamp
    status, hdrs, png = client.request("GET", f"/api/files/{fid}/pages/1?width=960")
    assert status == 200
    assert "image/png" in hdrs.get("content-type", "")
    assert png.startswith(b"\x89PNG\r\n\x1a\n")

    # Out-of-range page rejected cleanly
    status, _hdrs, _ = client.request("GET", f"/api/files/{fid}/pages/99?width=480")
    assert status in (400, 404)

    # Direct PdfService LRU cache bounds verification
    from p_accept.gui.pdf import PdfService

    pdf_svc = PdfService(max_pages=2, max_bytes=32 * 1024 * 1024)
    for page_num in (1, 2, 3):
        out = pdf_svc.render_page_png(upload_pdf, page_num, width=320)
        assert out.startswith(b"\x89PNG")
    # Inspect internal cache size if exposed by standard attribute names
    for attr in ("_cache", "cache"):
        cache_obj = getattr(pdf_svc, attr, None)
        if cache_obj is not None and hasattr(cache_obj, "__len__"):
            assert len(cache_obj) <= 2


# ---------------------------------------------------------------------------
# 4. Progress, EventBroker, Subprocess SSE, Cancel & Host-Subagent Watcher
# ---------------------------------------------------------------------------


def test_progress_noop_and_jsonl_emit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from p_accept import progress

    monkeypatch.delenv(progress.PROGRESS_ENV_VAR, raising=False)
    # Must be a silent no-op when unset
    progress.emit_stage("preflight", "running", "Should not write")

    out = tmp_path / "progress.jsonl"
    monkeypatch.setenv(progress.PROGRESS_ENV_VAR, str(out))
    progress.emit_stage("preflight", "running", "Checking venue", completed=1, total=2, unit="checks")
    progress.emit(progress.ProgressEvent(stage="peers", state="completed", message="Done"))

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["v"] == 1
    assert lines[0]["stage"] == "preflight"
    assert lines[0]["state"] == "running"
    assert lines[0]["completed"] == 1
    assert lines[0]["total"] == 2
    assert "ts" in lines[0]
    assert lines[1]["stage"] == "peers"
    assert lines[1]["state"] == "completed"


def test_event_broker_history_truncation_and_nonblocking() -> None:
    from p_accept.gui.events import EventBroker

    broker = EventBroker(max_history=3)
    for idx in range(5):
        broker.publish("job_1", {"kind": "log", "message": f"m{idx}"})

    evts, truncated = broker.history("job_1", since_seq=0)
    assert truncated is True
    assert len(evts) == 3
    assert [e["seq"] for e in evts] == [3, 4, 5]
    assert evts[0]["v"] == 1
    assert evts[0]["job_id"] == "job_1"

    sub = broker.subscribe("job_1", since_seq=4)
    try:
        item = sub.get(timeout=1.0)
        assert item is not None and item["seq"] == 5
    finally:
        sub.close()


def _wait_for_job_state(client: _GuiClient, job_id: str, targets: set[str], timeout_s: float = 12.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status, last = client.get_json(f"/api/jobs/{job_id}")
        if status == 200 and last.get("state") in targets:
            return last
        time.sleep(0.1)
    raise AssertionError(f"Job {job_id} did not reach {targets}; last={last}")


def test_icml_peer_selector_keeps_icml_calibration(gui_env):
    client = gui_env["client"]
    _, cfg = client.get_json("/api/config")
    req = {"candidate_id": cfg["prefill"]["candidate_id"], "venue": "ICML",
           "year": 2027, "model": "claude-cli:opus"}
    status, baseline = client.post_json("/api/preflight-check", req)
    assert status == 200
    status, default_peers = client.post_json("/api/peers/search", req)
    assert status == 200 and default_peers["preset"]["key"] == "icml_2026"
    req["ref_venue"] = "ICLR"
    status, preview = client.post_json("/api/preflight-check", req)
    assert status == 200 and preview["venue_info"] == baseline["venue_info"]
    argv = preview["cli_preview"]
    assert argv[argv.index("--ref-venue") + 1] == "ICLR"
    assert argv[argv.index("--ref-year") + 1] == "2027"
    status, peers = client.post_json("/api/peers/search", req)
    assert status == 200
    assert peers["preset"]["key"] == "iclr_2027"
    assert peers["main_body_page_limit"] == baseline["venue_info"]["main_body_page_limit"]
    # General cross-venue preset selection works across venues/years and preserves target calibration.
    status, alt_pre = client.post_json("/api/preflight-check", {**req, "ref_year": 2026})
    assert status == 200 and alt_pre["venue_info"] == baseline["venue_info"]
    assert alt_pre["cli_preview"][alt_pre["cli_preview"].index("--ref-year") + 1] == "2026"
    neurips_base = {
        "candidate_id": cfg["prefill"]["candidate_id"], "venue": "NeurIPS",
        "year": 2027, "model": "claude-cli:opus",
    }
    status, n_base = client.post_json("/api/preflight-check", neurips_base)
    assert status == 200
    n_cross = {**neurips_base, "ref_venue": "ICLR", "ref_year": 2027}
    status, n_pre = client.post_json("/api/preflight-check", n_cross)
    assert status == 200 and n_pre["venue_info"] == n_base["venue_info"]
    status, n_peers = client.post_json("/api/peers/search", n_cross)
    assert status == 200 and n_peers["preset"]["key"] == "iclr_2027"
    assert n_peers["main_body_page_limit"] == n_base["venue_info"]["main_body_page_limit"]
    # Invalid / non-existent preset catalogs still return 400.
    assert client.post_json("/api/preflight-check", {**req, "ref_year": 2020})[0] == 400
    assert client.post_json("/api/peers/search", {**req, "ref_venue": "NONEXISTENT_CONF"})[0] == 400


def test_job_subprocess_sse_replay_and_cancel(gui_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    client: _GuiClient = gui_env["client"]
    tmp_path: Path = gui_env["tmp_path"]
    _, cfg = client.get_json("/api/config")
    cand_id = cfg["prefill"]["candidate_id"]

    # Mock runner subprocess command with a fast synthetic script emitting progress.jsonl + report.json
    fake_cli = tmp_path / "fake_cli_ok.py"
    fake_cli.write_text(
        f"""
import json, os, pathlib, sys, time
args = sys.argv[1:]
out_json = None
for i, a in enumerate(args):
    if a in ("--out-json", "--output", "--json-out") and i + 1 < len(args):
        out_json = pathlib.Path(args[i + 1])
    elif a == "--out" and i + 1 < len(args):
        out_path = pathlib.Path(args[i + 1])
        out_json = out_path.with_suffix(".json")
pfile = os.environ.get("P_ACCEPT_PROGRESS_FILE")
def emit(stage, state, msg):
    if pfile:
        with open(pfile, "a", encoding="utf-8") as f:
            f.write(json.dumps({{"v": 1, "ts": "2026-12-22T00:00:00Z", "stage": stage, "state": state, "message": msg}}) + "\\n")
emit("preflight", "completed", "ok")
print("[1/4] Blinding cohort", flush=True)
emit("blinding", "completed", "blinded")
time.sleep(0.25)
emit("stage_d", "completed", "calibrated")
if out_json is not None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = json.loads(pathlib.Path({str(EXAMPLE_CLM)!r}).read_text(encoding="utf-8"))
    out_json.write_text(json.dumps(payload), encoding="utf-8")
sys.exit(0)
""",
        encoding="utf-8",
    )

    real_popen = subprocess.Popen

    def _patched_popen(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "p_accept.cli" in cmd and "evaluate" in cmd:
            cmd = [sys.executable, str(fake_cli), *cmd[cmd.index("evaluate") + 1 :]]
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _patched_popen)

    status, created = client.post_json(
        "/api/jobs",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "save",
            "model": "claude-cli:opus",
        },
    )
    assert status == 202
    job_id = created["job_id"]

    snap = _wait_for_job_state(client, job_id, {"succeeded", "failed"})
    assert snap["state"] == "succeeded", f"expected succeeded, got {snap}"
    assert snap.get("report_id")

    # SSE stream returns snapshot + replayed events with Last-Event-ID
    conn = http.client.HTTPConnection(client.host, client.port, timeout=5)
    try:
        conn.request(
            "GET",
            f"/api/events?job_id={quote(job_id)}",
            headers={
                "Host": f"{client.host}:{client.port}",
                "Cookie": client.cookie or "",
                "Last-Event-ID": "0",
            },
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert "text/event-stream" in (resp.getheader("Content-Type") or "")
        chunk = resp.read1(8192).decode("utf-8", errors="replace")
        assert "data:" in chunk
        assert job_id in chunk
    finally:
        conn.close()

    # Now test cancellation on a sleeping fake CLI
    fake_sleep = tmp_path / "fake_cli_sleep.py"
    fake_sleep.write_text("import time; print('[0/4] Starting', flush=True); time.sleep(30)\n", encoding="utf-8")

    def _patched_sleep_popen(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "p_accept.cli" in cmd and "evaluate" in cmd:
            cmd = [sys.executable, str(fake_sleep), *cmd[cmd.index("evaluate") + 1 :]]
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _patched_sleep_popen)

    status, created2 = client.post_json(
        "/api/jobs",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "save",
            "model": "claude-cli:opus",
        },
    )
    assert status == 202
    job_id2 = created2["job_id"]
    time.sleep(0.25)
    status, _ = client.post_json(f"/api/jobs/{job_id2}/cancel", {})
    assert status in (200, 202)
    cancelled = _wait_for_job_state(client, job_id2, {"cancelled", "canceled"}, timeout_s=8.0)
    assert cancelled["state"] in {"cancelled", "canceled"}


def test_host_subagent_exit_3_handoff_and_watcher_completion(
    gui_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    client: _GuiClient = gui_env["client"]
    workspace: Path = gui_env["workspace"]
    tmp_path: Path = gui_env["tmp_path"]
    _, cfg = client.get_json("/api/config")
    cand_id = cfg["prefill"]["candidate_id"]

    fake_host = tmp_path / "fake_cli_host.py"
    fake_host.write_text(
        """
import json, pathlib, sys
args = sys.argv[1:]
sub_dir = None
for i, a in enumerate(args):
    if a == "--subagent-dir" and i + 1 < len(args):
        sub_dir = pathlib.Path(args[i + 1])
if sub_dir is not None:
    sub_dir.mkdir(parents=True, exist_ok=True)
    (sub_dir / "tasks.json").write_text(json.dumps({
        "stage": "stage_a_v41",
        "tasks": [{"id": "t1"}, {"id": "t2"}],
    }), encoding="utf-8")
sys.exit(3)
""",
        encoding="utf-8",
    )

    real_popen = subprocess.Popen

    def _patched_popen(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "p_accept.cli" in cmd and "evaluate" in cmd:
            cmd = [sys.executable, str(fake_host), *cmd[cmd.index("evaluate") + 1 :]]
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", _patched_popen)

    status, created = client.post_json(
        "/api/jobs",
        {
            "candidate_id": cand_id,
            "venue": "ICLR",
            "year": 2027,
            "token_mode": "save",
            "model": "host-subagent",
        },
    )
    assert status == 202
    job_id = created["job_id"]

    waiting = _wait_for_job_state(client, job_id, {"awaiting_host"}, timeout_s=10.0)
    assert waiting["state"] == "awaiting_host"

    status, handoff = client.get_json(f"/api/jobs/{job_id}/handoff")
    assert status == 200
    for key in ("evaluate_args", "concurrency", "tasks_path", "progress_file", "subagent_dir", "workflow_script", "skill_prompt"):
        assert key in handoff, f"missing handoff key: {key}"

    # Idempotent watcher attach
    status, _ = client.post_json(f"/api/jobs/{job_id}/watch", {})
    assert status == 200

    # Simulate host subagent staged output, eval_cache.jsonl, and final report.json
    job_dir = workspace / "jobs" / job_id
    staged = job_dir / ".p_accept_subagent" / "staged_outputs" / "stage_a_v41"
    staged.mkdir(parents=True, exist_ok=True)
    (staged / "t1.json").write_text("{}", encoding="utf-8")
    (staged / "t2.json").write_text("{}", encoding="utf-8")
    (job_dir / "eval_cache.jsonl").write_text('{"key":"k1","value":{}}\n', encoding="utf-8")
    time.sleep(0.8)

    report_path = job_dir / "report.json"
    report_path.write_text(EXAMPLE_CLM.read_text(encoding="utf-8"), encoding="utf-8")

    done = _wait_for_job_state(client, job_id, {"succeeded"}, timeout_s=10.0)
    assert done["state"] == "succeeded"
    assert done.get("report_id")


# ---------------------------------------------------------------------------
# 5. Reports Load & Bilingual EN/ZH Re-Render + CLI Background Launch/Shutdown
# ---------------------------------------------------------------------------


def test_reports_load_and_bilingual_pdf_rerender(gui_env: dict[str, Any]) -> None:
    client: _GuiClient = gui_env["client"]
    ctx = gui_env["ctx"]

    ctx.security.authorize_file(EXAMPLE_CLM)
    status, reg = client.post_json("/api/files/register", {"path": str(EXAMPLE_CLM), "role": "report_json"})
    assert status in (200, 201)
    json_id = reg["id"]

    status, loaded = client.post_json("/api/reports/load", {"file_id": json_id})
    assert status in (200, 201)
    rid = loaded["report_id"]
    assert loaded["payload"]["calibration"]["p_accept"] > 0

    status, fetched = client.get_json(f"/api/reports/{rid}")
    assert status == 200
    assert fetched["report_id"] == rid

    status, listed = client.get_json("/api/reports")
    assert status == 200
    rep_list = listed["reports"] if isinstance(listed, dict) else listed
    assert any(r["report_id"] == rid for r in rep_list)

    for lang in ("en", "zh"):
        status, rendered = client.post_json(f"/api/reports/{rid}/render", {"lang": lang})
        assert status in (200, 201)
        assert rendered["lang"] == lang
        pdf_id = rendered["pdf_id"]
        p_status, p_hdrs, p_bytes = client.request("GET", f"/api/files/{pdf_id}/content")
        assert p_status == 200
        assert "application/pdf" in p_hdrs.get("content-type", "")
        assert p_bytes.startswith(b"%PDF-")


def test_catalog_iclr2027_telemetry_and_get_session_reload(gui_env: dict[str, Any]) -> None:
    """Carbon Audit Gates 1 & 2: ICLR 2027 year-specific telemetry + GET /api/session."""
    client: _GuiClient = gui_env["client"]

    # GET /api/session returns 401 when unauthenticated
    status, _hdrs, _ = client.request("GET", "/api/session", include_auth=False)
    assert status == 401

    # GET /api/session returns 200 + csrf_token + no-store with active HttpOnly cookie
    status, hdrs, body = client.request("GET", "/api/session", include_auth=True)
    assert status == 200
    assert "no-store" in hdrs.get("cache-control", "")
    parsed = json.loads(body.decode("utf-8"))
    assert parsed["authenticated"] is True
    assert parsed["csrf_token"] == client.csrf

    # ICLR 2027 year-specific telemetry parity (noise_ratio_v vs arbuzov_gamma)
    status, presets = client.get_json("/api/presets?venue=ICLR&year=2027")
    assert status == 200
    iclr_list = [v for v in presets["venues"] if str(v.get("venue", "")).upper() == "ICLR"]
    assert iclr_list, f"ICLR missing from venues: {presets['venues'][:3]}"
    iclr = iclr_list[0]
    by_2027 = iclr.get("by_year", {}).get("2027") or iclr
    assert float(by_2027["accept_rate"]) == round(10876 / 42762, 4)
    assert abs(float(by_2027["noise_ratio_v"]) - 4.21) < 0.02
    assert float(by_2027["n_reviewers"]) == 3.10
    assert abs(float(by_2027["arbuzov_gamma"]) - 0.84) < 0.02

    # Peer preview returns actionable source URLs (not blank/dashes)
    _, cfg = client.get_json("/api/config")
    cand_id = cfg["prefill"]["candidate_id"]
    status, peers = client.post_json(
        "/api/peers/search",
        {"candidate_id": cand_id, "venue": "ICLR", "year": 2026, "top": 10},
    )
    assert status == 200
    assert any(m.get("url") or m.get("pdf_url") or m.get("doi") for m in peers["matches"])


def test_cli_gui_background_launch_and_clean_shutdown(tmp_path: Path) -> None:
    workspace = tmp_path / "gui_ws"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "p_accept.cli",
            "gui",
            "--port",
            "0",
            "--no-open",
            "--background",
            "--workspace",
            str(workspace),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert proc.returncode == 0, f"launch failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    combined = f"{proc.stdout}\n{proc.stderr}"
    match = re.search(r"http://127\.0\.0\.1:(\d+)/#token=([A-Za-z0-9_\-]+)", combined)
    assert match, f"missing ready URL with token in output: {combined!r}"
    port = int(match.group(1))
    token = match.group(2)

    pid_match = re.search(r"pid\s+(\d+)", combined)
    pid = int(pid_match.group(1)) if pid_match else None

    client = _GuiClient("127.0.0.1", port)
    try:
        status, _hdrs, _ = client.request("GET", "/", include_auth=False, include_origin=False)
        assert status == 200
        client.authenticate(token)
        status, cfg = client.get_json("/api/config")
        assert status == 200
        assert "version" in cfg
        status, _ = client.post_json("/api/shutdown", {})
        assert status in (200, 202)
    finally:
        if pid is not None:
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                    time.sleep(0.1)
                except ProcessLookupError:
                    break
            else:
                os.kill(pid, 9)
                pytest.fail(f"Background GUI pid {pid} did not exit cleanly after /api/shutdown")


def test_keepalive_post_cancel_and_overlength_page_check(gui_env: dict[str, Any], tmp_path: Path) -> None:
    """Regression: POST cancel with `{}` body must not corrupt persistent HTTP/1.1 keep-alive."""
    client: _GuiClient = gui_env["client"]
    ctx = gui_env["ctx"]
    port = ctx.bound_port

    # 1. Clean uploaded display name (no random hex prefix) + overlength page-check warning
    long_pdf = _make_academic_pdf(tmp_path / "long_report.pdf", title="Long Technical Report", pages=15)
    raw = long_pdf.read_bytes()
    status, _hdrs, body = client.request(
        "POST",
        f"/api/files/upload?{urlencode({'role': 'candidate', 'filename': 'long_report.pdf'})}",
        body=raw,
        headers={"Content-Type": "application/pdf"},
    )
    assert status == 201
    up = json.loads(body.decode("utf-8"))
    assert up["name"] == "long_report.pdf"

    status, pc = client.post_json(f"/api/files/{up['id']}/page-check", {"venue": "ICLR", "year": 2027})
    assert status == 200
    assert pc["will_reject"] is False
    assert pc["status"] == "warn"
    assert "exceeds" in pc["message"].lower()

    # 2. Persistent keep-alive HTTP/1.1 socket: POST /cancel with '{}' immediately followed by GET /api/jobs/{id}
    from http.client import HTTPConnection
    from p_accept import progress

    fake_job_id = "job_keepalive01"
    job_paths = {
        "job_dir": ctx.workspace / "jobs" / fake_job_id,
        "subagent_dir": ctx.workspace / "jobs" / fake_job_id / ".p_accept_subagent",
        "progress_file": ctx.workspace / "jobs" / fake_job_id / "progress.jsonl",
        "cache_file": ctx.workspace / "jobs" / fake_job_id / "eval_cache.jsonl",
        "report_pdf": ctx.workspace / "jobs" / fake_job_id / "report.pdf",
        "report_md": ctx.workspace / "jobs" / fake_job_id / "report.md",
        "report_json": ctx.workspace / "jobs" / fake_job_id / "report.json",
        "handoff_file": ctx.workspace / "jobs" / fake_job_id / "handoff.json",
    }
    job_paths["subagent_dir"].mkdir(parents=True, exist_ok=True)
    with ctx.jobs._lock:
        ctx.jobs._jobs[fake_job_id] = {
            "job_id": fake_job_id,
            "state": "running",
            "request": {"venue": "ICLR"},
            "eval_args": [],
            "paths": job_paths,
            "created_at": "2026-12-22T00:00:00Z",
            "started_at": "2026-12-22T00:00:00Z",
            "started_mono": time.monotonic(),
            "finished_at": None,
            "stages": {
                sid: {"id": sid, "state": "running" if sid == "peers" else "pending", "completed": None, "total": None, "unit": None, "message": ""}
                for sid in progress.STAGE_IDS
            },
            "current_stage": "peers",
            "cache_hits": 0,
            "logs": [],
            "error": None,
            "handoff": None,
            "report_id": None,
            "artifacts": {},
            "montage_ids": [],
            "saw_sidecar": False,
        }

    conn = HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        headers = {
            "Host": f"127.0.0.1:{port}",
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": client.cookie or "",
            "X-CSRF-Token": client.csrf or "",
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        conn.request("POST", f"/api/jobs/{fake_job_id}/cancel", body=b"{}", headers=headers)
        r1 = conn.getresponse()
        b1 = json.loads(r1.read().decode("utf-8"))
        assert r1.status == 200
        assert b1["state"] == "cancelled"
        peers_stage = next(s for s in b1["stages"] if s["id"] == "peers")
        assert peers_stage["state"] == "cancelled"

        # Reuse the EXACT SAME keep-alive TCP socket for the next GET!
        conn.request("GET", f"/api/jobs/{fake_job_id}", headers={
            "Host": f"127.0.0.1:{port}",
            "Cookie": client.cookie or "",
            "Connection": "keep-alive",
        })
        r2 = conn.getresponse()
        b2 = json.loads(r2.read().decode("utf-8"))
        assert r2.status == 200, f"Keep-alive framing corrupted: status={r2.status} body={b2}"
        assert b2["state"] == "cancelled"
    finally:
        conn.close()
