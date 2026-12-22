"""Job lifecycle orchestration, isolated workspaces, SSE publishing, and host handoff."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import threading
import time
from typing import Any

from p_accept.evaluators.subagent import EXIT_SUBAGENT_PENDING
from p_accept.gui.contracts import EvaluationRequest, GuiError
from p_accept.gui.events import EventBroker
from p_accept.gui.files import FileRegistry
from p_accept.gui.preflight import PreflightService
from p_accept.gui.reports import ReportService
from p_accept.gui.runner import (
    SubprocessRunner,
    build_evaluate_argv,
    build_handoff_spec,
    extract_tasks_path,
    parse_fallback_line,
    write_handoff_json,
)
from p_accept.gui.watcher import JobWatcher
from p_accept.progress import STAGE_IDS

_ACTIVE_STATES = frozenset({"queued", "running", "awaiting_host"})


class JobManager:
    """Manages isolated evaluation jobs, subprocess execution, and live event streams."""

    def __init__(
        self,
        workspace: Path,
        files: FileRegistry,
        preflight: PreflightService,
        reports: ReportService,
        broker: EventBroker,
    ) -> None:
        self._workspace = Path(workspace).resolve()
        self._jobs_root = self._workspace / "jobs"
        self._jobs_root.mkdir(parents=True, exist_ok=True)
        self._files = files
        self._preflight = preflight
        self._reports = reports
        self._broker = broker
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._runners: dict[str, SubprocessRunner] = {}
        self._watchers: dict[str, JobWatcher] = {}

    def start_evaluation(self, req: EvaluationRequest) -> dict[str, Any]:
        """Re-validate preflight, create isolated job workspace, and launch evaluation."""
        check = self._preflight.check(req)
        if check["requires_protocol_override"] or check["requires_weak_override"]:
            raise GuiError(
                422,
                "PREFLIGHT_BLOCKED",
                "Protocol or model-capability deviations require explicit approval before running.",
            )
        with self._lock:
            for j in self._jobs.values():
                if j["state"] in _ACTIVE_STATES:
                    raise GuiError(
                        409,
                        "JOB_ALREADY_RUNNING",
                        f"Job {j['job_id']} is already {j['state']}. Cancel it before starting a new run.",
                    )
            job_id = f"job_{secrets.token_hex(6)}"
            job_paths = _make_job_paths(self._jobs_root / job_id)
            if req.compare_iclr_2027:
                job_paths["comparison_json"] = job_paths["job_dir"] / "report_iclr2027.json"
            now_iso = _utc_now()
            eval_args = build_evaluate_argv(req, files=self._files, job_paths=job_paths)
            job: dict[str, Any] = {
                "job_id": job_id,
                "state": "running",
                "request": req.to_dict(),
                "eval_args": eval_args,
                "paths": job_paths,
                "created_at": now_iso,
                "started_at": now_iso,
                "started_mono": time.monotonic(),
                "finished_at": None,
                "stages": {
                    sid: {"id": sid, "state": "pending", "completed": None, "total": None, "unit": None, "message": ""}
                    for sid in STAGE_IDS
                },
                "current_stage": "preflight",
                "cache_hits": 0,
                "logs": deque(maxlen=400),
                "error": None,
                "handoff": None,
                "report_id": None,
                "comparison_report_id": None,
                "artifacts": {},
                "montage_ids": [],
                "saw_sidecar": False,
            }
            job["stages"]["preflight"]["state"] = "running"
            self._jobs[job_id] = job

        watcher = self._create_watcher(job_id, job_paths)
        runner = SubprocessRunner(
            eval_args,
            progress_file=job_paths["progress_file"],
            on_line=lambda line: self._handle_log_line(job_id, line),
            on_exit=lambda rc, output: self._handle_exit(job_id, rc, output),
        )
        with self._lock:
            self._watchers[job_id] = watcher
            self._runners[job_id] = runner
        self._publish(job_id, {"kind": "state", "state": "running", "stage": "preflight", "message": "Started evaluation"})
        watcher.start()
        runner.start()
        return {"job_id": job_id, "state": "running"}

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Return a JSON-safe snapshot of a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            return _snapshot(job)

    def list_jobs(self) -> list[dict[str, Any]]:
        """Return snapshots for all jobs ordered newest first."""
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j["created_at"], reverse=True)
            return [_snapshot(j) for j in ordered]

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Cancel a running subprocess or mark an awaiting_host job cancelled."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            if job["state"] not in _ACTIVE_STATES:
                return _snapshot(job)
            runner = self._runners.get(job_id)
            watcher = self._watchers.get(job_id)
            job["state"] = "cancelled"
            job["finished_at"] = _utc_now()
            cancelled_stages: list[str] = []
            for sid, entry in job["stages"].items():
                if entry["state"] == "running":
                    entry["state"] = "cancelled"
                    entry["message"] = "Cancelled by user"
                    cancelled_stages.append(sid)
            snap = _snapshot(job)
        if runner is not None:
            runner.cancel()
        if watcher is not None:
            watcher.stop()
        for sid in cancelled_stages:
            self._publish(job_id, {"kind": "stage", "stage": sid, "state": "cancelled", "message": "Cancelled by user"})
        self._publish(job_id, {"kind": "state", "state": "cancelled", "message": "Cancelled by user", "snapshot": snap})
        return snap

    def get_handoff(self, job_id: str) -> dict[str, Any]:
        """Return the host-subagent handoff specification for a job."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            handoff = job["handoff"]
        if handoff is None:
            raise GuiError(404, "NO_HANDOFF", f"Job {job_id} has no host-subagent handoff payload.")
        return dict(handoff)

    def attach_watch(self, job_id: str) -> dict[str, Any]:
        """Idempotently ensure the job's disk/progress watcher thread is running."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise GuiError(404, "JOB_NOT_FOUND", f"Job not found: {job_id}")
            paths = job["paths"]
            watcher = self._watchers.get(job_id)
        if watcher is None:
            watcher = self._create_watcher(job_id, paths)
            with self._lock:
                self._watchers[job_id] = watcher
        watcher.start()
        return {"job_id": job_id, "watching": watcher.is_running()}

    def shutdown(self) -> None:
        """Stop all active runners and watcher threads cleanly."""
        with self._lock:
            runners = list(self._runners.values())
            watchers = list(self._watchers.values())
        for runner in runners:
            runner.cancel(timeout_s=2.0)
        for watcher in watchers:
            watcher.stop()

    def _create_watcher(self, job_id: str, job_paths: dict[str, Path]) -> JobWatcher:
        return JobWatcher(
            job_paths,
            on_event=lambda ev: self._handle_progress_event(job_id, ev),
            on_cache_count=lambda count: self._handle_cache_count(job_id, count),
            on_report_ready=lambda path: self._finalize_from_report(job_id, path),
        )

    def _handle_progress_event(self, job_id: str, ev: dict[str, Any]) -> None:
        stage_id = str(ev.get("stage") or "")
        state = str(ev.get("state") or "")
        source = str(ev.get("source") or "sidecar")
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            if source == "sidecar":
                job["saw_sidecar"] = True
            if stage_id in job["stages"] and state in {"pending", "running", "completed", "skipped", "failed", "cancelled"}:
                entry = job["stages"][stage_id]
                entry["state"] = state
                if ev.get("completed") is not None:
                    entry["completed"] = int(ev["completed"])
                if ev.get("total") is not None:
                    entry["total"] = int(ev["total"])
                if ev.get("unit"):
                    entry["unit"] = str(ev["unit"])
                if ev.get("message"):
                    entry["message"] = str(ev["message"])
                if state == "running":
                    job["current_stage"] = stage_id
        self._publish(job_id, ev)

    def _handle_cache_count(self, job_id: str, count: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["cache_hits"] = count

    def _handle_log_line(self, job_id: str, line: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["logs"].append(line)
            use_fallback = not job["saw_sidecar"]
        self._publish(job_id, {"kind": "log", "message": line, "source": "stdout"})
        if use_fallback:
            parsed = parse_fallback_line(line)
            if parsed is not None:
                stage_id, state = parsed
                self._handle_progress_event(job_id, {
                    "kind": "stage",
                    "stage": stage_id,
                    "state": state,
                    "message": line[:180],
                    "source": "fallback",
                })

    def _handle_exit(self, job_id: str, rc: int, output_text: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] == "cancelled":
                return
            paths = job["paths"]
            eval_args = list(job["eval_args"])
            watcher = self._watchers.get(job_id)

        if rc == 0:
            if paths["report_json"].is_file() and ("comparison_json" not in paths or paths["comparison_json"].is_file()):
                self._finalize_from_report(job_id, paths["report_json"])
            else:
                self._mark_failed(job_id, "CLI exited 0 without writing all requested reports.")
            if watcher is not None:
                watcher.stop()
            return

        if rc == EXIT_SUBAGENT_PENDING:
            tasks_path = extract_tasks_path(output_text)
            handoff = build_handoff_spec(
                job_id=job_id,
                eval_args=eval_args,
                job_paths=paths,
                tasks_path=tasks_path,
            )
            write_handoff_json(paths["handoff_file"], handoff)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None and job["state"] != "cancelled":
                    job["state"] = "awaiting_host"
                    job["handoff"] = handoff
            self._publish(job_id, {
                "kind": "state",
                "state": "awaiting_host",
                "message": "Paused for host-subagent workflow execution (exit 3).",
            })
            return

        err_code = "PROTOCOL_BLOCKED" if rc == 2 else "EVAL_FAILED"
        tail = "\n".join(output_text.splitlines()[-20:]).strip()
        self._mark_failed(job_id, tail or f"p-accept exited with code {rc}", code=err_code)
        if watcher is not None:
            watcher.stop()

    def _load_job_report(self, path: Path) -> dict[str, Any]:
        record = self._files.register_path(path, role="report_json")
        return self._reports.load_report(record["id"])

    def _finalize_from_report(self, job_id: str, report_json: Path) -> None:
        with self._lock:
            paths = self._jobs[job_id]["paths"]
        try:
            loaded = self._load_job_report(report_json)
            comparison = self._load_job_report(paths["comparison_json"]) if "comparison_json" in paths else None
        except GuiError as exc:
            self._mark_failed(job_id, f"Failed to load finished report: {exc.message}")
            return
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] in {"cancelled", "succeeded"}:
                return
            job["state"] = "succeeded"
            job["finished_at"] = _utc_now()
            job["report_id"] = loaded["report_id"]
            job["comparison_report_id"] = comparison["report_id"] if comparison else None
            job["artifacts"] = dict(loaded["artifacts"])
            for entry in job["stages"].values():
                if entry["state"] in {"pending", "running"}:
                    entry["state"] = "completed"
            watcher = self._watchers.get(job_id)
        if watcher is not None:
            watcher.stop()
        self._publish(job_id, {
            "kind": "artifact",
            "state": "succeeded",
            "report_id": loaded["report_id"],
            "artifacts": loaded["artifacts"],
            "message": "Evaluation complete.",
        })

    def _mark_failed(self, job_id: str, message: str, *, code: str = "EVAL_FAILED") -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["state"] == "cancelled":
                return
            # Preserve the ICML report if only the optional second run failed.
            paths = job["paths"]
            if "comparison_json" in paths and paths["report_json"].is_file():
                try:
                    primary = self._load_job_report(paths["report_json"])
                    job["report_id"] = primary["report_id"]
                    job["artifacts"] = dict(primary["artifacts"])
                except GuiError:
                    pass
            job["state"] = "failed"
            job["finished_at"] = _utc_now()
            job["error"] = {"code": code, "message": message}
            cur = job["current_stage"]
            if cur in job["stages"] and job["stages"][cur]["state"] == "running":
                job["stages"][cur]["state"] = "failed"
        self._publish(job_id, {"kind": "state", "state": "failed", "message": message})

    def _publish(self, job_id: str, event: dict[str, Any]) -> None:
        self._broker.publish(job_id, event)


def _make_job_paths(job_dir: Path) -> dict[str, Path]:
    sub_dir = job_dir / ".p_accept_subagent"
    job_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    return {
        "job_dir": job_dir,
        "subagent_dir": sub_dir,
        "progress_file": job_dir / "progress.jsonl",
        "cache_file": job_dir / "eval_cache.jsonl",
        "report_pdf": job_dir / "report.pdf",
        "report_md": job_dir / "report.md",
        "report_json": job_dir / "report.json",
        "handoff_file": job_dir / "handoff.json",
    }


def _snapshot(job: dict[str, Any]) -> dict[str, Any]:
    stages = [dict(job["stages"][sid]) for sid in STAGE_IDS]
    done = sum(1 for s in stages if s["state"] in {"completed", "skipped"})
    pct = round(100.0 * done / max(len(stages), 1), 1)
    elapsed = round(max(0.0, time.monotonic() - float(job["started_mono"])), 2)
    return {
        "job_id": job["job_id"],
        "state": job["state"],
        "request": dict(job["request"]),
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "finished_at": job["finished_at"],
        "elapsed_s": elapsed,
        "stages": stages,
        "current_stage": job["current_stage"],
        "progress_pct": pct,
        "cache_hits": int(job["cache_hits"]),
        "logs_tail": list(job["logs"])[-80:],
        "error": dict(job["error"]) if job["error"] else None,
        "handoff": dict(job["handoff"]) if job["handoff"] else None,
        "report_id": job["report_id"],
        "comparison_report_id": job.get("comparison_report_id"),
        "artifacts": dict(job["artifacts"]),
        "montage_ids": list(job["montage_ids"]),
    }


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
