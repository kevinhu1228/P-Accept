"""Subprocess execution, allowlisted CLI argv building, fallback log parsing, and handoff spec."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
from typing import Any, Callable

from p_accept.gui.contracts import EvaluationRequest
from p_accept.gui.files import FileRegistry
from p_accept.progress import PROGRESS_ENV_VAR

_STAGE_MARKER_MAP: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^\[Page Limit Gate\]"), "preflight", "completed"),
    (re.compile(r"^\[0/4\]\s+Auto-fetching"), "peers", "running"),
    (re.compile(r"^\[0/4\]"), "preflight", "running"),
    (re.compile(r"^\[0\.5/4\]"), "blinding", "running"),
    (re.compile(r"^\[1/4\]"), "stage_a", "running"),
    (re.compile(r"^\[2/4\]"), "stage_b", "running"),
    (re.compile(r"^\[Sanity Check\]"), "sanity", "completed"),
    (re.compile(r"^\[3/4\]"), "stage_c3", "running"),
    (re.compile(r"^\[4/4\]"), "stage_d", "running"),
    (re.compile(r"^\[Stage 2\]"), "stage_2", "running"),
)
_PENDING_TASKS_RE = re.compile(
    r"Exported\s+\d+\s+isolated\s+blind\s+task\(s\)\s+to:\s*\n?\s*(.+?tasks\.json)",
    re.MULTILINE,
)


def build_evaluate_argv(
    req: EvaluationRequest,
    *,
    files: FileRegistry,
    job_paths: dict[str, Path],
) -> list[str]:
    """Build a strict allowlisted argument list for `p-accept evaluate` (no shell)."""
    cand_path = files.get_record(req.candidate_id)["path"]
    args: list[str] = [
        "evaluate",
        "--candidate", str(cand_path),
        "--venue", req.venue,
        "--out", str(job_paths["report_pdf"]),
        "--subagent-dir", str(job_paths["subagent_dir"]),
        "--checkpoint", str(job_paths["cache_file"]),
        "--token-mode", req.token_mode,
        "--ref-selection", req.ref_selection,
        "--lang", req.lang,
        "--pairwise-alpha", f"{req.pairwise_alpha:.4g}",
        "--oral-awards", str(req.oral_awards),
        "--max-chars", str(req.max_chars),
        "--workers", str(req.workers),
        "--seed", str(req.seed),
    ]
    if req.year is not None:
        args += ["--year", str(req.year)]
    if req.ref_venue:
        args.extend(["--ref-venue", req.ref_venue])
    if req.refs_id:
        args += ["--refs-dir", str(files.get_record(req.refs_id)["path"])]
    if req.oral_refs_id:
        args += ["--oral-refs-dir", str(files.get_record(req.oral_refs_id)["path"])]
    if req.ref_year is not None:
        args += ["--ref-year", str(req.ref_year)]
    if req.ref_topic.strip():
        args += ["--ref-topic", req.ref_topic.strip()]
    if req.accept_rate is not None:
        args += ["--accept-rate", f"{req.accept_rate:.6g}"]
    if req.main_page_limit is not None:
        args += ["--main-page-limit", str(req.main_page_limit)]
    if req.k is not None:
        args += ["--k", str(req.k)]
    if req.permutations is not None:
        args += ["--permutations", str(req.permutations)]
    if req.model:
        args += ["--model", req.model]
    if req.codex_reasoning_effort:
        args += ["--codex-reasoning-effort", req.codex_reasoning_effort]
    if req.ensemble_model:
        args += ["--ensemble-model", req.ensemble_model]
    if not req.vision:
        args.append("--no-vision")
    if not req.pairwise:
        args.append("--no-pairwise")
    if not req.swap_pairwise:
        args.append("--no-swap-pairwise")
    if not req.noise_scaling:
        args.append("--no-noise-scaling")
    if not req.oral:
        args.append("--no-oral")
    if req.oral_k is not None:
        args += ["--oral-k", str(req.oral_k)]
    if req.recency_offset is not None:
        args += ["--recency-offset", f"{req.recency_offset:.4g}"]
    if not req.use_cache:
        args.append("--no-cache")
    if (req.allow_nonstandard_protocol or "").strip():
        args += ["--allow-nonstandard-protocol", req.allow_nonstandard_protocol.strip()]
    if (req.allow_weak_model or "").strip():
        args += ["--allow-weak-model", req.allow_weak_model.strip()]
    return args


def build_handoff_spec(
    *,
    job_id: str,
    eval_args: list[str],
    job_paths: dict[str, Path],
    tasks_path: Path | None = None,
) -> dict[str, Any]:
    """Create the host-subagent handoff payload written to `handoff.json` on exit 3."""
    workflow_script = ".agents/skills/p-accept/scripts/host_subagent_workflow.py"
    eff_tasks = tasks_path or (job_paths["subagent_dir"] / "tasks.json")
    progress_file = str(job_paths["progress_file"])
    handoff_json = str(job_paths["handoff_file"])
    skill_prompt = (
        f"Run ONE background `run_workflow` using ScriptPath `{workflow_script}` with "
        f"`Args` loaded verbatim from `{handoff_json}` (`evaluate_args`, `concurrency: 3`, "
        f"`progress_file: \"{progress_file}\"`). Do NOT manually loop `invoke_subagent`. "
        f"The P-Accept GUI (job `{job_id}`) is watching `progress.jsonl` and `report.json` live."
    )
    return {
        "status": "awaiting_host",
        "job_id": job_id,
        "evaluate_args": eval_args,
        "concurrency": 3,
        "tasks_path": str(eff_tasks),
        "progress_file": progress_file,
        "subagent_dir": str(job_paths["subagent_dir"]),
        "workflow_script": workflow_script,
        "skill_prompt": skill_prompt,
    }


def write_handoff_json(path: Path, spec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_fallback_line(line: str) -> tuple[str, str] | None:
    """Conservatively map a CLI stdout/stderr line to `(stage_id, state)`."""
    stripped = line.strip()
    if not stripped:
        return None
    for pattern, stage, state in _STAGE_MARKER_MAP:
        if pattern.search(stripped):
            return stage, state
    return None


def extract_tasks_path(output_text: str) -> Path | None:
    match = _PENDING_TASKS_RE.search(output_text)
    if not match:
        return None
    return Path(match.group(1).strip())


class SubprocessRunner:
    """Runs `p-accept evaluate` in an isolated session with bounded log capture & clean cancel."""

    def __init__(
        self,
        eval_args: list[str],
        *,
        progress_file: Path,
        on_line: Callable[[str], None],
        on_exit: Callable[[int, str], None],
    ) -> None:
        self._cmd = [sys.executable, "-m", "p_accept.cli", *eval_args]
        self._progress_file = progress_file
        self._on_line = on_line
        self._on_exit = on_exit
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._cancelled = False
        self._thread: threading.Thread | None = None
        self._recent: deque[str] = deque(maxlen=120)

    def start(self, *, cwd: Path | None = None) -> None:
        """Spawn the CLI subprocess and begin streaming its combined output."""
        env = dict(os.environ)
        env[PROGRESS_ENV_VAR] = str(self._progress_file)
        env["PYTHONUNBUFFERED"] = "1"
        src_dir = Path(__file__).resolve().parents[2]
        if src_dir.is_dir():
            cur = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{cur}" if cur else str(src_dir)

        proc = subprocess.Popen(
            self._cmd,
            cwd=str(cwd or Path.cwd()),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            shell=False,
        )
        with self._lock:
            self._proc = proc
        self._thread = threading.Thread(target=self._pump, args=(proc,), daemon=True)
        self._thread.start()

    def cancel(self, *, timeout_s: float = 5.0) -> None:
        """Send SIGTERM to process group, then escalate to SIGKILL after timeout."""
        with self._lock:
            self._cancelled = True
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                return

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def _pump(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                cleaned = line.rstrip("\r\n")
                self._recent.append(cleaned)
                self._on_line(cleaned)
        finally:
            rc = proc.wait()
            self._on_exit(int(rc), "\n".join(self._recent))
