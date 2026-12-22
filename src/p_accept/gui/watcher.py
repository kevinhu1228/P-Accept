"""Background watcher tailing progress.jsonl, subagent staging dirs, cache, and report artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from typing import Any, Callable

STAGE_NAME_MAP: dict[str, str] = {
    "stage_a": "stage_a",
    "stage_a_v41": "stage_a",
    "stage_a_ruler": "stage_a",
    "stage_a_rubric": "stage_a",
    "stage_b": "stage_b",
    "stage_c_prosecutor": "stage_c1",
    "stage_c_defender": "stage_c2",
    "stage_c_isolated_pd": "stage_c1",
    "stage_c": "stage_c3",
}

ACTIVE_POLL_S = 0.5
IDLE_POLL_S = 2.0
IDLE_THRESHOLD_TICKS = 10


class JobWatcher:
    """Daemon thread reconciling sidecar JSONL events with disk-staged subagent artifacts."""

    def __init__(
        self,
        job_paths: dict[str, Path],
        *,
        on_event: Callable[[dict[str, Any]], None],
        on_cache_count: Callable[[int], None],
        on_report_ready: Callable[[Path], None],
    ) -> None:
        self._paths = job_paths
        self._on_event = on_event
        self._on_cache_count = on_cache_count
        self._on_report_ready = on_report_ready
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._progress_offset = 0
        self._progress_partial = ""
        self._last_task_sig: tuple[str, int, int] | None = None
        self._last_cache_count = -1
        self._report_notified = False
        self._idle_ticks = 0

    def start(self) -> None:
        """Start the watcher thread idempotently."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the watcher loop to exit cleanly."""
        self._stop.set()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def poll_once(self) -> bool:
        """Run one reconciliation pass; returns True if new activity was observed."""
        active = False
        if self._tail_progress_jsonl():
            active = True
        if self._check_subagent_staging():
            active = True
        if self._check_cache_hits():
            active = True
        if self._check_report_ready():
            active = True
        return active

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                had_activity = self.poll_once()
            except OSError:
                had_activity = False
            if had_activity:
                self._idle_ticks = 0
                wait_s = ACTIVE_POLL_S
            else:
                self._idle_ticks += 1
                wait_s = IDLE_POLL_S if self._idle_ticks >= IDLE_THRESHOLD_TICKS else ACTIVE_POLL_S
            self._stop.wait(wait_s)

    def _tail_progress_jsonl(self) -> bool:
        path = self._paths["progress_file"]
        if not path.is_file():
            return False
        size = path.stat().st_size
        if size < self._progress_offset:
            self._progress_offset = 0
            self._progress_partial = ""
        if size == self._progress_offset:
            return False
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            fh.seek(self._progress_offset)
            chunk = fh.read()
            self._progress_offset = fh.tell()
        if not chunk:
            return False
        combined = self._progress_partial + chunk
        lines = combined.splitlines(keepends=True)
        if lines and not lines[-1].endswith("\n"):
            self._progress_partial = lines.pop()
        else:
            self._progress_partial = ""
        emitted = False
        for line in lines:
            raw = line.strip()
            if not raw:
                continue
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if isinstance(ev, dict):
                self._on_event(ev)
                emitted = True
        return emitted

    def _check_subagent_staging(self) -> bool:
        sub_dir = self._paths["subagent_dir"]
        if "comparison_json" in self._paths and self._paths["report_json"].is_file():
            sub_dir = sub_dir / "iclr2027"
        tasks_path = sub_dir / "tasks.json"
        if not tasks_path.is_file():
            return False
        try:
            bundle = json.loads(tasks_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        raw_stage = str(bundle.get("stage") or "").strip()
        stage_id = STAGE_NAME_MAP.get(raw_stage)
        tasks = bundle.get("tasks")
        if not stage_id or not isinstance(tasks, list):
            return False
        total = len(tasks)
        out_dir = sub_dir / "staged_outputs" / raw_stage
        done = sum(1 for p in out_dir.glob("*.json") if p.is_file()) if out_dir.is_dir() else 0
        sig = (stage_id, done, total)
        if sig == self._last_task_sig:
            return False
        self._last_task_sig = sig
        state = "completed" if total > 0 and done >= total else "running"
        self._on_event({
            "kind": "stage",
            "stage": stage_id,
            "state": state,
            "completed": done,
            "total": total,
            "unit": "tasks",
            "source": "watcher",
            "message": f"Subagent {raw_stage}: {done}/{total} task(s) staged",
        })
        return True

    def _check_cache_hits(self) -> bool:
        cache_path = self._paths["cache_file"]
        if not cache_path.is_file():
            return False
        try:
            with cache_path.open("rb") as fh:
                count = sum(1 for line in fh if line.strip())
        except OSError:
            return False
        if count == self._last_cache_count:
            return False
        self._last_cache_count = count
        self._on_cache_count(count)
        return True

    def _check_report_ready(self) -> bool:
        if self._report_notified:
            return False
        # Keep watching through the primary report and any host handoff for the comparison.
        report_json = self._paths.get("comparison_json", self._paths["report_json"])
        if "comparison_json" in self._paths and not report_json.with_suffix(".pdf").is_file():
            return False
        if not report_json.is_file() or report_json.stat().st_size == 0:
            return False
        try:
            data = json.loads(report_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or not ("calibration" in data or "protocol_audit" in data):
            return False
        self._report_notified = True
        self._on_report_ready(self._paths["report_json"])
        return True
