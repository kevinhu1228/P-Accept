"""Base classes and resumable JSONL checkpointing for strict-offline LLM evaluators."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import re
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]


@dataclass
class EvalResponse:
    """Structured response returned by an offline LLM evaluator."""

    model: str
    provider: str
    raw_text: str
    parsed: dict[str, Any] | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    offline_verified: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_POST_SUBSCORES_KEYS: frozenset[str] = frozenset(
    {
        "generalization_bonus",
        "total_score",
        "summary",
        "primary_veto_risks",
        "positioning_verdict",
        "human_pc_chair_summary",
    }
)


def _repair_json_structure(candidate: str) -> str:
    """Conservatively repair common LLM single-line JSON brace slips before fallback parsing."""
    s = candidate.strip()
    out: list[str] = []
    stack: list[list[Any]] = []
    in_str = False
    esc = False
    just_read_key: str | None = None
    i = 0
    n = len(s)

    def _peek_nonws(pos: int) -> tuple[str, int]:
        while pos < n and s[pos].isspace():
            pos += 1
        return (s[pos], pos) if pos < n else ("", n)

    def _read_quoted_at(pos: int) -> tuple[str, int] | None:
        if pos >= n or s[pos] != '"':
            return None
        j = pos + 1
        q_esc = False
        chars: list[str] = []
        while j < n:
            c = s[j]
            if q_esc:
                chars.append(c)
                q_esc = False
            elif c == "\\":
                chars.append(c)
                q_esc = True
            elif c == '"':
                return "".join(chars), j + 1
            else:
                chars.append(c)
            j += 1
        return None

    while i < n:
        ch = s[i]
        if esc:
            out.append(ch)
            esc = False
            i += 1
            continue
        if ch == "\\":
            out.append(ch)
            esc = True
            i += 1
            continue
        if ch == '"':
            if not in_str:
                q = _read_quoted_at(i)
                if q is not None:
                    tok, after_q = q
                    nxt_ch, _ = _peek_nonws(after_q)
                    just_read_key = tok if nxt_ch == ":" else None
                    out.append(s[i:after_q])
                    i = after_q
                    continue
                in_str = True
            else:
                in_str = False
            out.append(ch)
            i += 1
            continue
        if in_str:
            out.append(ch)
            i += 1
            continue

        if ch == "{":
            stack.append(["{", just_read_key])
            just_read_key = None
            out.append(ch)
        elif ch == "[":
            stack.append(["[", just_read_key])
            just_read_key = None
            out.append(ch)
        elif ch == "}":
            just_read_key = None
            if stack and stack[-1][0] == "{":
                stack.pop()
                out.append(ch)
            elif not stack:
                # Drop unmatched extra closing brace in fallback repair.
                pass
            else:
                out.append(ch)
        elif ch == "]":
            just_read_key = None
            if stack and stack[-1][0] == "[":
                stack.pop()
            out.append(ch)
        elif ch == "," and stack and stack[-1][0] == "{":
            just_read_key = None
            nxt_ch, nxt_pos = _peek_nonws(i + 1)
            if nxt_ch == "{":
                k_ch, k_pos = _peek_nonws(nxt_pos + 1)
                if k_ch == '"':
                    q = _read_quoted_at(k_pos)
                    if q is not None and _peek_nonws(q[1])[0] == ":":
                        if stack[-1][1] == "sub_scores" and q[0] in _POST_SUBSCORES_KEYS:
                            stack.pop()
                            out.append("},")
                        else:
                            out.append(",")
                        i = k_pos
                        continue
            elif stack[-1][1] == "sub_scores" and nxt_ch == '"':
                q = _read_quoted_at(nxt_pos)
                if q is not None and q[0] in _POST_SUBSCORES_KEYS and _peek_nonws(q[1])[0] == ":":
                    stack.pop()
                    out.append("},")
                    i += 1
                    continue
            out.append(ch)
        else:
            if not ch.isspace() and ch != ":":
                just_read_key = None
            out.append(ch)
        i += 1

    while stack:
        top = stack.pop()
        out.append("}" if top[0] == "{" else "]")
    return "".join(out)


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM text output."""
    text = text.strip()
    # Direct parse first
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for block in fenced:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    # Outermost braces fallback
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = text[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # Preserve quoted text (including escaped quotes) while removing trailing commas.
            cleaned = re.sub(r'("(?:[^"\\]|\\.)*")|,\s*(?=[}\]])', r"\1", candidate)
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                repaired = _repair_json_structure(cleaned)
                try:
                    obj = json.loads(repaired)
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError as exc:
                    snippet = candidate[max(0, exc.pos - 60) : exc.pos + 60]
                    raise ValueError(
                        f"Invalid JSON object ({exc.msg} at char {exc.pos}; "
                        f"braces {candidate.count('{')}/{candidate.count('}')}): {snippet!r}"
                    ) from exc

    raise ValueError(f"Could not extract valid JSON object from model output: {text[:300]!r}")


@contextmanager
def _file_lock(file_obj: Any, *, exclusive: bool) -> Iterator[None]:
    """Acquire an advisory POSIX file lock around checkpoint I/O when supported."""
    if fcntl is None:
        yield
        return
    try:
        fd = file_obj.fileno()
    except (AttributeError, io.UnsupportedOperation):
        yield
        return
    lock_mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    locked = False
    try:
        fcntl.flock(fd, lock_mode)
        locked = True
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.ENOLCK):
            raise
    try:
        yield
    finally:
        if locked:
            fcntl.flock(fd, fcntl.LOCK_UN)


class CheckpointStore:
    """Thread- and process-safe, append-only JSONL cache for resumable runs."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            with self.path.open("rb") as f:
                with _file_lock(f, exclusive=False):
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line.decode("utf-8"))
                            if not isinstance(rec, dict):
                                continue
                            key = rec.get("cache_key")
                            if isinstance(key, str):
                                self._cache[key] = rec
                        except (json.JSONDecodeError, UnicodeDecodeError):
                            continue

    @staticmethod
    def make_key(*parts: Any) -> str:
        payload = json.dumps(parts, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    @staticmethod
    def evaluator_key_parts(evaluator: BaseOfflineEvaluator) -> tuple[str, ...]:
        """Keep the provider/model key unless an adapter supplies extra settings."""
        return (evaluator.provider, evaluator.model, *getattr(evaluator, "cache_options", ()))

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            return self._cache.get(key)

    def put(self, key: str, record: dict[str, Any]) -> None:
        entry = {"cache_key": key, "saved_at": time.time(), **record}
        line = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            with self.path.open("a+b") as f:
                with _file_lock(f, exclusive=True):
                    # A stopped run may leave a complete or partial record without a newline.
                    if f.seek(0, io.SEEK_END):
                        f.seek(-1, io.SEEK_END)
                        if f.read(1) != b"\n":
                            line = b"\n" + line
                    f.seek(0, io.SEEK_END)
                    f.write(line)
                    f.flush()
            self._cache[key] = entry

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


class BaseOfflineEvaluator(ABC):
    """Abstract base class for strict-offline LLM evaluators.

    Subclasses MUST guarantee that the underlying model has zero web search,
    zero browsing, and zero external tool invocation during evaluation.
    """

    provider: str = "unknown"
    model: str = "unknown"
    supports_vision: bool = False

    @abstractmethod
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        schema_hint: dict[str, Any] | None = None,
        image_paths: list[str | Path] | None = None,
        retries: int = 3,
    ) -> EvalResponse:
        """Run a strictly offline completion and return parsed JSON."""
