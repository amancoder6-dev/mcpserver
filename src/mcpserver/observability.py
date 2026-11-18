"""Per-request JSONL tracing with token, latency, and cost measurements."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_LOG_LOCK = threading.Lock()
_SECRET_PATTERN = re.compile(
    r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|"
    r"gsk_[A-Za-z0-9]{20,})\b|"
    r"\bBearer\s+[A-Za-z0-9._~-]+",
    re.IGNORECASE,
)


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_PATTERN.sub("[REDACTED]", value)
    if isinstance(value, dict):
        return {
            str(key): "[REDACTED]"
            if str(key).casefold() in {"approval_id", "github_personal_access_token", "groq_api_key"}
            else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


class RequestTrace:
    """Collect all observable events and persist a request as one JSONL record."""

    def __init__(self, user_input: str) -> None:
        self.trace_id = str(uuid.uuid4())
        self.timestamp = datetime.now(timezone.utc).isoformat()
        self.user_input = user_input
        self.started_at = time.perf_counter()
        self.llm_calls: list[dict[str, Any]] = []
        self.tool_calls: list[dict[str, Any]] = []
        self.final_result = ""
        self.total_cost_usd = 0.0
        self.total_latency_ms = 0.0
        self._persisted = False

    def record_llm(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        input_data: Any,
        output_data: Any,
        cost_usd: float,
    ) -> None:
        self.llm_calls.append(
            {
                "model": model,
                "input": _redact(input_data),
                "output": _redact(output_data),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency_ms": round(latency_ms, 2),
                "estimated_cost_usd": round(cost_usd, 8),
            }
        )
        self.total_cost_usd += cost_usd

    def record_tool(
        self,
        *,
        name: str,
        arguments: Any,
        result: Any,
        latency_ms: float,
        failed: bool,
        diagnostic_traceback: str | None = None,
    ) -> None:
        event = {
            "name": name,
            "arguments": _redact(arguments),
            "result": _redact(result),
            "latency_ms": round(latency_ms, 2),
            "failed": failed,
        }
        if diagnostic_traceback:
            event["diagnostic_traceback"] = _redact(diagnostic_traceback)
        self.tool_calls.append(event)

    def finish(self, final_result: str) -> None:
        self.final_result = final_result
        self.total_latency_ms = round(
            (time.perf_counter() - self.started_at) * 1000, 2
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "timestamp": self.timestamp,
            "user_input": _redact(self.user_input),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "final_result": _redact(self.final_result),
            "total_cost_usd": round(self.total_cost_usd, 8),
            "total_latency_ms": self.total_latency_ms,
        }

    def persist(self) -> None:
        """Append or update this trace in the configured local JSONL file."""
        destination = Path(os.getenv("OBSERVABILITY_LOG_PATH", "logs/traces.jsonl"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.as_dict(), ensure_ascii=True)
        with _LOG_LOCK:
            if self._persisted and destination.exists():
                lines = destination.read_text(encoding="utf-8").splitlines()
                for index, line in enumerate(lines):
                    try:
                        if json.loads(line).get("trace_id") == self.trace_id:
                            lines[index] = serialized
                            destination.write_text(
                                "\n".join(lines) + "\n", encoding="utf-8"
                            )
                            return
                    except json.JSONDecodeError:
                        continue
            with destination.open("a", encoding="utf-8") as log_file:
                log_file.write(serialized + "\n")
            self._persisted = True
