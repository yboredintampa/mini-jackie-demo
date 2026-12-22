"""Structured record of one call, written to logs/calls/<call_sid>.json.

Why a file per call rather than a line per event in one log: when a booking
goes wrong the question is always "what happened on *that* call", and a single
self-contained document answers it without grepping. It also gives something
concrete to replay against when tuning the prompt.

The record is flushed after every mutation, so a crashed or dropped call still
leaves the transcript up to the point of failure on disk.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from loguru import logger


class Outcome(str, Enum):
    """How the call ended. Drives the only metric that matters per call."""

    INCOMPLETE = "incomplete"      # caller hung up mid-qualification
    BOOKED = "booked"              # estimate on the calendar
    DISQUALIFIED = "disqualified"  # out of scope, deliberately not booked
    EMERGENCY = "emergency"        # safety hazard, escalated to a human


def _now() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


@dataclass
class CallRecord:
    """Everything worth knowing about a single call."""

    call_sid: str
    stream_sid: str = ""
    from_number: str = ""
    to_number: str = ""
    started_at: str = field(default_factory=_now)
    ended_at: str | None = None
    outcome: Outcome = Outcome.INCOMPLETE
    transcript: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latencies_ms: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    # Not serialized: wall-clock marker for the in-flight turn.
    _turn_started: float | None = field(default=None, repr=False, compare=False)

    log_dir: Path = field(default=Path("logs/calls"), repr=False, compare=False)

    # --- recording ------------------------------------------------------

    def add_turn(self, role: str, text: str) -> None:
        """Record one side of the conversation."""
        text = (text or "").strip()
        if not text:
            return
        self.transcript.append({"at": _now(), "role": role, "text": text})
        self.flush()

    def add_tool_call(self, name: str, arguments: dict | None, result: Any = None,
                      error: str | None = None) -> None:
        entry: dict[str, Any] = {"at": _now(), "name": name, "arguments": arguments or {}}
        if error is not None:
            entry["error"] = error
        else:
            entry["result"] = result
        self.tool_calls.append(entry)
        self.flush()

    def add_error(self, where: str, message: str) -> None:
        self.errors.append({"at": _now(), "where": where, "message": message})
        self.flush()

    # --- latency --------------------------------------------------------

    def mark_user_stopped(self) -> None:
        """Start the clock on a response: the caller just stopped talking."""
        self._turn_started = time.monotonic()

    def mark_bot_started(self) -> None:
        """Stop the clock: the first byte of the reply is on the wire.

        This is the number that decides whether the bot feels alive. It spans
        end-of-speech detection, STT finalization, LLM time-to-first-token and
        TTS time-to-first-byte.
        """
        if self._turn_started is None:
            return
        elapsed = (time.monotonic() - self._turn_started) * 1000
        self.latencies_ms.append({"at": _now(), "response_ms": round(elapsed)})
        self._turn_started = None
        self.flush()

    # --- lifecycle ------------------------------------------------------

    def set_outcome(self, outcome: Outcome) -> None:
        # An emergency outranks everything else that happened on the call.
        if self.outcome is Outcome.EMERGENCY and outcome is not Outcome.EMERGENCY:
            return
        self.outcome = outcome
        self.flush()

    def finish(self) -> None:
        self.ended_at = _now()
        self.flush()
        logger.info(
            f"Call {self.call_sid} outcome={self.outcome.value} "
            f"turns={len(self.transcript)} tools={len(self.tool_calls)} "
            f"median_response_ms={self.median_response_ms()}"
        )

    def median_response_ms(self) -> int | None:
        values = sorted(x["response_ms"] for x in self.latencies_ms)
        if not values:
            return None
        return values[len(values) // 2]

    # --- persistence ----------------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "call_sid": self.call_sid,
            "stream_sid": self.stream_sid,
            "from_number": self.from_number,
            "to_number": self.to_number,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "outcome": self.outcome.value,
            "median_response_ms": self.median_response_ms(),
            "transcript": self.transcript,
            "tool_calls": self.tool_calls,
            "latencies_ms": self.latencies_ms,
            "errors": self.errors,
        }

    @property
    def path(self) -> Path:
        # call_sid comes from Twilio, but it lands in a filename, so strip
        # anything that could walk out of the log directory.
        safe = "".join(c for c in self.call_sid if c.isalnum() or c in "-_") or "unknown"
        return self.log_dir / f"{safe}.json"

    def flush(self) -> None:
        """Write the record. Never let logging break a live call."""
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Could not write call record {self.call_sid}: {exc}")
