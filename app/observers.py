"""Transcript and latency capture.

Implemented as a Pipecat observer rather than a processor in the pipeline:
an observer sees every frame pushed between every pair of processors without
sitting in the audio path, so it cannot add latency or drop a frame. Pipecat
1.19 ships no TranscriptProcessor, so this is also where the transcript comes
from.

Frames are pushed between many processor pairs, so ``first_push`` is used to
count each frame once.
"""

from __future__ import annotations

import re

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    ErrorFrame,
    TranscriptionFrame,
    TTSTextFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.observers.base_observer import BaseObserver, FramePushed

from app.call_log import CallRecord


class CallRecorder(BaseObserver):
    """Writes the conversation and its response latencies onto a CallRecord."""

    def __init__(self, record: CallRecord) -> None:
        super().__init__()
        self._record = record
        # TTS text arrives word by word; buffer it into one utterance and flush
        # when the caller speaks or the call ends.
        self._bot_buffer: list[str] = []

    async def on_push_frame(self, data: FramePushed) -> None:
        if not data.first_push:
            return
        frame = data.frame

        if isinstance(frame, TranscriptionFrame):
            # A final transcript means the caller's turn is on the record.
            self._flush_bot()
            self._record.add_turn("caller", frame.text)

        elif isinstance(frame, TTSTextFrame):
            self._bot_buffer.append(frame.text)

        elif isinstance(frame, UserStoppedSpeakingFrame):
            # Start the response clock here: this is the moment the caller
            # stops talking and starts waiting.
            self._flush_bot()
            self._record.mark_user_stopped()

        elif isinstance(frame, BotStartedSpeakingFrame):
            self._record.mark_bot_started()

        elif isinstance(frame, ErrorFrame):
            message = getattr(frame, "error", None) or str(frame)
            logger.error(f"Call {self._record.call_sid}: pipeline error: {message}")
            self._record.add_error("pipeline", str(message))

    def _flush_bot(self) -> None:
        if not self._bot_buffer:
            return
        # TTSTextFrame carries word-level text with no surrounding whitespace,
        # so the pieces are joined with spaces and the spacing before
        # punctuation is then tidied up.
        text = " ".join(part.strip() for part in self._bot_buffer if part.strip())
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        self._bot_buffer.clear()
        if text:
            self._record.add_turn("agent", text)

    def finalize(self) -> None:
        """Flush anything still buffered when the call ends."""
        self._flush_bot()
