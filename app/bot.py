"""The Pipecat voice pipeline for one phone call.

Frame flow, left to right:

    Twilio WS -> transport.input() -> Deepgram STT -> user aggregator
              -> Venice LLM -> Cartesia TTS -> transport.output() -> Twilio WS
                                                  -> assistant aggregator

The two aggregators maintain the shared LLMContext (conversation history) so
the LLM sees the full dialogue on every turn. A CallRecorder observer watches
frames from the side to build the transcript and time the responses, without
sitting in the audio path.
"""

from __future__ import annotations

from loguru import logger
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.workers.runner import WorkerRunner

from app.calendar_client import build_calendar
from app.call_log import CallRecord
from app.config import Settings
from app.observers import CallRecorder
from app.prompts import GREETING_INSTRUCTION, system_prompt
from app.tools import CallContext, build_tools
from app.venice_llm import VeniceLLMService


async def run_bot(
    websocket,
    stream_sid: str,
    call_sid: str,
    settings: Settings,
    record: CallRecord,
    caller_number: str = "",
) -> None:
    """Run a single call to completion. Returns when the caller hangs up."""

    # --- Transport: speaks Twilio's mu-law/base64 media-stream dialect ----
    serializer = TwilioFrameSerializer(
        stream_sid=stream_sid,
        call_sid=call_sid,
        account_sid=settings.twilio_account_sid,
        auth_token=settings.twilio_auth_token,
    )
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            # Twilio streams raw mu-law frames, not WAV files.
            add_wav_header=False,
            serializer=serializer,
        ),
    )

    # --- Services --------------------------------------------------------
    stt = DeepgramSTTService(
        api_key=settings.deepgram_api_key,
        settings=DeepgramSTTService.Settings(
            model=settings.deepgram_model,
            language="en-US",
            # Interim results let the VAD/aggregator react before the caller
            # finishes, which is what makes barge-in feel instant.
            interim_results=True,
            smart_format=True,
            punctuate=True,
            # Callers spell out house numbers and ZIPs. Without this they
            # transcribe as words ("forty eight sixteen"), which the model
            # then has to reassemble into an address.
            numerals=True,
        ),
    )

    llm = VeniceLLMService(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        settings=VeniceLLMService.Settings(
            model=settings.llm_model,
            # Pipecat 1.9+ wants the persona here rather than as a system
            # message inside the context.
            system_instruction=system_prompt(settings),
            # Low, not zero: the agent should sound human, but it must not
            # improvise around the scoping rules.
            temperature=0.3,
            # A hard ceiling is the cheapest defence against the model
            # monologuing at a caller who is waiting on the line.
            max_tokens=150,
        ),
    )

    tts = CartesiaTTSService(
        api_key=settings.cartesia_api_key,
        settings=CartesiaTTSService.Settings(
            voice=settings.cartesia_voice_id,
            model=settings.cartesia_model,
        ),
    )

    # --- Tools -----------------------------------------------------------
    # Built per call so each closes over this call's calendar and record.
    call_ctx = CallContext(
        settings=settings,
        calendar=build_calendar(settings),
        record=record,
        caller_number=caller_number,
    )
    tools = build_tools(call_ctx)

    # --- Conversation state ----------------------------------------------
    # The persona lives in the LLM service's system_instruction; the context
    # holds the dialogue and the tool definitions.
    context = LLMContext(tools=tools)
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            # Silero VAD decides when the caller's turn ends and, crucially,
            # when they have started talking over the bot (barge-in).
            vad_analyzer=SileroVADAnalyzer(
                sample_rate=settings.audio_sample_rate,
                params=VADParams(
                    confidence=settings.vad_confidence,
                    stop_secs=settings.vad_stop_secs,
                ),
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            aggregators.user(),
            llm,
            tts,
            transport.output(),
            aggregators.assistant(),
        ]
    )

    recorder = CallRecorder(record)
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=settings.audio_sample_rate,
            audio_out_sample_rate=settings.audio_sample_rate,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[recorder],
        conversation_id=call_sid,
        # Hang up a call that has gone silent rather than billing forever.
        idle_timeout_secs=90,
    )
    runner = WorkerRunner(handle_sigint=False, force_gc=True)

    @transport.event_handler("on_client_connected")
    async def _on_connected(_transport, _client):
        logger.info(f"Call {call_sid}: media stream connected, greeting caller")
        # Nudge the LLM to speak first; the caller should never hear dead air.
        # VeniceLLMService rewrites this to the user role on the way out,
        # because Venice rejects a request with no user message.
        context.add_message({"role": "developer", "content": GREETING_INSTRUCTION})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def _on_disconnected(_transport, _client):
        logger.info(f"Call {call_sid}: caller disconnected")
        await runner.cancel()

    try:
        await runner.add_workers(worker)
        await runner.run()
    finally:
        recorder.finalize()
