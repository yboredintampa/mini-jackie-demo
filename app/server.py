"""FastAPI entrypoint: the two endpoints Twilio talks to.

    POST /twiml  -> Twilio fetches this when a call arrives; we answer with
                    <Connect><Stream> pointing at our WebSocket.
    WS   /ws     -> Twilio opens this and streams the caller's audio both ways.
"""

from __future__ import annotations

import sys

from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger
from pipecat.runner.utils import parse_telephony_websocket

from app.bot import run_bot
from app.calendar_client import build_calendar
from app.call_log import CallRecord
from app.config import get_settings

logger.remove()
logger.add(sys.stderr, level="INFO")

app = FastAPI(title="mini-Jackie", version="0.2.0")


@app.get("/health")
async def health() -> JSONResponse:
    settings = get_settings()
    return JSONResponse(
        {
            "status": "ok",
            "business": settings.business_name,
            "llm_model": settings.llm_model,
            "sms_confirmation": settings.enable_sms_confirmation,
            # Surfaces which calendar backend is live, so a misconfigured
            # Google credential shows up here rather than mid-call.
            "calendar": type(build_calendar(settings)).__name__,
        }
    )


def sanitize_caller_id(raw: str) -> str:
    """Reduce a submitted caller ID to something safe to put in XML.

    /twiml is reachable by anyone who finds the tunnel URL, and whatever
    arrives in the From field is interpolated into a TwiML attribute. An
    unescaped quote there lets a stranger close the attribute and append
    their own verbs - a <Say> of their choosing, or a second <Stream>
    pointing at a host they control.

    Escaping would be enough, but discarding is better and costs nothing: a
    caller ID is only ever a leading plus and digits, so anything else is
    not a phone number and is dropped rather than sanitized. Callers keep
    their number; attackers get an empty string.
    """
    digits = "".join(c for c in raw if c.isdigit())
    if not digits:
        return ""
    return f"+{digits}" if raw.lstrip().startswith("+") else digits


@app.api_route("/twiml", methods=["GET", "POST"])
async def twiml(request: Request) -> HTMLResponse:
    """Return TwiML that bridges the call into our WebSocket.

    Twilio requires an absolute wss:// URL, so we derive it from the inbound
    request's Host header. That makes the app work behind any ngrok URL
    without reconfiguration.

    The caller's number is passed through as a Stream parameter: the media
    stream itself carries no caller ID, and we want it for the callback
    number so the caller does not have to recite their own phone number.
    """
    host = request.headers.get("x-forwarded-host") or request.url.hostname
    ws_url = f"wss://{host}/ws"

    from_number = ""
    if request.method == "POST":
        try:
            form = await request.form()
            from_number = sanitize_caller_id(str(form.get("From", "") or ""))
        except Exception as exc:  # noqa: BLE001 - a bad body must not drop the call
            # Logged, not swallowed: a missing python-multipart made this fail
            # silently once already, costing caller ID on every call.
            logger.warning(f"Could not parse TwiML form body ({exc!r}); no caller ID")

    logger.info(f"Serving TwiML, bridging call to {ws_url}")

    # <Connect> (not <Start>) because we need a bidirectional stream: the
    # caller's audio in AND our synthesized speech back out.
    body = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Connect>
    <Stream url="{ws_url}">
      <Parameter name="from_number" value="{from_number}" />
    </Stream>
  </Connect>
</Response>"""
    return HTMLResponse(content=body, media_type="application/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()
    settings.require()

    # Twilio sends a "connected" frame then a "start" frame carrying the
    # identifiers we need; this helper consumes both and hands them back.
    transport_type, call_data = await parse_telephony_websocket(websocket)
    if transport_type != "twilio":
        logger.warning(f"Unexpected telephony provider on /ws: {transport_type}")

    stream_sid = call_data["stream_id"]
    call_sid = call_data["call_id"]
    caller_number = call_data.get("from") or ""

    record = CallRecord(
        call_sid=call_sid,
        stream_sid=stream_sid,
        from_number=caller_number,
        to_number=settings.twilio_phone_number,
    )
    logger.info(f"Call {call_sid} starting (stream {stream_sid}, from {caller_number or 'unknown'})")

    try:
        await run_bot(websocket, stream_sid, call_sid, settings, record, caller_number)
    except Exception as exc:
        logger.exception(f"Call {call_sid} failed")
        record.add_error("call", str(exc))
        raise
    finally:
        record.finish()
