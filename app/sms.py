"""Booking confirmation SMS, disabled by default.

Why default-off: in the US, application-to-person traffic over a 10-digit long
code must be registered under A2P 10DLC before carriers will deliver it.
An unregistered number gets silently filtered or hard-blocked (Twilio error
30034), so a demo that "sends" confirmations would look like it worked while
no message ever arrived.

With the flag off we log the exact body that would have been sent. That keeps
the behaviour observable and testable, and makes turning it on a config change
rather than a code change once registration clears.
"""

from __future__ import annotations

import asyncio
from datetime import datetime

from loguru import logger

from app.calendar_client import SLOT_DURATION
from app.config import Settings
from app.scoping import JobType


def confirmation_body(
    settings: Settings,
    caller_name: str,
    start: datetime,
    address: str,
    job_type: JobType,
) -> str:
    """The SMS text. Written for the eye, unlike everything the agent speaks."""
    first_name = (caller_name or "").strip().split(" ")[0] or "there"

    def clock(dt: datetime) -> str:
        return dt.strftime("%I:%M %p").lstrip("0")

    end = start + SLOT_DURATION
    window = f"{start.strftime('%a %b %d')} between {clock(start)} and {clock(end)}"
    return (
        f"Hi {first_name}, {settings.business_name} has you down for "
        f"{job_type.phrase} estimate on {window} at {address}. "
        "Reply STOP to opt out."
    )


async def send_confirmation(
    settings: Settings,
    to_number: str,
    body: str,
) -> dict:
    """Send the confirmation, or log it when SMS is disabled.

    Returns a dict describing what happened, which is recorded on the call
    record either way so the transcript shows what the caller was told.
    """
    if not settings.enable_sms_confirmation:
        logger.info(
            "SMS disabled (ENABLE_SMS_CONFIRMATION=false). Would have sent to "
            f"{to_number}: {body!r}"
        )
        return {"sent": False, "reason": "disabled_pending_a2p_10dlc", "to": to_number, "body": body}

    if not (settings.twilio_account_sid and settings.twilio_auth_token):
        logger.warning("SMS enabled but Twilio credentials are missing; not sending.")
        return {"sent": False, "reason": "missing_credentials", "to": to_number, "body": body}

    def _send() -> str:
        # Imported here so the dependency is only needed when SMS is on.
        from twilio.rest import Client  # noqa: PLC0415

        client = Client(settings.twilio_account_sid, settings.twilio_auth_token)
        message = client.messages.create(
            to=to_number, from_=settings.twilio_phone_number, body=body
        )
        return message.sid

    try:
        # The Twilio SDK is synchronous; keep it off the event loop so it
        # cannot stall audio while the HTTP request is in flight.
        sid = await asyncio.to_thread(_send)
        logger.info(f"Confirmation SMS sent to {to_number} (sid {sid})")
        return {"sent": True, "sid": sid, "to": to_number, "body": body}
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Confirmation SMS to {to_number} failed: {exc}")
        return {"sent": False, "reason": str(exc), "to": to_number, "body": body}
