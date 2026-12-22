"""Shared fixtures.

Two rules hold across the whole suite:

* **No network.** Nothing here touches Deepgram, Cartesia, Venice, Twilio or
  Google. The tools are exercised against a local JSON calendar in a tmp
  directory, and the Google backend against an injected fake. A suite that
  needs the internet is a suite nobody runs.

* **No .env.** Settings are constructed explicitly rather than read from the
  environment, so the suite passes on a fresh clone with no secrets present
  and cannot accidentally book against a real calendar.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from app.calendar_client import LocalJsonCalendar
from app.call_log import CallRecord
from app.config import Settings
from app.tools import CallContext, build_tools

TIMEZONE = "America/New_York"
CALLER_ID = "+18135550142"


@pytest.fixture
def tz() -> ZoneInfo:
    return ZoneInfo(TIMEZONE)


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings with placeholder credentials and a throwaway calendar path."""
    return Settings(
        twilio_account_sid="AC_test",
        twilio_auth_token="test_token",
        # 555-01xx is the reserved fictional range, so nothing here is dialable.
        twilio_phone_number="+15555550100",
        deepgram_api_key="test",
        cartesia_api_key="test",
        llm_api_key="test",
        business_name="Bayline Electrical",
        timezone=TIMEZONE,
        enable_sms_confirmation=False,
        google_service_account_file="",
        google_calendar_id="",
        bookings_file=str(tmp_path / "bookings.json"),
    )


@pytest.fixture
def calendar(settings, tmp_path) -> LocalJsonCalendar:
    return LocalJsonCalendar(path=tmp_path / "bookings.json", timezone=TIMEZONE)


@pytest.fixture
def record(tmp_path) -> CallRecord:
    return CallRecord(
        call_sid="CAtest00000000000000000000000001",
        from_number=CALLER_ID,
        log_dir=tmp_path / "calls",
    )


@pytest.fixture
def ctx(settings, calendar, record) -> CallContext:
    return CallContext(
        settings=settings,
        calendar=calendar,
        record=record,
        caller_number=CALLER_ID,
    )


@pytest.fixture
def tools(ctx):
    """The four tool callables, named for readability in the tests."""
    check_availability, book_appointment, log_disqualified_lead, flag_safety_emergency = (
        build_tools(ctx)
    )
    return {
        "check_availability": check_availability,
        "book_appointment": book_appointment,
        "log_disqualified_lead": log_disqualified_lead,
        "flag_safety_emergency": flag_safety_emergency,
    }


class FakeParams:
    """Stand-in for Pipecat's FunctionCallParams.

    The tools only ever use ``result_callback``, so that is all this needs.
    Capturing the result is what lets the tests assert on what the model
    would have been told.
    """

    def __init__(self) -> None:
        self.result = None

    async def result_callback(self, result, properties=None) -> None:
        self.result = result


@pytest.fixture
def invoke():
    """Call a tool the way Pipecat would and hand back its result."""

    async def _invoke(tool, **kwargs):
        params = FakeParams()
        await tool(params, **kwargs)
        return params.result

    return _invoke


@pytest.fixture
def next_working_day(tz):
    """A date far enough out to be bookable, and never a Sunday.

    Tests must not assert against a hard-coded date: the calendar refuses
    windows in the past, so a fixed date turns the suite red once it passes.
    """
    day = (datetime.now(tz=tz) + timedelta(days=10)).date()
    while day.weekday() == 6:  # Sunday
        day += timedelta(days=1)
    return day
