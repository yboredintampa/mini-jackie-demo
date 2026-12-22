"""Google Calendar backend for the booking calendar.

Three decisions worth defending:

1. **The Google client is blocking, so every call is wrapped in
   ``asyncio.to_thread``.** ``google-api-python-client`` is synchronous. A
   synchronous HTTP round trip on the event loop stalls the whole pipeline,
   and in a voice app a stalled pipeline is silence on the phone while the
   caller waits. Threads are the cheap fix; the alternative is an async
   HTTP client and hand-rolled auth, which is a lot of surface for one
   feature.

2. **The Google imports are lazy.** They live in the ``google`` extra, so a
   plain ``uv sync`` installs neither. Importing them at module scope would
   make this file unimportable in the default install, which in turn would
   break ``build_calendar``'s import and the test suite. Importing inside
   ``_build_service`` keeps the base install working.

3. **The service object is injectable.** Tests pass a fake in and exercise
   the real request-building and response-parsing without credentials or a
   network. Without that seam, the only way to test this class is against
   live Google.

Only ``booked_starts`` and ``create`` are implemented. Window validation,
double-booking refusal and past-time rejection all live in the base class,
so both backends enforce the same rules.
"""

from __future__ import annotations

import asyncio
from datetime import date as Date
from datetime import datetime, time, timedelta
from typing import Any

from loguru import logger

from app.calendar_client import (
    SLOT_DURATION,
    Booking,
    CalendarClient,
    CalendarError,
)

#: Read/write access to the target calendar, and nothing else.
SCOPES = ("https://www.googleapis.com/auth/calendar.events",)

#: Google defaults to 250 per page and caps at 2500. A day holds four
#: windows, so 50 is generous and keeps the response small. Pagination is
#: deliberately not handled: if a day ever holds more than 50 events this
#: under-reports what is booked, which would offer a taken window. That is
#: the one failure mode here worth knowing about.
MAX_EVENTS_PER_DAY = 50


class GoogleCalendarClient(CalendarClient):
    """Calendar backed by a Google Calendar via a service account.

    Activates automatically when GOOGLE_SERVICE_ACCOUNT_FILE and
    GOOGLE_CALENDAR_ID are both set. See ``build_calendar``.
    """

    def __init__(
        self,
        service_account_file: str,
        calendar_id: str,
        timezone: str = "America/New_York",
        service: Any | None = None,
    ) -> None:
        super().__init__(timezone)
        self.service_account_file = service_account_file
        self.calendar_id = calendar_id
        # Injected by tests; built on first use in production.
        self._service = service

    # --- plumbing --------------------------------------------------------

    def _build_service(self) -> Any:
        """Construct the Google client. Called once, off the event loop."""
        try:
            from google.oauth2 import service_account  # noqa: PLC0415
            from googleapiclient.discovery import build  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - depends on install
            raise CalendarError(
                "Google Calendar is configured but its dependencies are not "
                "installed. Run: uv sync --extra google"
            ) from exc

        credentials = service_account.Credentials.from_service_account_file(
            self.service_account_file, scopes=list(SCOPES)
        )
        # cache_discovery=False: the file cache needs oauth2client, which is
        # deprecated, and warns loudly on every start without it.
        return build("calendar", "v3", credentials=credentials, cache_discovery=False)

    async def _events(self) -> Any:
        """The events() resource, building the service on first use."""
        if self._service is None:
            self._service = await asyncio.to_thread(self._build_service)
        return self._service.events()

    def _day_bounds(self, day: Date) -> tuple[str, str]:
        """RFC-3339 start and end of ``day`` in the shop's timezone."""
        start = datetime.combine(day, time.min, tzinfo=self.tz)
        return start.isoformat(), (start + timedelta(days=1)).isoformat()

    # --- CalendarClient --------------------------------------------------

    async def booked_starts(self, day: Date) -> set[datetime]:
        """Start times already taken on ``day``, per Google."""
        events = await self._events()
        time_min, time_max = self._day_bounds(day)

        def _list() -> dict:
            return events.list(
                calendarId=self.calendar_id,
                timeMin=time_min,
                timeMax=time_max,
                # Expand recurring events into their instances, otherwise a
                # weekly block shows up once and the other instances are
                # invisible to the availability check.
                singleEvents=True,
                orderBy="startTime",
                maxResults=MAX_EVENTS_PER_DAY,
            ).execute()

        try:
            response = await asyncio.to_thread(_list)
        except Exception as exc:  # noqa: BLE001 - see below
            # Treating an API failure as "nothing is booked" would offer a
            # caller a window that is already taken. Refusing to answer is
            # the safer failure: the agent apologises instead of double-booking.
            raise CalendarError(f"Could not read the calendar: {exc}") from exc

        starts: set[datetime] = set()
        for event in response.get("items", []):
            raw = (event.get("start") or {}).get("dateTime")
            if not raw:
                # All-day events carry 'date', not 'dateTime'. They block
                # nothing in particular, so they are ignored.
                continue
            starts.add(datetime.fromisoformat(raw).astimezone(self.tz))
        return starts

    async def create(self, booking: Booking) -> str:
        """Insert the booking as an event and return the Google event id."""
        events = await self._events()
        body = {
            "summary": f"{booking.job_type.label} estimate - {booking.caller_name}",
            "location": booking.address,
            # Whoever picks this up in the van needs the callback number and
            # the scope without opening another system.
            "description": "\n".join(
                filter(
                    None,
                    [
                        f"Caller: {booking.caller_name}",
                        f"Phone: {booking.phone}",
                        f"Job: {booking.job_type.label}",
                        f"Notes: {booking.notes}" if booking.notes else "",
                        f"Call SID: {booking.call_sid}" if booking.call_sid else "",
                        "Booked by the AI appointment setter.",
                    ],
                )
            ),
            "start": {
                "dateTime": booking.start.isoformat(),
                "timeZone": self.tz.key,
            },
            "end": {
                "dateTime": (booking.start + SLOT_DURATION).isoformat(),
                "timeZone": self.tz.key,
            },
        }

        def _insert() -> dict:
            return events.insert(calendarId=self.calendar_id, body=body).execute()

        try:
            created = await asyncio.to_thread(_insert)
        except Exception as exc:  # noqa: BLE001
            raise CalendarError(f"Could not create the event: {exc}") from exc

        event_id = created.get("id", "")
        logger.info(
            f"Google Calendar: booked {booking.start.isoformat()} "
            f"for {booking.caller_name} (event {event_id})"
        )
        return event_id
