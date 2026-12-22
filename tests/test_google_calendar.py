"""The Google Calendar backend, exercised against a fake service object.

No credentials and no network. ``GoogleCalendarClient`` takes an optional
``service``, which is the seam that makes this testable: the fake records the
requests it was given, so the tests can assert on the real request-building
and response-parsing code rather than mocking it away.

What is deliberately *not* tested here: that Google itself behaves as
documented. The parameter names and response shape were checked against the
published API reference and against the client's own bundled discovery
document; these tests cover our side of that contract.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.calendar_client import SLOT_DURATION, CalendarError, SlotUnavailable
from app.google_calendar import MAX_EVENTS_PER_DAY, GoogleCalendarClient
from app.scoping import JobType
from tests.test_calendar import a_booking

CALENDAR_ID = "bayline@example.com"


class FakeRequest:
    def __init__(self, response, raises=None):
        self._response = response
        self._raises = raises

    def execute(self):
        if self._raises:
            raise self._raises
        return self._response


class FakeEvents:
    """Stands in for service.events()."""

    def __init__(self, items=None, list_raises=None, insert_raises=None):
        self.items = items or []
        self.list_calls: list[dict] = []
        self.insert_calls: list[dict] = []
        self._list_raises = list_raises
        self._insert_raises = insert_raises

    def list(self, **kwargs):
        self.list_calls.append(kwargs)
        return FakeRequest({"items": self.items}, raises=self._list_raises)

    def insert(self, **kwargs):
        self.insert_calls.append(kwargs)
        return FakeRequest({"id": "google-event-123"}, raises=self._insert_raises)


class FakeService:
    def __init__(self, events: FakeEvents):
        self._events = events

    def events(self) -> FakeEvents:
        return self._events


def timed_event(start_iso: str) -> dict:
    return {"start": {"dateTime": start_iso}}


@pytest.fixture
def events() -> FakeEvents:
    return FakeEvents()


@pytest.fixture
def google(events) -> GoogleCalendarClient:
    return GoogleCalendarClient(
        service_account_file="unused-because-service-is-injected.json",
        calendar_id=CALENDAR_ID,
        timezone="America/New_York",
        service=FakeService(events),
    )


class TestReadingAvailability:
    async def test_it_asks_for_exactly_one_day(self, google, events, tz):
        day = datetime(2027, 1, 4, tzinfo=tz).date()
        await google.booked_starts(day)

        request = events.list_calls[0]
        assert request["calendarId"] == CALENDAR_ID
        assert request["timeMin"] == "2027-01-04T00:00:00-05:00"
        assert request["timeMax"] == "2027-01-05T00:00:00-05:00"

    async def test_recurring_events_are_expanded(self, google, events, tz):
        # Without singleEvents a weekly block appears once and its other
        # instances are invisible to the availability check.
        await google.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date())
        request = events.list_calls[0]
        assert request["singleEvents"] is True
        assert request["orderBy"] == "startTime"

    async def test_the_page_size_is_bounded(self, google, events, tz):
        await google.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date())
        assert events.list_calls[0]["maxResults"] == MAX_EVENTS_PER_DAY
        assert MAX_EVENTS_PER_DAY <= 2500  # Google's documented ceiling

    async def test_timed_events_become_booked_starts(self, google, events, tz):
        events.items = [
            timed_event("2027-01-04T08:00:00-05:00"),
            timed_event("2027-01-04T14:00:00-05:00"),
        ]
        starts = await google.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date())
        assert starts == {
            datetime(2027, 1, 4, 8, tzinfo=tz),
            datetime(2027, 1, 4, 14, tzinfo=tz),
        }

    async def test_times_in_another_offset_are_normalised(self, google, events, tz):
        # Google may hand back UTC. 13:00Z is 08:00 Eastern; if this is not
        # converted, the slot comparison silently never matches and the
        # window looks free.
        events.items = [timed_event("2027-01-04T13:00:00Z")]
        starts = await google.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date())
        assert starts == {datetime(2027, 1, 4, 8, tzinfo=tz)}

    async def test_all_day_events_are_ignored(self, google, events, tz):
        # All-day entries carry 'date' rather than 'dateTime' and block no
        # particular window.
        events.items = [
            {"start": {"date": "2027-01-04"}},
            timed_event("2027-01-04T10:00:00-05:00"),
        ]
        starts = await google.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date())
        assert starts == {datetime(2027, 1, 4, 10, tzinfo=tz)}

    async def test_an_empty_calendar_is_empty(self, google, tz):
        assert await google.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date()) == set()


class TestWriting:
    async def test_insert_returns_the_google_event_id(self, google, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        assert await google.book(a_booking(start)) == "google-event-123"

    async def test_the_event_body_carries_what_the_van_needs(
        self, google, events, next_working_day, tz
    ):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=10), tzinfo=tz
        )
        await google.book(
            a_booking(start, notes="Garage, left side", job_type=JobType.PANEL_UPGRADE)
        )

        body = events.insert_calls[0]["body"]
        assert events.insert_calls[0]["calendarId"] == CALENDAR_ID
        assert "panel upgrade" in body["summary"]
        assert "Dana Reyes" in body["summary"]
        assert body["location"] == "1420 Bayshore Boulevard, Tampa, FL 33606"
        assert "8135550142" in body["description"]
        assert "Garage, left side" in body["description"]

    async def test_the_window_is_two_hours_in_the_shop_timezone(
        self, google, events, next_working_day, tz
    ):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=12), tzinfo=tz
        )
        await google.book(a_booking(start))

        body = events.insert_calls[0]["body"]
        assert body["start"]["dateTime"] == start.isoformat()
        assert body["end"]["dateTime"] == (start + SLOT_DURATION).isoformat()
        assert body["start"]["timeZone"] == "America/New_York"
        assert body["end"]["timeZone"] == "America/New_York"

    async def test_empty_optional_details_are_omitted_not_blank(
        self, google, events, next_working_day, tz
    ):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        await google.book(a_booking(start, notes="", call_sid=""))
        description = events.insert_calls[0]["body"]["description"]
        assert "Notes:" not in description
        assert "Call SID:" not in description


class TestSharedRules:
    """Both backends inherit their validation from CalendarClient."""

    async def test_a_taken_window_is_refused(self, google, events, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        events.items = [timed_event(start.isoformat())]
        with pytest.raises(SlotUnavailable):
            await google.book(a_booking(start))
        assert events.insert_calls == [], "must not write after refusing"

    async def test_a_sunday_is_refused(self, google, events, tz):
        with pytest.raises(SlotUnavailable, match="Sunday"):
            await google.book(a_booking(datetime(2027, 1, 3, 8, tzinfo=tz)))
        assert events.insert_calls == []

    async def test_a_non_window_hour_is_refused(self, google, events, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=15), tzinfo=tz
        )
        with pytest.raises(SlotUnavailable):
            await google.book(a_booking(start))
        assert events.insert_calls == []

    async def test_the_past_is_refused(self, google, events, tz):
        past = (datetime.now(tz=tz) - timedelta(days=7)).replace(
            hour=8, minute=0, second=0, microsecond=0
        )
        if past.weekday() == 6:
            past -= timedelta(days=1)
        with pytest.raises(SlotUnavailable, match="past"):
            await google.book(a_booking(past))
        assert events.insert_calls == []


class TestFailureHandling:
    async def test_a_read_failure_raises_rather_than_claiming_free(self, tz):
        # Treating an API error as "nothing is booked" would hand a caller a
        # window that is already taken. Refusing to answer is the safer
        # failure: the agent apologises instead of double-booking.
        events = FakeEvents(list_raises=RuntimeError("503 backend error"))
        client = GoogleCalendarClient(
            service_account_file="x.json",
            calendar_id=CALENDAR_ID,
            timezone="America/New_York",
            service=FakeService(events),
        )
        with pytest.raises(CalendarError, match="Could not read the calendar"):
            await client.booked_starts(datetime(2027, 1, 4, tzinfo=tz).date())

    async def test_a_write_failure_is_wrapped(self, next_working_day, tz):
        events = FakeEvents(insert_raises=RuntimeError("403 forbidden"))
        client = GoogleCalendarClient(
            service_account_file="x.json",
            calendar_id=CALENDAR_ID,
            timezone="America/New_York",
            service=FakeService(events),
        )
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        with pytest.raises(CalendarError, match="Could not create the event"):
            await client.book(a_booking(start))


class TestBackendSelection:
    def test_local_json_is_the_default(self, settings):
        from app.calendar_client import LocalJsonCalendar, build_calendar

        assert isinstance(build_calendar(settings), LocalJsonCalendar)

    def test_google_activates_only_when_both_keys_are_set(self, settings):
        import dataclasses

        from app.calendar_client import LocalJsonCalendar, build_calendar

        # One key alone is a half-configured setup, not a Google setup.
        only_file = dataclasses.replace(settings, google_service_account_file="sa.json")
        only_id = dataclasses.replace(settings, google_calendar_id=CALENDAR_ID)
        assert isinstance(build_calendar(only_file), LocalJsonCalendar)
        assert isinstance(build_calendar(only_id), LocalJsonCalendar)

    def test_both_keys_select_google(self, settings):
        import dataclasses

        from app.calendar_client import build_calendar

        configured = dataclasses.replace(
            settings,
            google_service_account_file="sa.json",
            google_calendar_id=CALENDAR_ID,
        )
        client = build_calendar(configured)
        assert isinstance(client, GoogleCalendarClient)
        assert client.calendar_id == CALENDAR_ID
        # Credentials are not read until the first request, so constructing
        # the client with a path that does not exist must not blow up.
        assert client._service is None
