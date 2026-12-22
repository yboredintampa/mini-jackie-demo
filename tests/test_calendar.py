"""Slot generation and the rules that stop a van being sent twice.

The interesting cases are the refusals. Anyone can test that a free slot
books; what matters on a live call is that a taken slot, a Sunday, a 3pm
start and a window that has already passed all come back as a clean error
the model can recover from.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from app.calendar_client import (
    SLOT_DURATION,
    SLOT_START_HOURS,
    Booking,
    CalendarError,
    LocalJsonCalendar,
    SlotUnavailable,
    candidate_slots,
    spoken_window,
)
from app.scoping import JobType


def a_booking(start: datetime, **overrides) -> Booking:
    fields = {
        "start": start,
        "end": start + SLOT_DURATION,
        "caller_name": "Dana Reyes",
        "phone": "8135550142",
        "address": "1420 Bayshore Boulevard, Tampa, FL 33606",
        "job_type": JobType.EV_CHARGER,
        "notes": "",
        "call_sid": "CAtest",
    }
    fields.update(overrides)
    return Booking(**fields)


class TestSlotGeneration:
    def test_a_weekday_offers_every_window(self, tz):
        monday = datetime(2027, 1, 4, tzinfo=tz).date()
        slots = candidate_slots(monday, tz)
        assert [s.hour for s in slots] == list(SLOT_START_HOURS)

    def test_saturday_is_a_working_day(self, tz):
        saturday = datetime(2027, 1, 9, tzinfo=tz).date()
        assert len(candidate_slots(saturday, tz)) == len(SLOT_START_HOURS)

    def test_sunday_offers_nothing(self, tz):
        sunday = datetime(2027, 1, 3, tzinfo=tz).date()
        assert candidate_slots(sunday, tz) == []

    def test_slots_carry_the_shop_timezone(self, tz):
        monday = datetime(2027, 1, 4, tzinfo=tz).date()
        for slot in candidate_slots(monday, tz):
            assert slot.tzinfo is tz

    def test_windows_do_not_overlap(self, tz):
        monday = datetime(2027, 1, 4, tzinfo=tz).date()
        slots = candidate_slots(monday, tz)
        for earlier, later in zip(slots, slots[1:]):
            assert earlier + SLOT_DURATION <= later


class TestSpokenWindow:
    def test_reads_as_a_person_would_say_it(self, tz):
        said = spoken_window(datetime(2027, 1, 4, 10, tzinfo=tz))
        assert said == "Monday, January fourth, between ten in the morning and noon"

    @pytest.mark.parametrize("hour", SLOT_START_HOURS)
    def test_every_window_has_a_phrase(self, tz, hour):
        said = spoken_window(datetime(2027, 1, 4, hour, tzinfo=tz))
        assert "between" in said
        # Digits invite the TTS to read "ten hundred hours".
        assert not any(c.isdigit() for c in said)

    def test_ordinals_are_spelled_out(self, tz):
        said = spoken_window(datetime(2027, 1, 22, 8, tzinfo=tz))
        assert "twenty second" in said


class TestBooking:
    async def test_a_free_window_books(self, calendar, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        booking_id = await calendar.book(a_booking(start))
        assert booking_id
        assert start in await calendar.booked_starts(next_working_day)

    async def test_end_time_is_recomputed_not_trusted(self, calendar, next_working_day, tz):
        # The caller of book() passes a placeholder end; the calendar owns
        # the duration, so a wrong end must not be persisted.
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        await calendar.book(a_booking(start, end=start + timedelta(days=3)))
        stored = calendar._load()[0]
        assert stored.end == start + SLOT_DURATION

    async def test_booked_window_is_gone_from_availability(
        self, calendar, next_working_day, tz
    ):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8), tzinfo=tz
        )
        before = await calendar.available_slots(next_working_day)
        await calendar.book(a_booking(start))
        after = await calendar.available_slots(next_working_day)
        assert start in before
        assert start not in after
        assert len(after) == len(before) - 1


class TestDoubleBooking:
    async def test_the_same_window_is_refused(self, calendar, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=10), tzinfo=tz
        )
        await calendar.book(a_booking(start))
        with pytest.raises(SlotUnavailable):
            await calendar.book(a_booking(start, caller_name="Someone Else"))

    async def test_the_refusal_leaves_exactly_one_booking(
        self, calendar, next_working_day, tz
    ):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=10), tzinfo=tz
        )
        await calendar.book(a_booking(start))
        with pytest.raises(SlotUnavailable):
            await calendar.book(a_booking(start, caller_name="Someone Else"))
        assert len(calendar._load()) == 1
        assert calendar._load()[0].caller_name == "Dana Reyes"

    async def test_create_refuses_a_collision_even_bypassing_book(
        self, calendar, next_working_day, tz
    ):
        # book() checks, then create() checks again under the same read it
        # writes from. The second check is what this covers.
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=12), tzinfo=tz
        )
        await calendar.create(a_booking(start))
        with pytest.raises(SlotUnavailable):
            await calendar.create(a_booking(start))


class TestRefusals:
    async def test_sunday_is_refused(self, calendar, tz):
        sunday = datetime(2027, 1, 3, 8, tzinfo=tz)
        with pytest.raises(SlotUnavailable, match="Sunday"):
            await calendar.book(a_booking(sunday))

    async def test_a_non_window_hour_is_refused(self, calendar, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=15), tzinfo=tz
        )
        with pytest.raises(SlotUnavailable):
            await calendar.book(a_booking(start))

    async def test_a_window_with_minutes_is_refused(self, calendar, next_working_day, tz):
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=8, minute=30), tzinfo=tz
        )
        with pytest.raises(SlotUnavailable):
            await calendar.book(a_booking(start))

    async def test_the_past_is_refused(self, calendar, tz):
        past = datetime.now(tz=tz) - timedelta(days=7)
        past = past.replace(hour=8, minute=0, second=0, microsecond=0)
        if past.weekday() == 6:
            past -= timedelta(days=1)
        with pytest.raises(SlotUnavailable, match="past"):
            await calendar.book(a_booking(past))

    async def test_a_naive_datetime_is_refused_not_guessed(self, calendar, next_working_day):
        # Guessing the timezone here sends the van at the wrong hour and
        # nobody notices until it is at the door.
        naive = datetime.combine(next_working_day, datetime.min.time().replace(hour=8))
        with pytest.raises(CalendarError, match="timezone"):
            await calendar.book(a_booking(naive))

    async def test_availability_drops_windows_already_underway(self, calendar, tz):
        # Offering a window that started an hour ago is worse than offering
        # nothing, so today's past windows must not appear.
        today = datetime.now(tz=tz)
        slots = await calendar.available_slots(today.date())
        assert all(s > today for s in slots)


class TestPersistence:
    async def test_a_booking_survives_a_new_client(self, tmp_path, next_working_day, tz):
        path = tmp_path / "bookings.json"
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=14), tzinfo=tz
        )
        await LocalJsonCalendar(path=path, timezone=tz.key).book(a_booking(start))

        reopened = LocalJsonCalendar(path=path, timezone=tz.key)
        assert start in await reopened.booked_starts(next_working_day)

    async def test_round_trip_preserves_the_dispatch_details(
        self, tmp_path, next_working_day, tz
    ):
        path = tmp_path / "bookings.json"
        start = datetime.combine(
            next_working_day, datetime.min.time().replace(hour=14), tzinfo=tz
        )
        await LocalJsonCalendar(path=path, timezone=tz.key).book(
            a_booking(start, notes="Garage, left side", job_type=JobType.PANEL_UPGRADE)
        )
        stored = LocalJsonCalendar(path=path, timezone=tz.key)._load()[0]
        assert stored.caller_name == "Dana Reyes"
        assert stored.address.startswith("1420 Bayshore")
        assert stored.job_type is JobType.PANEL_UPGRADE
        assert stored.notes == "Garage, left side"

    async def test_a_corrupt_file_does_not_take_the_phone_line_down(
        self, tmp_path, next_working_day
    ):
        path = tmp_path / "bookings.json"
        path.write_text("{ this is not json", encoding="utf-8")
        calendar = LocalJsonCalendar(path=path, timezone="America/New_York")
        # Reads degrade to "nothing booked" rather than raising mid-call.
        assert await calendar.booked_starts(next_working_day) == set()

    async def test_a_missing_file_is_simply_empty(self, tmp_path, next_working_day):
        calendar = LocalJsonCalendar(
            path=tmp_path / "nope" / "bookings.json", timezone="America/New_York"
        )
        assert await calendar.booked_starts(next_working_day) == set()


class TestNextAvailable:
    async def test_finds_windows_across_following_days(self, calendar, tz):
        found = await calendar.next_available(datetime.now(tz=tz).date(), limit=2)
        assert len(found) == 2
        assert found[0] < found[1]

    async def test_skips_what_is_already_booked(self, calendar, next_working_day, tz):
        for hour in SLOT_START_HOURS:
            start = datetime.combine(
                next_working_day, datetime.min.time().replace(hour=hour), tzinfo=tz
            )
            await calendar.book(a_booking(start))
        found = await calendar.next_available(next_working_day, limit=2)
        assert all(f.date() != next_working_day for f in found)
