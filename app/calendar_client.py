"""Calendar abstraction with a local-JSON backend.

The agent only ever talks to the ``CalendarClient`` interface, so the storage
behind it is swappable. ``LocalJsonCalendar`` is the default and needs no
cloud setup, which means live phone calls can be tested immediately rather
than waiting on Google Cloud provisioning. ``GoogleCalendarClient`` lands in
Milestone 3 and activates automatically once credentials are configured.

All times are timezone-aware and normalized to the shop's local timezone.
Naive datetimes are rejected rather than guessed at: a silent UTC/Eastern mixup
books someone for the wrong hour, and on a phone call nobody notices until the
van is at the wrong house.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import date as Date
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

from app.scoping import JobType

#: Estimate visits are two-hour arrival windows, not fixed appointments.
SLOT_DURATION = timedelta(hours=2)

#: Local start times for each day's windows. 8-10, 10-12, 12-2, 2-4.
SLOT_START_HOURS = (8, 10, 12, 14)

#: Monday is 0. The shop estimates Monday through Saturday.
WORKING_WEEKDAYS = frozenset({0, 1, 2, 3, 4, 5})


class CalendarError(RuntimeError):
    """A booking could not be made."""


class SlotUnavailable(CalendarError):
    """The requested window is already taken or not a valid window."""


@dataclass(frozen=True)
class Booking:
    """One estimate visit on the calendar."""

    start: datetime
    end: datetime
    caller_name: str
    phone: str
    address: str
    job_type: JobType
    notes: str = ""
    call_sid: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=ZoneInfo("UTC")))

    def to_json(self) -> dict:
        d = asdict(self)
        d["start"] = self.start.isoformat()
        d["end"] = self.end.isoformat()
        d["created_at"] = self.created_at.isoformat()
        d["job_type"] = self.job_type.value
        return d

    @classmethod
    def from_json(cls, d: dict, tz: ZoneInfo) -> "Booking":
        return cls(
            start=datetime.fromisoformat(d["start"]).astimezone(tz),
            end=datetime.fromisoformat(d["end"]).astimezone(tz),
            caller_name=d.get("caller_name", ""),
            phone=d.get("phone", ""),
            address=d.get("address", ""),
            job_type=JobType(d["job_type"]),
            notes=d.get("notes", ""),
            call_sid=d.get("call_sid", ""),
            created_at=datetime.fromisoformat(d["created_at"]),
        )


#: Each window spelled the way a person says it. Written out in words because
#: the TTS reads these verbatim and digits invite it to say "ten hundred hours".
WINDOW_PHRASES: dict[int, str] = {
    8: "eight and ten in the morning",
    10: "ten in the morning and noon",
    12: "noon and two in the afternoon",
    14: "two and four in the afternoon",
}

_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
    7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh",
    12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth",
    20: "twentieth", 21: "twenty first", 22: "twenty second",
    23: "twenty third", 24: "twenty fourth", 25: "twenty fifth",
    26: "twenty sixth", 27: "twenty seventh", 28: "twenty eighth",
    29: "twenty ninth", 30: "thirtieth", 31: "thirty first",
}


def spoken_window(start: datetime) -> str:
    """Render a slot the way a person says it out loud.

    "Monday, December twenty second, between ten in the morning and noon"
    beats reading "2026-12-22T10:00:00-05:00" down the phone.
    """
    phrase = WINDOW_PHRASES.get(start.hour)
    if phrase is None:  # not a standard window; fall back to something sayable
        phrase = f"{start.strftime('%I').lstrip('0')} {start.strftime('%p').lower()}"
    day = _ORDINALS.get(start.day, str(start.day))
    return f"{start.strftime('%A')}, {start.strftime('%B')} {day}, between {phrase}"


def candidate_slots(day: Date, tz: ZoneInfo) -> list[datetime]:
    """Every window the shop could theoretically offer on ``day``."""
    if day.weekday() not in WORKING_WEEKDAYS:
        return []
    return [datetime.combine(day, time(hour=h), tzinfo=tz) for h in SLOT_START_HOURS]


class CalendarClient(ABC):
    """Storage-agnostic calendar the agent books against."""

    def __init__(self, timezone: str = "America/New_York") -> None:
        self.tz = ZoneInfo(timezone)

    def _require_aware(self, dt: datetime) -> datetime:
        if dt.tzinfo is None:
            raise CalendarError(
                f"{dt!r} has no timezone. Times must be explicit about their offset."
            )
        return dt.astimezone(self.tz)

    @abstractmethod
    async def booked_starts(self, day: Date) -> set[datetime]:
        """Start times already taken on ``day``."""

    @abstractmethod
    async def create(self, booking: Booking) -> str:
        """Persist a booking and return its identifier."""

    async def available_slots(self, day: Date) -> list[datetime]:
        """Open windows on ``day``, soonest first.

        Windows that have already begun are dropped: offering a caller a slot
        that started an hour ago is worse than offering nothing.
        """
        taken = await self.booked_starts(day)
        now = datetime.now(tz=self.tz)
        return [s for s in candidate_slots(day, self.tz) if s not in taken and s > now]

    async def next_available(self, start_day: Date, limit: int = 2, search_days: int = 14) -> list[datetime]:
        """The next ``limit`` open windows at or after ``start_day``."""
        found: list[datetime] = []
        for offset in range(search_days):
            day = start_day + timedelta(days=offset)
            found.extend(await self.available_slots(day))
            if len(found) >= limit:
                break
        return found[:limit]

    async def book(self, booking: Booking) -> str:
        """Validate and persist, refusing anything that is not a free window.

        Raises:
            SlotUnavailable: If the window is not a real window or is taken.
        """
        start = self._require_aware(booking.start)

        if start.weekday() not in WORKING_WEEKDAYS:
            raise SlotUnavailable(
                f"{start.strftime('%A')} is outside the shop's estimate days "
                "(Monday through Saturday)."
            )
        if start.hour not in SLOT_START_HOURS or start.minute or start.second:
            valid = ", ".join(f"{h:02d}:00" for h in SLOT_START_HOURS)
            raise SlotUnavailable(
                f"{start.strftime('%H:%M')} is not an estimate window. "
                f"Windows start at: {valid} ({self.tz.key})."
            )
        if start <= datetime.now(tz=self.tz):
            raise SlotUnavailable("That window is in the past.")
        if start in await self.booked_starts(start.date()):
            raise SlotUnavailable("That window is already booked.")

        normalized = Booking(
            start=start,
            end=start + SLOT_DURATION,
            caller_name=booking.caller_name,
            phone=booking.phone,
            address=booking.address,
            job_type=booking.job_type,
            notes=booking.notes,
            call_sid=booking.call_sid,
            created_at=booking.created_at,
        )
        return await self.create(normalized)


class LocalJsonCalendar(CalendarClient):
    """Calendar backed by a JSON file. Default when Google is not configured.

    Writes are atomic (temp file + replace) so an interrupted process cannot
    leave a half-written calendar behind.
    """

    def __init__(self, path: str | Path = "data/bookings.json", timezone: str = "America/New_York") -> None:
        super().__init__(timezone)
        self.path = Path(path)

    def _load(self) -> list[Booking]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            # A corrupt calendar should not take the phone line down.
            return []
        return [Booking.from_json(b, self.tz) for b in raw.get("bookings", [])]

    def _save(self, bookings: Iterable[Booking]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"bookings": [b.to_json() for b in bookings]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    async def booked_starts(self, day: Date) -> set[datetime]:
        return {b.start for b in self._load() if b.start.date() == day}

    async def create(self, booking: Booking) -> str:
        bookings = self._load()
        # Re-check under the same read that we write from. Single-process
        # asyncio means no true race here, but the check belongs with the write.
        if any(b.start == booking.start for b in bookings):
            raise SlotUnavailable("That window is already booked.")
        bookings.append(booking)
        bookings.sort(key=lambda b: b.start)
        self._save(bookings)
        return f"local-{booking.start.strftime('%Y%m%dT%H%M')}"


def build_calendar(settings) -> CalendarClient:
    """Pick a backend: Google when configured, local JSON otherwise.

    Deliberately silent about Google when it is not configured. The local
    calendar is a legitimate default, not a degraded mode: it is what lets a
    live phone call be tested before any cloud setup exists.
    """
    if settings.google_service_account_file and settings.google_calendar_id:
        from app.google_calendar import GoogleCalendarClient  # noqa: PLC0415

        return GoogleCalendarClient(
            service_account_file=settings.google_service_account_file,
            calendar_id=settings.google_calendar_id,
            timezone=settings.timezone,
        )
    return LocalJsonCalendar(path=settings.bookings_file, timezone=settings.timezone)
