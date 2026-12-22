"""The four functions the model can call.

These are the guard rails. The prompt asks the model to behave; these tests
check what happens when it does not — when it books work the shop does not
do, books for a tenant, invents a phone number, or tries to take a window
that is already gone.

One convention worth noting: every tool returns a dict even on failure, and
never raises. A tool that raises strands the model mid-turn with nothing to
say, which on a phone call is silence. The error text is written to be read
by the model, so the assertions check it says something actionable.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from app.call_log import Outcome
from app.scoping import JobType


async def a_free_window(tools, invoke, day) -> str:
    """The ISO start of an open window on ``day``, via the real tool."""
    result = await invoke(tools["check_availability"], date=day.isoformat())
    assert result["ok"], result
    assert result["slots"], "no windows available to test against"
    return result["slots"][0]["start_iso"]


def book_args(start_iso: str, **overrides) -> dict:
    args = {
        "caller_name": "Dana Reyes",
        "phone": "8135550142",
        "address": "1420 Bayshore Boulevard, Tampa, FL 33606",
        "job_type": "ev_charger",
        "start_iso": start_iso,
        "homeowner_confirmed": True,
        "notes": "",
    }
    args.update(overrides)
    return args


class TestCheckAvailability:
    async def test_returns_windows_for_a_working_day(self, tools, invoke, next_working_day):
        result = await invoke(tools["check_availability"], date=next_working_day.isoformat())
        assert result["ok"]
        assert result["exact_day_had_openings"]
        assert len(result["slots"]) > 0

    async def test_each_window_carries_both_machine_and_spoken_form(
        self, tools, invoke, next_working_day
    ):
        # The model needs the ISO string to pass to book_appointment and the
        # spoken form to say out loud. Giving only one forces it to invent
        # the other.
        result = await invoke(tools["check_availability"], date=next_working_day.isoformat())
        for slot in result["slots"]:
            assert slot["start_iso"]
            assert slot["say"]
            assert not any(c.isdigit() for c in slot["say"])

    async def test_an_unreadable_date_fails_with_guidance(self, tools, invoke):
        result = await invoke(tools["check_availability"], date="next tuesday")
        assert result["ok"] is False
        assert "YYYY-MM-DD" in result["error"]

    async def test_a_full_day_falls_back_to_the_next_openings(
        self, tools, invoke, calendar, next_working_day, tz
    ):
        from tests.test_calendar import a_booking
        from app.calendar_client import SLOT_START_HOURS

        for hour in SLOT_START_HOURS:
            start = datetime.combine(
                next_working_day, datetime.min.time().replace(hour=hour), tzinfo=tz
            )
            await calendar.book(a_booking(start))

        result = await invoke(tools["check_availability"], date=next_working_day.isoformat())
        assert result["ok"]
        assert result["exact_day_had_openings"] is False
        assert result["slots"], "should offer later days rather than nothing"
        assert all(
            not s["start_iso"].startswith(next_working_day.isoformat())
            for s in result["slots"]
        )

    async def test_a_sunday_is_not_offered(self, tools, invoke, tz):
        sunday = (datetime.now(tz=tz) + timedelta(days=14)).date()
        while sunday.weekday() != 6:
            sunday += timedelta(days=1)
        result = await invoke(tools["check_availability"], date=sunday.isoformat())
        # Falls through to the next working days rather than offering Sunday.
        assert all(not s["start_iso"].startswith(sunday.isoformat()) for s in result["slots"])


class TestBookingSucceeds:
    async def test_a_complete_in_scope_request_books(
        self, tools, invoke, record, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(tools["book_appointment"], **book_args(start_iso))
        assert result["ok"], result
        assert result["booking_id"]
        assert record.outcome is Outcome.BOOKED

    async def test_the_confirmation_is_spoken_not_printed(
        self, tools, invoke, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(tools["book_appointment"], **book_args(start_iso))
        # The model reads this back down the phone.
        assert "between" in result["confirmed"]
        assert not any(c.isdigit() for c in result["confirmed"])

    async def test_sms_is_suppressed_but_recorded(
        self, tools, invoke, record, next_working_day
    ):
        # ENABLE_SMS_CONFIRMATION is false pending A2P 10DLC registration, so
        # the body must be logged rather than sent.
        #
        # The model is told only the boolean; the full SMS detail goes on the
        # call record instead. Keeping it out of the model's result stops it
        # reading delivery mechanics back to the caller, and the record is
        # where an auditor would look anyway.
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(tools["book_appointment"], **book_args(start_iso))
        assert result["sms_sent"] is False
        assert "sms" not in result

        recorded = next(
            tc for tc in record.tool_calls if tc["name"] == "book_appointment"
        )
        sms = recorded["result"]["sms"]
        assert sms["sent"] is False
        assert "10dlc" in sms["reason"].lower()

    async def test_the_unsent_sms_body_is_recorded_verbatim(
        self, tools, invoke, record, next_working_day
    ):
        # The brief requires the exact body be logged when sending is off, so
        # it can be reviewed before 10DLC registration goes through.
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(tools["book_appointment"], **book_args(start_iso))
        recorded = next(
            tc for tc in record.tool_calls if tc["name"] == "book_appointment"
        )
        body = recorded["result"]["sms"]["body"]
        assert "Bayline Electrical" in body
        assert "Dana" in body
        assert "EV charger installation" in body
        assert "STOP" in body  # opt-out language

    async def test_it_reaches_the_calendar(
        self, tools, invoke, calendar, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(tools["book_appointment"], **book_args(start_iso))
        stored = calendar._load()
        assert len(stored) == 1
        assert stored[0].job_type is JobType.EV_CHARGER
        assert stored[0].call_sid == "CAtest00000000000000000000000001"


class TestBookingRefused:
    async def test_out_of_scope_work_is_refused_at_the_tool(
        self, tools, invoke, calendar, record, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(
            tools["book_appointment"], **book_args(start_iso, job_type="solar")
        )
        assert result["ok"] is False
        # The model is told what to do instead, not just that it failed.
        assert "log_disqualified_lead" in result["error"]
        assert calendar._load() == []
        assert record.outcome is not Outcome.BOOKED

    async def test_a_tenant_cannot_book(self, tools, invoke, calendar, next_working_day):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(
            tools["book_appointment"], **book_args(start_iso, homeowner_confirmed=False)
        )
        assert result["ok"] is False
        assert "homeowner" in result["error"].lower()
        assert calendar._load() == []

    async def test_a_missing_name_is_refused(self, tools, invoke, next_working_day):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(
            tools["book_appointment"], **book_args(start_iso, caller_name="  ")
        )
        assert result["ok"] is False
        assert "caller_name" in result["error"]

    async def test_a_missing_address_is_refused(self, tools, invoke, next_working_day):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(tools["book_appointment"], **book_args(start_iso, address=""))
        assert result["ok"] is False
        assert "address" in result["error"]

    async def test_an_invented_window_is_refused(self, tools, invoke):
        result = await invoke(
            tools["book_appointment"], **book_args("sometime tuesday morning")
        )
        assert result["ok"] is False
        assert "check_availability" in result["error"]

    async def test_a_past_window_is_refused(self, tools, invoke, tz):
        past = (datetime.now(tz=tz) - timedelta(days=3)).replace(
            hour=8, minute=0, second=0, microsecond=0
        )
        result = await invoke(tools["book_appointment"], **book_args(past.isoformat()))
        assert result["ok"] is False

    async def test_double_booking_is_refused_with_live_alternatives(
        self, tools, invoke, calendar, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        first = await invoke(tools["book_appointment"], **book_args(start_iso))
        assert first["ok"]

        second = await invoke(
            tools["book_appointment"], **book_args(start_iso, caller_name="Someone Else")
        )
        assert second["ok"] is False
        # Handing back real alternatives lets the model recover in one turn
        # instead of calling check_availability again.
        assert second["alternatives"]
        assert all("say" in alt for alt in second["alternatives"])
        assert len(calendar._load()) == 1


class TestBookingAfterAnEmergency:
    """A paged hazard stops the booking in code, not only in the prompt.

    The prompt already says never to book a routine window on a hazard call.
    These pin the behaviour when the model ignores it: dispatch is already
    moving, and a van booked for next week against a live hazard is worse
    than no booking at all.
    """

    async def test_booking_is_refused_once_a_hazard_is_paged(
        self, tools, invoke, calendar, record, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(
            tools["flag_safety_emergency"],
            hazard_description="Kitchen outlet sparking",
        )

        result = await invoke(tools["book_appointment"], **book_args(start_iso))

        assert result["ok"] is False
        assert "paged" in result["error"]
        # The real assertion: nothing reached the calendar.
        assert calendar._load() == []
        assert record.outcome is not Outcome.BOOKED

    async def test_the_emergency_outcome_survives_the_attempt(
        self, tools, invoke, record, next_working_day
    ):
        # A refused booking must not downgrade the call away from EMERGENCY,
        # which is what dispatch filters on.
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(
            tools["flag_safety_emergency"], hazard_description="Burning smell at the panel"
        )
        await invoke(tools["book_appointment"], **book_args(start_iso))
        assert record.outcome is Outcome.EMERGENCY

    async def test_an_in_scope_job_does_not_rescue_it(
        self, tools, invoke, calendar, next_working_day
    ):
        # Every other check passes here. Only the paged hazard refuses it,
        # which is the hole this closes.
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(tools["flag_safety_emergency"], hazard_description="Arcing breaker")
        result = await invoke(
            tools["book_appointment"], **book_args(start_iso, job_type="panel_upgrade")
        )
        assert result["ok"] is False
        assert calendar._load() == []


class TestBookingAfterADecline:
    """A declined job must NOT block a later in-scope booking.

    The tempting symmetry - refuse here too - loses a caller Bayline wants:
    "can you do solar?" no, "what about my panel?" is real in-scope work, and
    the agent offers to help with anything else. These pin that the mixed
    call still books, and that the electrician is told about the decline.
    """

    async def test_an_in_scope_job_still_books_after_a_decline(
        self, tools, invoke, calendar, record, next_working_day
    ):
        await invoke(
            tools["log_disqualified_lead"],
            requested_service="rooftop solar installation",
            reason="solar",
        )
        start_iso = await a_free_window(tools, invoke, next_working_day)

        result = await invoke(
            tools["book_appointment"], **book_args(start_iso, job_type="panel_upgrade")
        )

        assert result["ok"], result
        assert len(calendar._load()) == 1
        assert record.outcome is Outcome.BOOKED

    async def test_the_decline_is_flagged_on_the_work_order(
        self, tools, invoke, calendar, next_working_day
    ):
        # The electrician should hear it from the work order, not discover it
        # on the driveway.
        await invoke(
            tools["log_disqualified_lead"],
            requested_service="rooftop solar",
            reason="solar",
        )
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(
            tools["book_appointment"],
            **book_args(start_iso, job_type="panel_upgrade", notes="Panel is in the garage"),
        )

        notes = calendar._load()[0].notes
        assert "solar" in notes
        assert "Panel is in the garage" in notes

    async def test_the_declined_service_itself_is_still_unbookable(
        self, tools, invoke, calendar, next_working_day
    ):
        # Scope validation already covers this; the decline changes nothing.
        await invoke(
            tools["log_disqualified_lead"], requested_service="solar", reason="solar"
        )
        start_iso = await a_free_window(tools, invoke, next_working_day)
        result = await invoke(
            tools["book_appointment"], **book_args(start_iso, job_type="solar")
        )
        assert result["ok"] is False
        assert calendar._load() == []


class TestPhoneNumberHandling:
    """Models fill a required phone field with something plausible."""

    async def test_an_invented_short_number_falls_back_to_caller_id(
        self, tools, invoke, calendar, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(tools["book_appointment"], **book_args(start_iso, phone="555-0142"))
        assert calendar._load()[0].phone == "+18135550142"

    async def test_an_empty_number_falls_back_to_caller_id(
        self, tools, invoke, calendar, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(tools["book_appointment"], **book_args(start_iso, phone=""))
        assert calendar._load()[0].phone == "+18135550142"

    async def test_a_real_number_the_caller_gave_is_kept(
        self, tools, invoke, calendar, next_working_day
    ):
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(
            tools["book_appointment"], **book_args(start_iso, phone="(813) 555-0199")
        )
        assert calendar._load()[0].phone == "8135550199"

    def test_eleven_digits_with_country_code_is_plausible(self, ctx):
        assert ctx.phone_or_caller_id("18135550199") == "18135550199"


class TestDisqualifiedLead:
    async def test_it_records_the_reason_and_the_outcome(self, tools, invoke, record):
        result = await invoke(
            tools["log_disqualified_lead"],
            caller_name="Chris Webb",
            phone="",
            requested_service="solar panels on my roof",
            reason="solar",
        )
        assert result["ok"] and result["logged"]
        assert result["reason"] == "solar"
        assert result["known_reason"] is True
        assert record.outcome is Outcome.DISQUALIFIED

    async def test_the_instruction_does_not_force_a_repeat(self, tools, invoke):
        # An unconditional "tell the caller" made the agent decline twice in
        # one breath, having already declined while calling the tool.
        result = await invoke(
            tools["log_disqualified_lead"],
            caller_name="Chris Webb",
            phone="",
            requested_service="solar",
            reason="solar",
        )
        assert "already said it" in result["instruction"]
        assert "no appointment" in result["instruction"].lower()

    async def test_an_unlisted_reason_is_still_logged(self, tools, invoke, record):
        # Better a lead logged under an odd reason than not logged at all.
        result = await invoke(
            tools["log_disqualified_lead"],
            caller_name="",
            phone="",
            requested_service="pool heater",
            reason="pool equipment",
        )
        assert result["ok"] and result["logged"]
        assert result["known_reason"] is False
        assert record.outcome is Outcome.DISQUALIFIED

    async def test_the_same_reason_is_logged_once(self, tools, invoke, record):
        # A real call logged one solar enquiry twice, because the caller
        # pushed back and the docstring tells the model to log every decline.
        # The instruction stays; the duplicate is dropped here.
        for _ in range(3):
            result = await invoke(
                tools["log_disqualified_lead"],
                caller_name="Chris Webb",
                phone="",
                requested_service="solar panels on my roof",
                reason="solar",
            )
            assert result["ok"] and result["logged"]

        entries = [
            t for t in record.tool_calls if t["name"] == "log_disqualified_lead"
        ]
        assert len(entries) == 1
        assert record.outcome is Outcome.DISQUALIFIED

    async def test_the_repeat_reports_that_it_added_nothing(self, tools, invoke):
        args = dict(
            caller_name="Chris Webb",
            phone="",
            requested_service="solar",
            reason="solar",
        )
        first = await invoke(tools["log_disqualified_lead"], **args)
        second = await invoke(tools["log_disqualified_lead"], **args)
        assert first["logged_now"] is True
        assert second["logged_now"] is False
        # Still truthfully logged, so the model is not told to try again.
        assert second["logged"] is True
        assert "already logged" in second["instruction"].lower()

    async def test_the_dedupe_ignores_case_and_padding(self, tools, invoke, record):
        for reason in ("solar", "Solar", "  SOLAR  "):
            await invoke(
                tools["log_disqualified_lead"],
                caller_name="",
                phone="",
                requested_service="solar",
                reason=reason,
            )
        entries = [
            t for t in record.tool_calls if t["name"] == "log_disqualified_lead"
        ]
        assert len(entries) == 1

    async def test_a_different_reason_is_a_different_lead(self, tools, invoke, record):
        # Keyed on the reason, not on "has this fired": a caller who asks
        # about solar and then HVAC has given two distinct leads.
        await invoke(
            tools["log_disqualified_lead"],
            caller_name="Chris Webb",
            phone="",
            requested_service="solar panels",
            reason="solar",
        )
        await invoke(
            tools["log_disqualified_lead"],
            caller_name="Chris Webb",
            phone="",
            requested_service="a new air conditioner",
            reason="hvac",
        )
        entries = [
            t for t in record.tool_calls if t["name"] == "log_disqualified_lead"
        ]
        assert len(entries) == 2
        assert [e["arguments"]["reason"] for e in entries] == ["solar", "hvac"]

    async def test_nothing_is_booked(self, tools, invoke, calendar):
        await invoke(
            tools["log_disqualified_lead"],
            caller_name="Chris Webb",
            phone="",
            requested_service="solar",
            reason="solar",
        )
        assert calendar._load() == []


class TestSafetyTriage:
    """Escalation must not wait on the interview.

    A real call exposed this: a caller described a sparking outlet, the agent
    asked for their name, and the caller hung up. The record showed
    outcome=incomplete and zero tool calls - nobody was paged, and the
    business never learned there had been an emergency at all.
    """

    async def test_a_bare_hazard_pages_immediately(self, tools, invoke, record):
        # This is the hang-up case. hazard_description is the only required
        # argument, so the page can go out before anything is asked.
        result = await invoke(
            tools["flag_safety_emergency"],
            hazard_description="outlet sparking, smells like burning plastic",
        )
        assert result["ok"] and result["escalated"]
        assert result["paged_now"] is True
        assert record.outcome is Outcome.EMERGENCY

    async def test_the_page_carries_a_reachable_number_without_asking(
        self, tools, invoke
    ):
        # Caller ID is the point: an immediate page is useless if the
        # electrician has no way to call back.
        result = await invoke(
            tools["flag_safety_emergency"], hazard_description="arcing at the panel"
        )
        assert result["callback_number"] == "+18135550142"

    async def test_it_asks_for_what_is_still_missing(self, tools, invoke):
        result = await invoke(
            tools["flag_safety_emergency"], hazard_description="smoke from the panel"
        )
        assert result["still_missing"] == ["caller_name", "address"]
        assert "name and address" in result["instruction"]
        assert "call this again" in result["instruction"]

    async def test_a_second_call_enriches_without_paging_twice(
        self, tools, invoke, record
    ):
        await invoke(
            tools["flag_safety_emergency"], hazard_description="sparking outlet"
        )
        second = await invoke(
            tools["flag_safety_emergency"],
            hazard_description="sparking outlet",
            caller_name="Chris Delgado",
            address="77 Spark Lane, Tampa, FL",
        )
        assert second["paged_now"] is False
        assert second["still_missing"] == []
        # The caller has already been told they are paged; saying it twice
        # sounds like the first page did not take.
        assert "not tell the caller they have been paged again" in second["instruction"]
        # Both calls are on the record, so the enrichment is auditable.
        pages = [t for t in record.tool_calls if t["name"] == "flag_safety_emergency"]
        assert len(pages) == 2
        assert pages[1]["arguments"]["address"] == "77 Spark Lane, Tampa, FL"

    async def test_a_complete_first_call_asks_for_nothing_more(self, tools, invoke):
        result = await invoke(
            tools["flag_safety_emergency"],
            hazard_description="outlet sparking",
            caller_name="Chris Delgado",
            phone="8135550148",
            address="77 Spark Lane, Tampa, FL",
        )
        assert result["paged_now"] is True
        assert result["still_missing"] == []
        assert "everything the electrician needs" in result["instruction"]

    async def test_a_supplied_number_beats_caller_id(self, tools, invoke):
        result = await invoke(
            tools["flag_safety_emergency"],
            hazard_description="arcing",
            phone="(813) 555-0148",
        )
        assert result["callback_number"] == "8135550148"

    async def test_the_instruction_covers_emergency_services_and_the_breaker(
        self, tools, invoke
    ):
        result = await invoke(
            tools["flag_safety_emergency"], hazard_description="arcing at the panel"
        )
        instruction = result["instruction"].lower()
        # Spelled out, not "911": the model reads this and speaks it.
        assert "nine one one" in instruction
        assert "911" not in instruction
        assert "breaker" in instruction
        assert "safely" in instruction
        assert "not book" in instruction

    async def test_no_slot_is_taken(self, tools, invoke, calendar):
        await invoke(
            tools["flag_safety_emergency"], hazard_description="smoke from the panel"
        )
        assert calendar._load() == []

    async def test_emergency_outranks_a_later_outcome(
        self, tools, invoke, record, next_working_day
    ):
        # If triage fired, the call is an emergency even if the model goes on
        # to book something afterwards. The outcome must not be downgraded.
        await invoke(
            tools["flag_safety_emergency"], hazard_description="sparking outlet"
        )
        start_iso = await a_free_window(tools, invoke, next_working_day)
        await invoke(tools["book_appointment"], **book_args(start_iso))
        assert record.outcome is Outcome.EMERGENCY


class TestToolsNeverRaise:
    """A raising tool strands the model mid-turn, which is dead air."""

    async def test_garbage_arguments_come_back_as_errors(self, tools, invoke):
        for kwargs in (
            book_args("", job_type="", caller_name="", address=""),
            book_args("not-a-date", job_type="nonsense"),
        ):
            result = await invoke(tools["book_appointment"], **kwargs)
            assert result["ok"] is False
            assert result["error"]
