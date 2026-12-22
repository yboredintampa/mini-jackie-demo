"""The four functions the LLM may call.

Design notes worth defending:

* Every tool returns a dict, including on failure. Raising inside a tool
  strands the model mid-turn with nothing to say; returning
  ``{"ok": False, "error": ...}`` lets it recover out loud ("that slot just
  went, how about Thursday?"). The error strings are therefore written to be
  spoken from, not just logged.

* ``book_appointment`` re-validates everything the prompt already asked for:
  job scope, homeowner authority, and slot availability. The prompt is
  guidance; this is the guarantee. A model that hallucinates a solar install
  at 3am still cannot get it onto the calendar.

* Tools are built per call by ``build_tools`` so they close over that call's
  calendar, record and caller ID. Nothing is global, which is also what makes
  them straightforward to test.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date as Date
from datetime import datetime
from typing import Any, Callable
from zoneinfo import ZoneInfo

from loguru import logger
from pipecat.services.llm_service import FunctionCallParams

from app.calendar_client import (
    Booking,
    CalendarClient,
    CalendarError,
    spoken_window,
)
from app.call_log import CallRecord, Outcome
from app.config import Settings
from app.scoping import OUT_OF_SCOPE, SERVICE_MENU, ScopeError, parse_job_type
from app.sms import confirmation_body, send_confirmation


@dataclass
class CallContext:
    """Everything the tools need to act on behalf of one call."""

    settings: Settings
    calendar: CalendarClient
    record: CallRecord
    caller_number: str = ""

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.settings.timezone)

    def phone_or_caller_id(self, supplied: str | None) -> str:
        """Use the number the caller gave, else their caller ID.

        Models will happily fill a required phone field with something
        plausible-looking ("555-0142") when the caller never said a number.
        A number too short to dial is treated as absent, because a wrong
        callback number is worse than none: it looks right and fails silently.
        """
        digits = "".join(c for c in (supplied or "") if c.isdigit())
        # 10 digits for a US number, 11 with the country code.
        if len(digits) in (10, 11):
            return digits
        if digits and self.caller_number:
            logger.warning(
                f"Call {self.record.call_sid}: discarding implausible phone "
                f"{supplied!r} in favour of caller ID"
            )
        return self.caller_number or digits


def _parse_day(value: str, tz: ZoneInfo) -> Date:
    """Accept YYYY-MM-DD, and tolerate a full ISO timestamp."""
    text = (value or "").strip()
    if not text:
        return datetime.now(tz=tz).date()
    try:
        return Date.fromisoformat(text[:10])
    except ValueError as exc:
        raise ValueError(
            f"{value!r} is not a date I can read. Use YYYY-MM-DD."
        ) from exc


def build_tools(ctx: CallContext) -> list[Callable[..., Any]]:
    """Create this call's tool functions.

    Pipecat derives each tool's JSON schema from the signature and the
    Google-style docstring, so the docstrings below are the API contract the
    model sees. They are written for the model, not for us.
    """

    # --- state for this one call -----------------------------------------
    # build_tools runs once per call, so these closure variables are the
    # call's memory. They exist so one tool can refuse based on what another
    # tool already did: the prompt tells the model not to book after an
    # emergency or a declined job, and these let book_appointment enforce it
    # whatever the model decides to do.

    #: Whether this call has already paged the on-call electrician.
    paged: list[bool] = []

    #: Reasons already recorded on this call, so the same declined job is not
    #: logged twice.
    logged_reasons: set[str] = set()

    async def check_availability(params: FunctionCallParams, date: str):
        """Look up open two-hour estimate windows.

        Call this before offering any appointment time. Never invent or guess
        availability. If the requested day is full, this returns the next open
        windows instead so you can offer those.

        Args:
            date: The day the caller asked about, as YYYY-MM-DD in Eastern Time.
        """
        try:
            day = _parse_day(date, ctx.tz)
        except ValueError as exc:
            ctx.record.add_tool_call("check_availability", {"date": date}, error=str(exc))
            await params.result_callback({"ok": False, "error": str(exc)})
            return

        slots = await ctx.calendar.available_slots(day)
        fallback = False
        if not slots:
            slots = await ctx.calendar.next_available(day, limit=2)
            fallback = True

        result = {
            "ok": True,
            "requested_date": day.isoformat(),
            "exact_day_had_openings": not fallback,
            # Give the model both: the ISO string it must echo back to
            # book_appointment, and the phrasing it should say out loud.
            "slots": [
                {"start_iso": s.isoformat(), "say": spoken_window(s)} for s in slots[:4]
            ],
        }
        if not slots:
            result["note"] = "Nothing open in the next two weeks. Offer a callback."

        ctx.record.add_tool_call("check_availability", {"date": date}, result=result)
        await params.result_callback(result)

    async def book_appointment(
        params: FunctionCallParams,
        job_type: str = "",
        start_iso: str = "",
        caller_name: str = "",
        phone: str = "",
        address: str = "",
        homeowner_confirmed: bool = False,
        notes: str = "",
    ):
        """Book the estimate. Only call this once every detail is confirmed.

        Requires that the caller is the homeowner or an authorized
        decision-maker, that the work is something Bayline performs, and that
        start_iso is a window returned by check_availability.

        Args:
            caller_name: The caller's full name as they gave it.
            phone: Their callback number, digits only.
            address: The full service address including ZIP code.
            job_type: One of panel_upgrade, ev_charger, generator, general_service.
            start_iso: Window start, copied exactly from check_availability.
            homeowner_confirmed: True only if they said they own the home or can
                authorize the work. Never assume this.
            notes: Anything the electrician should know before arriving.
        """
        # Every argument has a default, which looks odd for a tool that needs
        # all of them. The reason: a model that omits one would otherwise
        # raise TypeError inside the handler, and Pipecat turns that into a
        # generic "error executing function call" that tells the model
        # nothing. It happened for real on log_disqualified_lead, where the
        # model dropped caller_name and the lead silently went unlogged.
        # Defaulting routes every omission into the validation below, which
        # names exactly what is missing. homeowner_confirmed defaults to
        # False, so an omission refuses the booking rather than assuming
        # authority.
        arguments = {
            "caller_name": caller_name,
            "phone": phone,
            "address": address,
            "job_type": job_type,
            "start_iso": start_iso,
            "homeowner_confirmed": homeowner_confirmed,
            "notes": notes,
        }

        def fail(message: str, **extra: Any) -> dict:
            result = {"ok": False, "error": message, **extra}
            ctx.record.add_tool_call("book_appointment", arguments, error=message)
            return result

        # --- what already happened on this call ---------------------------
        # The prompt says not to book a routine window once a hazard has been
        # paged or a job has been declined. That was the only thing stopping
        # it, and a prompt is a request, not a guarantee: a model that loses
        # the thread on a long call can still arrive here with a job_type
        # that passes every check below, and write a real calendar row.
        #
        # These two refusals are the difference between behaviour that is
        # asked for and behaviour that is enforced. An emergency is checked
        # first because it outranks every other reason to refuse: dispatch is
        # already moving, and a van booked for next Tuesday against a live
        # hazard is worse than no booking at all.
        if paged:
            await params.result_callback(
                fail(
                    "Not booked: the on-call electrician has already been paged "
                    "for a hazard on this call. This is an emergency dispatch, "
                    "not an estimate. Do not offer or book an appointment."
                )
            )
            return

        # A declined lead deliberately does NOT block the booking. The obvious
        # reading of "no appointment, no estimate" is to refuse here too, but
        # that breaks a call Bayline wants: "can you do solar?" - no - "fine,
        # what about my panel?" is a real customer for real in-scope work, and
        # the agent itself offers to help with anything else. Refusing would
        # have it promise help it cannot deliver. Booking the declined service
        # is already impossible: parse_job_type below rejects it on scope. So
        # the residual risk is only a declined job relabelled as an in-scope
        # one, which no signature check can detect - it is flagged for a human
        # further down instead of blocked here.

        # --- scope ------------------------------------------------------
        try:
            parsed_job = parse_job_type(job_type)
        except ScopeError as exc:
            await params.result_callback(
                fail(
                    f"{exc} Do not book this. Use log_disqualified_lead instead.",
                    service_menu=SERVICE_MENU,
                )
            )
            return

        # --- authority --------------------------------------------------
        if not homeowner_confirmed:
            await params.result_callback(
                fail(
                    "Not booked: the caller has not confirmed they are the homeowner "
                    "or an authorized decision-maker. Ask them before booking."
                )
            )
            return

        # --- the details we cannot dispatch a van without -----------------
        missing = [
            name
            for name, value in (("caller_name", caller_name), ("address", address))
            if not (value or "").strip()
        ]
        if missing:
            await params.result_callback(
                fail(f"Not booked: still missing {', '.join(missing)}. Ask for it.")
            )
            return

        # --- the slot -----------------------------------------------------
        try:
            start = datetime.fromisoformat(start_iso)
        except (ValueError, TypeError):
            await params.result_callback(
                fail(
                    f"{start_iso!r} is not a valid time. Call check_availability "
                    "and copy a start_iso from its reply."
                )
            )
            return
        if start.tzinfo is None:
            start = start.replace(tzinfo=ctx.tz)

        # Mixed call: something was declined earlier and this booking went
        # ahead anyway. That is legitimate, but the electrician should hear it
        # from the work order rather than discover it on the driveway, and it
        # is the one place a declined job relabelled as in-scope would show up.
        booking_notes = (notes or "").strip()
        if logged_reasons:
            declined = ", ".join(sorted(logged_reasons))
            flag = f"[Also asked about declined work on this call: {declined}]"
            booking_notes = f"{flag} {booking_notes}".strip()

        booking = Booking(
            start=start,
            end=start,  # recomputed by CalendarClient.book
            caller_name=caller_name.strip(),
            phone=ctx.phone_or_caller_id(phone),
            address=address.strip(),
            job_type=parsed_job,
            notes=booking_notes,
            call_sid=ctx.record.call_sid,
        )

        try:
            booking_id = await ctx.calendar.book(booking)
        except CalendarError as exc:
            # Hand back live alternatives so the model can recover in one turn.
            alternatives = await ctx.calendar.next_available(start.date(), limit=2)
            await params.result_callback(
                fail(
                    str(exc),
                    alternatives=[
                        {"start_iso": s.isoformat(), "say": spoken_window(s)}
                        for s in alternatives
                    ],
                )
            )
            return

        normalized_start = start.astimezone(ctx.tz)
        sms = await send_confirmation(
            ctx.settings,
            to_number=booking.phone,
            body=confirmation_body(
                ctx.settings, booking.caller_name, normalized_start, booking.address, parsed_job
            ),
        )

        result = {
            "ok": True,
            "booking_id": booking_id,
            "confirmed": spoken_window(normalized_start),
            "job_type": parsed_job.value,
            "sms_sent": sms["sent"],
        }
        ctx.record.add_tool_call("book_appointment", arguments, result={**result, "sms": sms})
        ctx.record.set_outcome(Outcome.BOOKED)
        logger.info(
            f"Call {ctx.record.call_sid}: BOOKED {parsed_job.value} "
            f"{normalized_start.isoformat()} for {booking.caller_name}"
        )
        await params.result_callback(result)

    async def log_disqualified_lead(
        params: FunctionCallParams,
        requested_service: str,
        reason: str,
        caller_name: str = "",
        phone: str = "",
    ):
        """Record a caller whose request is outside what Bayline does.

        You must call this, not just decline in words, whenever the caller
        wants solar panels, commercial or industrial high-voltage work,
        appliance repair, or HVAC. Call it before replying, and do not offer
        an appointment. An unlogged decline is a lost lead.

        Args:
            requested_service: What they actually asked for, in their words.
            reason: Why it is out of scope. Use one of solar, commercial,
                appliance_repair, hvac, or a short phrase if none fit.
            caller_name: Their name, if they gave one. Often they have not.
            phone: Their callback number, if they gave one. Leave empty to use
                their caller ID.
        """
        arguments = {
            "caller_name": caller_name,
            "phone": phone,
            "requested_service": requested_service,
            "reason": reason,
        }
        key = (reason or "").strip().lower()
        already = key in logged_reasons

        if already:
            # The docstring tells the model to log every decline, including
            # when the caller argues, and it obliges: on a real call it fired
            # twice for one solar enquiry. Under-logging loses real leads, so
            # the instruction stays; the duplicate is dropped here instead.
            #
            # Keyed on the reason, not on "has this fired", because a caller
            # who asks about solar and then HVAC has given two distinct leads
            # and both belong in the record.
            result = {
                "ok": True,
                "logged": True,
                "logged_now": False,
                "reason": reason,
                "known_reason": reason in OUT_OF_SCOPE,
                "instruction": (
                    "Already logged on this call; nothing further to record. "
                    "Do not repeat the decline if you have already given it. "
                    "No appointment, no estimate."
                ),
            }
            # Deliberately not added to record.tool_calls: a second entry for
            # the same reason reads as a second lead. Visible in the log.
            logger.info(
                f"Call {ctx.record.call_sid}: duplicate disqualification "
                f"({reason}) suppressed"
            )
            await params.result_callback(result)
            return

        logged_reasons.add(key)
        result = {
            "ok": True,
            "logged": True,
            "logged_now": True,
            "reason": reason,
            "known_reason": reason in OUT_OF_SCOPE,
            # Conditional on purpose. An unconditional "tell the caller" made
            # the model decline a second time when it had already declined
            # while calling the tool, so the caller heard the same sentence
            # twice in one breath.
            "instruction": (
                "Logged. If you have not yet told the caller this is not work "
                "Bayline takes on, tell them now, plainly. If you already said "
                "it, do not say it again. Either way: no appointment, no estimate."
            ),
        }
        ctx.record.add_tool_call("log_disqualified_lead", arguments, result=result)
        ctx.record.set_outcome(Outcome.DISQUALIFIED)
        logger.info(
            f"Call {ctx.record.call_sid}: DISQUALIFIED "
            f"({reason}) requested={requested_service!r}"
        )
        await params.result_callback(result)

    async def flag_safety_emergency(
        params: FunctionCallParams,
        hazard_description: str,
        caller_name: str = "",
        phone: str = "",
        address: str = "",
    ):
        """Page the on-call electrician about an active electrical hazard.

        Call this the moment the caller describes sparking, smoke, a burning
        smell, arcing, or someone being shocked. Call it before you ask them
        anything: hazard_description is the only thing required, and their
        callback number is already known from caller ID. Do not wait until you
        have their name and address, because a caller who hangs up to go and
        shut off their breaker must still reach a human.

        Call it a second time once you know their name and address, with the
        same hazard_description, to pass those on. Never book a routine
        estimate for these calls.

        Args:
            hazard_description: What they described, in their words.
            caller_name: Their name, if you have it yet.
            phone: A callback number, if they gave one. Leave empty to use
                their caller ID.
            address: Where the hazard is, if you have it yet.
        """
        arguments = {
            "hazard_description": hazard_description,
            "caller_name": caller_name,
            "phone": phone,
            "address": address,
        }
        callback = ctx.phone_or_caller_id(phone)
        first_page = not paged
        missing = [
            name
            for name, value in (("caller_name", caller_name), ("address", address))
            if not (value or "").strip()
        ]

        if first_page:
            paged.append(True)
            if missing:
                wanted = " and ".join(
                    {"caller_name": "name", "address": "address"}[m] for m in missing
                )
                follow_up = (
                    f"Now get their {wanted}, then call this again with the same "
                    "hazard_description so the electrician knows where to go."
                )
            else:
                follow_up = "You already have everything the electrician needs."
            instruction = (
                "The on-call electrician has been paged. Tell the caller they "
                "have been paged and will call back shortly on this number. "
                "Remind them to call nine one one if there is fire or smoke, "
                "and to shut off the main breaker only if they can reach it "
                f"safely. Do not book an estimate window. {follow_up}"
            )
        else:
            instruction = (
                "Details passed to the electrician who was already paged. Do "
                "not tell the caller they have been paged again; they have "
                "already been told. Do not book an estimate window."
            )

        result = {
            "ok": True,
            "escalated": True,
            "paged_now": first_page,
            "callback_number": callback,
            "still_missing": missing,
            "instruction": instruction,
        }
        ctx.record.add_tool_call("flag_safety_emergency", arguments, result=result)
        ctx.record.set_outcome(Outcome.EMERGENCY)
        # Loud on purpose: in production this is a pager, not a log line.
        logger.warning(
            f"Call {ctx.record.call_sid}: SAFETY EMERGENCY "
            f"({'PAGED' if first_page else 'details updated'}) at "
            f"{address or '<address not yet known>'!r} - "
            f"{hazard_description!r} - callback {callback}"
        )
        await params.result_callback(result)

    return [check_availability, book_appointment, log_disqualified_lead, flag_safety_emergency]
