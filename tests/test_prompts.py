"""The system prompt.

Testing a prompt's wording would be brittle and pointless. What these tests
protect is that the prompt still *contains* the behaviours the rest of the
system depends on: a later edit that tidies the prompt and drops the safety
procedure should turn the suite red, not surface on a live call.

The one assertion here that is not about content is the clock. The model has
no idea what day it is, so "tomorrow" resolves against its training cutoff
unless the current date is injected.
"""

from __future__ import annotations

import re
from datetime import datetime
from zoneinfo import ZoneInfo

from app.prompts import GREETING_INSTRUCTION, system_prompt
from app.scoping import OUT_OF_SCOPE


class TestGrounding:
    def test_it_names_the_business(self, settings):
        assert settings.business_name in system_prompt(settings)

    def test_it_states_todays_date(self, settings):
        # Without this the model books "next Tuesday" relative to its
        # training data, which is months or years off.
        today = datetime.now(tz=ZoneInfo(settings.timezone))
        prompt = system_prompt(settings)
        assert today.strftime("%A") in prompt
        assert today.strftime("%B") in prompt
        assert str(today.day) in prompt

    def test_the_clock_has_no_leading_zero(self, settings):
        # %-I is not portable to Windows, so the zero is stripped by hand.
        # "09:05 AM" read aloud becomes "oh nine oh five".
        prompt = system_prompt(settings)
        assert not re.search(r"\b0\d:\d\d (AM|PM)", prompt)

    def test_it_names_the_timezone_the_shop_works_in(self, settings):
        assert "Eastern" in system_prompt(settings)


class TestSpeakability:
    def test_it_tells_the_model_to_speak_not_write(self, settings):
        # Everything here is read aloud by the TTS, so markdown and bullets
        # get spoken as punctuation.
        prompt = system_prompt(settings).lower()
        assert "sentence" in prompt
        assert any(word in prompt for word in ("markdown", "bullet", "list"))

    def test_the_prompt_itself_asks_for_short_replies(self, settings):
        assert re.search(r"one or two|1-2|two sentences", system_prompt(settings).lower())


class TestSafetyProcedure:
    def test_the_hazards_are_all_named(self, settings):
        prompt = system_prompt(settings).lower()
        for hazard in ("spark", "smoke", "burning", "arc", "shock"):
            assert hazard in prompt

    def test_it_routes_a_fire_to_emergency_services(self, settings):
        # Spelled out, not "911": the TTS reads digits as a number, so "911"
        # is spoken as "nine hundred eleven" to someone standing next to a
        # fire. Asserting the spelled form keeps a future tidy-up from
        # reintroducing that.
        prompt = system_prompt(settings).lower()
        assert "nine one one" in prompt
        assert "911" not in prompt

    def test_it_qualifies_the_breaker_instruction(self, settings):
        # Telling someone to go to a sparking panel is how people get hurt.
        prompt = system_prompt(settings).lower()
        assert "breaker" in prompt
        assert "safe" in prompt

    def test_it_names_the_escalation_tool(self, settings):
        assert "flag_safety_emergency" in system_prompt(settings)

    def test_it_forbids_booking_an_emergency_as_a_routine_slot(self, settings):
        prompt = system_prompt(settings).lower()
        assert "not book" in prompt or "do not book" in prompt


class TestScoping:
    def test_every_in_scope_service_is_described(self, settings):
        prompt = system_prompt(settings).lower()
        for service in ("panel", "ev charger", "generator", "interlock"):
            assert service in prompt

    def test_every_declined_category_is_named(self, settings):
        prompt = system_prompt(settings).lower()
        for description in OUT_OF_SCOPE.values():
            # The first word of each category is enough to find it.
            assert description.split()[0].lower() in prompt

    def test_it_names_the_disqualification_tool(self, settings):
        assert "log_disqualified_lead" in system_prompt(settings)

    def test_the_tool_call_comes_before_the_reply(self, settings):
        # Prose asking it to decline politely got the decline but not the
        # log. Making the tool call step one of a numbered procedure fixed
        # it, so the ordering is load-bearing.
        prompt = system_prompt(settings)
        assert re.search(r"1\.\s*Call log_disqualified_lead", prompt)

    def test_it_forbids_an_estimate_as_a_consolation(self, settings):
        assert "estimate" in system_prompt(settings).lower()


class TestBookingFlow:
    def test_it_names_the_booking_tools(self, settings):
        prompt = system_prompt(settings)
        assert "check_availability" in prompt
        assert "book_appointment" in prompt

    def test_it_requires_authority_to_approve_the_work(self, settings):
        # Phrased as owning the home or being able to authorize it, rather
        # than the word "homeowner", because that is the question a caller
        # can actually answer.
        prompt = system_prompt(settings).lower()
        assert "own the home" in prompt
        assert "authorize" in prompt

    def test_it_says_what_to_do_with_a_tenant(self, settings):
        prompt = system_prompt(settings).lower()
        assert "tenant" in prompt
        assert "owner call" in prompt

    def test_it_asks_for_the_address_with_a_zip(self, settings):
        prompt = system_prompt(settings).lower()
        assert "address" in prompt
        assert "zip" in prompt

    def test_it_forbids_inventing_availability(self, settings):
        prompt = system_prompt(settings).lower()
        assert "invent" in prompt or "make up" in prompt or "guess" in prompt

    def test_it_forbids_inventing_a_phone_number(self, settings):
        # The model filled a required phone field with "555-0142" on a real
        # call. The code guards this too; the prompt is the first line.
        prompt = system_prompt(settings).lower()
        assert "phone number" in prompt
        assert "caller id" in prompt


class TestGreeting:
    def test_it_exists_and_is_an_instruction_not_a_script(self, settings):
        # Handing the model a fixed line to read makes every call identical;
        # instructing it to greet keeps the delivery natural.
        assert GREETING_INSTRUCTION
        assert len(GREETING_INSTRUCTION) < 400


class TestEscalationOrdering:
    """The page must come before the interview, not after it.

    A real call ended with a described hazard, zero tool calls and nobody
    paged, because the agent was gathering details when the caller hung up.
    """

    def test_the_page_is_step_one(self, settings):
        prompt = system_prompt(settings)
        assert re.search(r"1\.\s*Call flag_safety_emergency", prompt)

    def test_it_says_to_page_before_asking_anything(self, settings):
        # Whitespace-normalised: the prompt is hard-wrapped, so the phrase
        # spans a line break.
        prompt = re.sub(r"\s+", " ", system_prompt(settings).lower())
        assert "before you ask them anything" in prompt

    def test_it_explains_the_hang_up_risk(self, settings):
        # The reason has to survive a future edit, or someone will "tidy" the
        # ordering back to collecting details first.
        assert "hang up" in system_prompt(settings).lower()

    def test_collecting_details_comes_after_the_page(self, settings):
        prompt = system_prompt(settings)
        first_page = prompt.index("Call flag_safety_emergency")
        details = prompt.index("Now get their name and the address")
        assert first_page < details
