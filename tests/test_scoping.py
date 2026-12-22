"""What the shop does and does not do, enforced in code.

The system prompt tells the model the rules in words. These tests cover the
layer underneath, which is what stops a confidently wrong model from booking
a solar install.

Note what ``parse_job_type`` deliberately does *not* do: it does not try to
understand free-form speech. It matches the enum values and a table of
spellings a model plausibly emits, and refuses everything else. See
``TestFailsClosed`` for why that is the safe direction to be wrong in.
"""

from __future__ import annotations

import pytest

from app.scoping import OUT_OF_SCOPE, SERVICE_MENU, JobType, ScopeError, parse_job_type


class TestInScope:
    @pytest.mark.parametrize(
        "supplied, expected",
        [
            # The canonical enum values, which is what the model is told to send.
            ("panel_upgrade", JobType.PANEL_UPGRADE),
            ("ev_charger", JobType.EV_CHARGER),
            ("generator", JobType.GENERATOR),
            ("general_service", JobType.GENERAL_SERVICE),
            # Spellings a model improvises instead.
            ("panel upgrade", JobType.PANEL_UPGRADE),
            ("panel", JobType.PANEL_UPGRADE),
            ("service-upgrade", JobType.PANEL_UPGRADE),
            ("EV", JobType.EV_CHARGER),
            ("ev charger installation", JobType.EV_CHARGER),
            ("car charger", JobType.EV_CHARGER),
            ("evse", JobType.EV_CHARGER),
            ("generator hookup", JobType.GENERATOR),
            ("interlock kit", JobType.GENERATOR),
            ("ceiling fan", JobType.GENERAL_SERVICE),
            ("troubleshooting", JobType.GENERAL_SERVICE),
            ("rewiring", JobType.GENERAL_SERVICE),
        ],
    )
    def test_recognised(self, supplied, expected):
        assert parse_job_type(supplied) is expected

    def test_case_hyphens_and_padding_all_normalise(self):
        assert parse_job_type("  Service-Upgrade  ") is JobType.PANEL_UPGRADE

    def test_a_jobtype_passes_straight_through(self):
        # The tools re-validate a value that is already a JobType, so this
        # path has to be a no-op rather than a round trip through strings.
        assert parse_job_type(JobType.GENERATOR) is JobType.GENERATOR

    def test_every_job_type_has_a_sayable_phrase(self):
        # The phrase goes into the SMS and the spoken read-back, so a missing
        # article shows up as "a EV charger" in front of a customer.
        for job in JobType:
            assert job.phrase.startswith(("a ", "an "))
            assert job.label in job.phrase

    def test_ev_charger_takes_an_not_a(self):
        assert JobType.EV_CHARGER.phrase.startswith("an ")

    def test_service_menu_covers_every_job_type(self):
        # The menu is what the model reads back when it has to explain the
        # scope, so a job type missing from it is invisible to callers.
        for job in JobType:
            assert job.value in SERVICE_MENU


class TestOutOfScope:
    @pytest.mark.parametrize(
        "supplied",
        ["solar", "solar panels", "commercial", "industrial", "appliance repair", "hvac"],
    )
    def test_refused(self, supplied):
        with pytest.raises(ScopeError):
            parse_job_type(supplied)

    def test_refusal_names_the_valid_types(self):
        # This message goes back to the model, which then has to either pick a
        # real job type or decline to the caller. Listing the options is what
        # lets it recover inside one turn.
        with pytest.raises(ScopeError) as exc:
            parse_job_type("solar")
        message = str(exc.value)
        assert "solar" in message
        for job in JobType:
            assert job.value in message

    def test_out_of_scope_reasons_are_the_documented_four(self):
        assert set(OUT_OF_SCOPE) == {"solar", "commercial", "appliance_repair", "hvac"}


class TestFailsClosed:
    """Anything unrecognised is refused, never guessed at.

    Free-form phrasing lands here too: "my breaker keeps tripping" is real
    in-scope work but is not a value this function accepts. That is the
    intended direction to fail in. A refusal returns an error naming the
    valid types and the model retries with one of them, which costs a turn.
    Guessing GENERAL_SERVICE for any unknown string would instead make the
    enum meaningless and let a solar install through as "general service".
    """

    @pytest.mark.parametrize(
        "supplied",
        [
            "",
            "   ",
            "I want a swimming pool dug",
            "breaker keeps tripping",  # in-scope work, non-canonical phrasing
            "something_else_entirely",
        ],
    )
    def test_refused_rather_than_defaulted(self, supplied):
        with pytest.raises(ScopeError):
            parse_job_type(supplied)

    def test_none_is_refused(self):
        with pytest.raises(ScopeError):
            parse_job_type(None)  # type: ignore[arg-type]
