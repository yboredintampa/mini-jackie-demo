"""What Bayline Electrical will and will not take.

This is the single source of truth for vertical scoping. The system prompt
tells the model the rules in words; this module enforces them in code, so a
model that ignores its instructions still cannot put an unqualified job on the
calendar. Prompt for guidance, validation for guarantees.
"""

from __future__ import annotations

from enum import Enum


class JobType(str, Enum):
    """Work Bayline performs. Anything not here is out of scope."""

    PANEL_UPGRADE = "panel_upgrade"
    EV_CHARGER = "ev_charger"
    GENERATOR = "generator"
    GENERAL_SERVICE = "general_service"

    @property
    def label(self) -> str:
        return {
            JobType.PANEL_UPGRADE: "panel upgrade",
            JobType.EV_CHARGER: "EV charger installation",
            JobType.GENERATOR: "generator hookup or interlock kit",
            JobType.GENERAL_SERVICE: "general residential electrical service",
        }[self]

    @property
    def phrase(self) -> str:
        """The label with its article, e.g. "an EV charger installation".

        Spelled out per job type rather than inferred from the first letter,
        because "EV" takes "an" despite starting with a consonant.
        """
        article = "an" if self is JobType.EV_CHARGER else "a"
        return f"{article} {self.label}"


#: Human-readable menu, for the prompt and for error messages back to the model.
SERVICE_MENU: dict[str, str] = {
    JobType.PANEL_UPGRADE.value: "Electrical panel and service upgrades",
    JobType.EV_CHARGER.value: "EV charger installation",
    JobType.GENERATOR.value: "Generator hookups and interlock kits",
    JobType.GENERAL_SERVICE.value: (
        "General residential electrical service: outlets, breakers, ceiling fans, "
        "lighting, troubleshooting and rewiring"
    ),
}

#: Work we decline, and the referral we offer instead. Keys are the canonical
#: reason codes recorded on a disqualified lead.
OUT_OF_SCOPE: dict[str, str] = {
    "solar": "solar panel installation",
    "commercial": "commercial or industrial high-voltage work",
    "appliance_repair": "appliance repair",
    "hvac": "HVAC work",
}


class ScopeError(ValueError):
    """Raised when a job type is not one Bayline performs."""


def parse_job_type(value: str) -> JobType:
    """Coerce a model-supplied job type into a JobType, or refuse it.

    The model is told to send the enum value, but models improvise, so accept
    the obvious spellings before giving up.

    Raises:
        ScopeError: If the value is not in-scope work.
    """
    if isinstance(value, JobType):
        return value

    normalized = (value or "").strip().lower().replace("-", "_").replace(" ", "_")

    try:
        return JobType(normalized)
    except ValueError:
        pass

    aliases = {
        "panel": JobType.PANEL_UPGRADE,
        "panel_upgrades": JobType.PANEL_UPGRADE,
        "service_upgrade": JobType.PANEL_UPGRADE,
        "ev": JobType.EV_CHARGER,
        "ev_charger_installation": JobType.EV_CHARGER,
        "evse": JobType.EV_CHARGER,
        "car_charger": JobType.EV_CHARGER,
        "generator_hookup": JobType.GENERATOR,
        "interlock": JobType.GENERATOR,
        "interlock_kit": JobType.GENERATOR,
        "general": JobType.GENERAL_SERVICE,
        "general_electrical": JobType.GENERAL_SERVICE,
        "service_call": JobType.GENERAL_SERVICE,
        "troubleshooting": JobType.GENERAL_SERVICE,
        "outlet": JobType.GENERAL_SERVICE,
        "lighting": JobType.GENERAL_SERVICE,
        "ceiling_fan": JobType.GENERAL_SERVICE,
        "rewiring": JobType.GENERAL_SERVICE,
    }
    if normalized in aliases:
        return aliases[normalized]

    raise ScopeError(
        f"{value!r} is not work Bayline Electrical performs. "
        f"In-scope job types are: {', '.join(j.value for j in JobType)}."
    )
