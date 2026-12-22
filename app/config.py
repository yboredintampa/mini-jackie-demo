"""Central configuration, loaded once from the environment.

Everything the bot needs is read here so no other module touches os.environ.
That keeps secrets in one place and makes the settings trivially mockable in tests.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv(override=False)


def _flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the runtime configuration."""

    # --- Telephony -------------------------------------------------------
    twilio_account_sid: str = field(default_factory=lambda: os.getenv("TWILIO_ACCOUNT_SID", ""))
    twilio_auth_token: str = field(default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    twilio_phone_number: str = field(default_factory=lambda: os.getenv("TWILIO_PHONE_NUMBER", ""))

    # --- Speech ----------------------------------------------------------
    deepgram_api_key: str = field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", ""))
    deepgram_model: str = field(default_factory=lambda: os.getenv("DEEPGRAM_MODEL", "nova-3-general"))
    cartesia_api_key: str = field(default_factory=lambda: os.getenv("CARTESIA_API_KEY", ""))
    # "Jocelyn - Receptionist (Realistic)" — chosen for a contractor's front desk.
    cartesia_voice_id: str = field(
        default_factory=lambda: os.getenv(
            "CARTESIA_VOICE_ID", "6c6e47ac-862e-45ed-9c18-4b5882baa605"
        )
    )
    cartesia_model: str = field(default_factory=lambda: os.getenv("CARTESIA_MODEL", "sonic-3.6"))

    # --- LLM (Venice, OpenAI-compatible) ---------------------------------
    llm_api_key: str = field(default_factory=lambda: os.getenv("VENICE_API_KEY", ""))
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("VENICE_BASE_URL", "https://api.venice.ai/api/v1")
    )
    # Chosen by benchmarking Venice's tool-calling models against this agent's
    # actual prompt and tool schema, at n=12. Picked on the median two-hop
    # tool turn (~0.60s), which is what sets the feel of most turns. See
    # .env.example for the full table and the small-sample caution.
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "z-ai-glm-5-3-flash"))

    # --- Behaviour -------------------------------------------------------
    business_name: str = field(default_factory=lambda: os.getenv("BUSINESS_NAME", "Bayline Electrical"))
    timezone: str = field(default_factory=lambda: os.getenv("TIMEZONE", "America/New_York"))
    enable_sms_confirmation: bool = field(default_factory=lambda: _flag("ENABLE_SMS_CONFIRMATION"))

    # --- Calendar backend ------------------------------------------------
    # Both must be set for the Google backend to activate; otherwise the
    # local JSON calendar is used, so live calls work with no cloud setup.
    google_service_account_file: str = field(
        default_factory=lambda: os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "")
    )
    google_calendar_id: str = field(default_factory=lambda: os.getenv("GOOGLE_CALENDAR_ID", ""))
    bookings_file: str = field(default_factory=lambda: os.getenv("BOOKINGS_FILE", "data/bookings.json"))

    # --- Turn-taking -----------------------------------------------------
    # Twilio's media stream is 8 kHz mu-law in both directions.
    audio_sample_rate: int = 8000
    # How long the caller must be silent before we treat their turn as over.
    # Lower = snappier, but clips people who pause mid-sentence.
    #
    # Raised from Pipecat's 0.2s default after a real caller's street address
    # arrived as five separate turns: people pause between the number, the
    # street and the ZIP, and any silence longer than this ends their turn.
    #
    # The trade-off is explicit. Pipecat waits up to
    # (STT p99 time-to-final-speech - stop_secs) for the final transcript
    # before cutting the turn; Deepgram's published p99 is 0.35s, so at 0.7
    # that safety net is off. It is also redundant here: after 0.7s of
    # silence the final transcript has already had twice the p99 to arrive.
    # Pipecat logs a warning about this at any value >= 0.35 - expected, not
    # a misconfiguration. Costs ~350ms per turn.
    #
    # The better fix is smart-turn detection (an ML model that judges whether
    # the caller is actually finished, instead of timing silence), which would
    # let this drop back to 0.2. That needs onnxruntime and a model download.
    vad_stop_secs: float = field(default_factory=lambda: float(os.getenv("VAD_STOP_SECS", "0.7")))
    vad_confidence: float = field(default_factory=lambda: float(os.getenv("VAD_CONFIDENCE", "0.7")))

    def require(self) -> None:
        """Fail fast and loudly rather than halfway through a live phone call."""
        missing = [
            name
            for name, value in {
                "DEEPGRAM_API_KEY": self.deepgram_api_key,
                "CARTESIA_API_KEY": self.cartesia_api_key,
                "VENICE_API_KEY": self.llm_api_key,
            }.items()
            if not value
        ]
        if missing:
            raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
