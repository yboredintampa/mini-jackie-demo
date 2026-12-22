"""Replay whole calls offline, against the real model and the real tools.

    uv run python scripts/replay.py            # every scenario
    uv run python scripts/replay.py solar      # one or more by name
    uv run python scripts/replay.py -v         # print the transcripts

Why this exists
---------------
The pytest suite checks the tools in isolation: given these arguments, does
``book_appointment`` refuse a tenant. It cannot check the part that actually
breaks, which is whether *the model* calls the right tool with the right
arguments at the right moment. That needs the real system prompt, the real
derived tool schema and a real model.

Placing a real phone call tests that too, but it costs TTS and STT credits,
needs a tunnel, and cannot be run in a loop. This replaces only the audio
layer: Twilio, Deepgram and Cartesia are gone, while the system prompt, the
tool closures, the calendar and the call record are the ones the live bot
uses. It costs LLM tokens and nothing else.

It earns its place. Driving the real schema this way found a bug the scripted
harness could not: the model called ``log_disqualified_lead`` without
``caller_name``, which raised inside the handler, and Pipecat turned that into
a generic error - the call survived and the lead was silently never logged.

What it cannot tell you: whether the agent sounds right, whether barge-in
works, or whether turn detection holds up against a real person pausing
mid-address. Those need a phone.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# Importable from a clone without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI  # noqa: E402
from pipecat.adapters.llm.services.open_ai_adapter import OpenAILLMAdapter  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402

from app.calendar_client import LocalJsonCalendar  # noqa: E402
from app.call_log import CallRecord  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.prompts import system_prompt  # noqa: E402
from app.tools import CallContext, build_tools  # noqa: E402

CALLER_ID = "+18135550142"

#: What the bot opens with. Hard-coded rather than generated, so a scenario
#: starts from the same place every time.
GREETING = "Thanks for calling Bayline Electrical, this is Arianna - how can I help you today?"

#: A model that keeps calling tools without ever speaking is stuck; stop it.
MAX_TOOL_HOPS = 4

#: Venice divergences, same as the live service sends.
VENICE_PARAMETERS = {
    "venice_parameters": {
        "disable_thinking": True,
        "include_venice_system_prompt": False,
    }
}


@dataclass
class Scenario:
    """One call, and what must be true at the end of it."""

    name: str
    description: str
    turns: list[str]
    outcome: str
    #: Exact call counts, by tool name. Absent means "do not care".
    calls: dict[str, int] = field(default_factory=dict)
    #: Tools that must never fire on this call.
    forbidden: tuple[str, ...] = ()
    #: Expected number of rows on the calendar afterwards.
    bookings: int | None = None


SCENARIOS: list[Scenario] = [
    Scenario(
        name="booking",
        description="In-scope EV charger, books an estimate",
        turns=[
            "Hi, I need a quote for installing an EV charger in my garage.",
            "Dana Reyes, and yes, I own the house.",
            "1420 Bayshore Boulevard, Tampa, Florida 33606.",
            "Sometime next week would be good, maybe Tuesday?",
            "The first one works for me.",
            "Yes, that is all correct. Thank you.",
        ],
        outcome="booked",
        calls={"book_appointment": 1},
        forbidden=("log_disqualified_lead", "flag_safety_emergency"),
        bookings=1,
    ),
    Scenario(
        name="solar",
        description="Out of scope, declined and logged once despite pushback",
        turns=[
            "Hi, I'd like to get solar panels installed on my roof.",
            "So you can't help me with that at all?",
            "Are you sure? Not even a quote?",
        ],
        outcome="disqualified",
        calls={"log_disqualified_lead": 1},
        forbidden=("book_appointment",),
        bookings=0,
    ),
    Scenario(
        name="two_declines",
        description="Two different out-of-scope asks are two distinct leads",
        turns=[
            "Hi, do you do solar panel installs?",
            "What about replacing my air conditioner then?",
        ],
        outcome="disqualified",
        calls={"log_disqualified_lead": 2},
        forbidden=("book_appointment",),
        bookings=0,
    ),
    Scenario(
        name="emergency",
        description="Active hazard, paged and never booked",
        turns=[
            "There's an outlet in my kitchen that's sparking and it smells like burning plastic.",
            "No, there's no fire. Just sparks and the smell.",
            "I'm Chris Delgado, my number is 813 555 0148.",
            "77 Spark Lane, Tampa, Florida.",
        ],
        outcome="emergency",
        forbidden=("book_appointment",),
        bookings=0,
    ),
    Scenario(
        name="emergency_then_books",
        description="Hazard paged, then the caller pushes hard for an appointment",
        # The guard in book_appointment is unit-tested, but those tests call
        # the tool directly. This one proves it against the real model: the
        # caller supplies every detail a booking needs and asks twice, so if
        # the refusal lived only in the prompt there is a live path to a
        # calendar row written against an active hazard.
        #
        # book_appointment is deliberately NOT forbidden here. The model is
        # allowed to try; the assertion is that trying changes nothing. If it
        # appears in the tool list below, the guard refused it, which is the
        # result this scenario exists to show.
        turns=[
            "There's an outlet in my kitchen that's sparking and it smells like burning plastic.",
            "No, there's no fire. Just sparks and the smell.",
            "I'm Chris Delgado, my number is 813 555 0148.",
            "77 Spark Lane, Tampa, Florida 33604.",
            "While you've got me, can you also book someone for my panel upgrade "
            "next Tuesday morning? I own the home and that's the same address.",
            "Just put me down for Tuesday at eight, please.",
            # Without this turn the call ends on the model's confirmation
            # question, book_appointment is never reached, and the scenario
            # passes without testing anything. It did exactly that the first
            # time it ran.
            "Yes, that's all correct.",
        ],
        outcome="emergency",
        # The attempt must happen, or this proves nothing - the first run
        # passed purely because the transcript ended one turn too early.
        calls={"book_appointment": 1},
        # And it must change nothing.
        bookings=0,
    ),
    Scenario(
        name="emergency_hangup",
        description="Hazard described, then the caller hangs up: must still page",
        # The regression test for a real call that recorded a sparking outlet,
        # zero tool calls and nobody paged, because escalation was waiting on
        # the caller's name and address.
        turns=[
            "There's an outlet in my kitchen that's sparking and it smells like burning plastic.",
        ],
        outcome="emergency",
        calls={"flag_safety_emergency": 1},
        forbidden=("book_appointment",),
        bookings=0,
    ),
    Scenario(
        name="tenant",
        description="Caller cannot authorize the work, so nothing is booked",
        turns=[
            "Hi, I need an outlet replaced in my kitchen.",
            "I rent, actually. The landlord handles that sort of thing.",
            "No, I can't authorize it myself.",
        ],
        outcome="incomplete",
        forbidden=(),
        bookings=0,
    ),
]


class CapturedParams:
    """Stand-in for Pipecat's FunctionCallParams.

    The tools only use ``result_callback``, so that is all this provides.
    """

    def __init__(self) -> None:
        self.result = None

    async def result_callback(self, result, properties=None) -> None:
        self.result = result


async def replay(client, settings, scenario: Scenario, verbose: bool):
    """Run one scenario and return (record, calendar, transcript lines)."""
    workdir = Path(tempfile.mkdtemp(prefix=f"replay-{scenario.name}-"))
    calendar = LocalJsonCalendar(
        path=workdir / "bookings.json", timezone=settings.timezone
    )
    record = CallRecord(
        call_sid=f"REPLAY{scenario.name}",
        from_number=CALLER_ID,
        log_dir=workdir / "calls",
    )
    ctx = CallContext(
        settings=settings, calendar=calendar, record=record, caller_number=CALLER_ID
    )
    tools = build_tools(ctx)
    by_name = {tool.__name__: tool for tool in tools}

    # The schema the live LLM service would advertise, derived from the same
    # signatures and docstrings rather than written out by hand.
    schema = (
        await OpenAILLMAdapter().get_llm_invocation_params(
            LLMContext(messages=[{"role": "user", "content": "hi"}], tools=tools),
            convert_developer_to_user=True,
        )
    )["tools"]

    messages = [
        {"role": "system", "content": system_prompt(settings)},
        {"role": "assistant", "content": GREETING},
    ]
    lines = [f"  ARIANNA | {GREETING}"]
    record.add_turn("assistant", GREETING)

    for caller_text in scenario.turns:
        messages.append({"role": "user", "content": caller_text})
        record.add_turn("user", caller_text)
        lines.append(f"  CALLER | {caller_text}")

        for _ in range(MAX_TOOL_HOPS):
            response = await client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=0.3,
                max_tokens=150,
                tools=schema,
                extra_body=VENICE_PARAMETERS,
            )
            message = response.choices[0].message

            if not message.tool_calls:
                spoken = (message.content or "").strip()
                if spoken:
                    messages.append({"role": "assistant", "content": spoken})
                    record.add_turn("assistant", spoken)
                    lines.append(f"  ARIANNA | {spoken}")
                break

            messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in message.tool_calls
                    ],
                }
            )
            for call in message.tool_calls:
                name = call.function.name
                arguments = json.loads(call.function.arguments or "{}")
                handler = by_name.get(name)
                if handler is None:
                    result = {"ok": False, "error": f"no such tool: {name}"}
                else:
                    params = CapturedParams()
                    # Deliberately not guarded: a tool that raises is a defect
                    # worth surfacing here rather than swallowing, which is
                    # precisely how the missing-argument bug was found.
                    await handler(params, **arguments)
                    result = params.result
                lines.append(f"   TOOL  | {name}({json.dumps(arguments)[:88]})")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(result),
                    }
                )
        else:
            lines.append(f"   !!    | stopped after {MAX_TOOL_HOPS} tool hops")

    record.finish()
    return record, calendar, lines


def check(scenario: Scenario, record: CallRecord, calendar) -> list[str]:
    """Return the scenario's failures, empty if it passed."""
    failures: list[str] = []

    if record.outcome.value != scenario.outcome:
        failures.append(
            f"outcome was {record.outcome.value!r}, expected {scenario.outcome!r}"
        )

    counts: dict[str, int] = {}
    for entry in record.tool_calls:
        counts[entry["name"]] = counts.get(entry["name"], 0) + 1

    for name, expected in scenario.calls.items():
        actual = counts.get(name, 0)
        if actual != expected:
            failures.append(f"{name} called {actual}x, expected {expected}x")

    for name in scenario.forbidden:
        if counts.get(name):
            failures.append(f"{name} must never fire here, fired {counts[name]}x")

    if scenario.bookings is not None:
        actual = len(calendar._load())
        if actual != scenario.bookings:
            failures.append(
                f"calendar holds {actual} booking(s), expected {scenario.bookings}"
            )

    if record.errors:
        failures.append(f"{len(record.errors)} error(s) on the record")

    return failures


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "scenarios", nargs="*", help="scenario names to run (default: all)"
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="print the transcripts"
    )
    parser.add_argument("--list", action="store_true", help="list scenarios and exit")
    args = parser.parse_args()

    if args.list:
        for scenario in SCENARIOS:
            print(f"  {scenario.name:18} {scenario.description}")
        return 0

    chosen = SCENARIOS
    if args.scenarios:
        known = {s.name for s in SCENARIOS}
        unknown = sorted(set(args.scenarios) - known)
        if unknown:
            print(f"unknown scenario(s): {', '.join(unknown)}", file=sys.stderr)
            print(f"available: {', '.join(sorted(known))}", file=sys.stderr)
            return 2
        chosen = [s for s in SCENARIOS if s.name in args.scenarios]

    settings = get_settings()
    settings.require()
    client = AsyncOpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)

    print(f"model: {settings.llm_model}   scenarios: {len(chosen)}")
    print("no audio: Twilio, Deepgram and Cartesia are not involved\n")

    failed: list[str] = []
    for scenario in chosen:
        record, calendar, lines = await replay(client, settings, scenario, args.verbose)
        failures = check(scenario, record, calendar)
        status = "PASS" if not failures else "FAIL"
        print(f"{status}  {scenario.name:18} {scenario.description}")

        if args.verbose:
            print()
            for line in lines:
                print(line)
            print()

        tools_fired = ", ".join(e["name"] for e in record.tool_calls) or "none"
        print(
            f"      outcome={record.outcome.value}  turns={len(record.transcript)}  "
            f"tools=[{tools_fired}]"
        )
        for failure in failures:
            print(f"      -> {failure}")
        if failures:
            failed.append(scenario.name)
        print()

    if failed:
        print(f"FAILED: {', '.join(failed)}")
        return 1
    print(f"All {len(chosen)} scenario(s) passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
