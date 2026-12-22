# mini-Jackie

An AI voice appointment setter for **Bayline Electrical**, a residential
electrical contractor. It answers the phone, qualifies the caller, books a
real two-hour estimate window against a real calendar, triages electrical
emergencies, and declines work the shop does not do.

Point a Twilio number at it and call it — setup is below.

---

## What it actually does

Three behaviours matter more than the happy path, because they are what
separate a usable receptionist from a demo:

| Caller says | What happens | Outcome recorded |
|---|---|---|
| "I need an EV charger installed" | Qualifies, checks real availability, offers two concrete windows, books | `booked` |
| "I'd like solar panels on my roof" | Declines without booking, logs the lead and why | `disqualified` |
| "My outlet is sparking and smells like burning plastic" | Routes to emergency services, instructs on the main breaker *only if safe*, takes callback details, pages the on-call electrician, books nothing — **the tool refuses to book once a hazard is paged, so this is enforced in code, not only asked for in the prompt** | `emergency` |

A call that ends before anything is decided is recorded as `incomplete`,
which is the honest answer rather than a flattering one.

---

## Architecture

```
                  ┌──────────────┐
   caller ───────▶│    Twilio    │
                  └──────┬───────┘
                         │ 1. POST /twiml
                         ▼
                  ┌──────────────────────────────┐
                  │  FastAPI  (app/server.py)    │
                  │  answers with                │
                  │  <Connect><Stream>           │
                  └──────┬───────────────────────┘
                         │ 2. wss:// media stream (μ-law 8kHz, both ways)
                         ▼
   ┌─────────────────────────────────────────────────────────────────┐
   │                  Pipecat pipeline (app/bot.py)                  │
   │                                                                 │
   │   transport.input()                                             │
   │        │                                                        │
   │        ▼                                                        │
   │   Deepgram STT  ──────▶  user aggregator  ◀── Silero VAD        │
   │                               │             (turn + barge-in)   │
   │                               ▼                                 │
   │                         Venice LLM  ◀──▶  4 tools               │
   │                               │                                 │
   │                               ▼                                 │
   │                        Cartesia TTS                             │
   │                               │                                 │
   │                               ▼                                 │
   │                      transport.output()  ──▶ assistant agg.     │
   │                                                                 │
   │   CallRecorder observer watches frames from the side ───────────┼──▶ logs/calls/<sid>.json
   └─────────────────────────────────────────────────────────────────┘
                         │
                         ▼
              ┌──────────────────────┐
              │   CalendarClient     │
              ├──────────────────────┤
              │ LocalJsonCalendar    │  default — data/bookings.json
              │ GoogleCalendarClient │  auto-activates when configured
              └──────────────────────┘
```

The observer sits *beside* the pipeline rather than inside it. Transcript
capture and latency timing must never add a frame of delay to the audio
path.

### Why two aggregators

`LLMContextAggregatorPair` keeps one shared conversation history. The user
aggregator commits the caller's finalized transcript; the assistant
aggregator commits what the bot said. Without both, the model loses track of
its own half of the conversation and starts re-asking for the address.

---

## Run it

Windows PowerShell. Requires [uv](https://docs.astral.sh/uv/) and
[ngrok](https://ngrok.com/).

**1. Install dependencies**

```powershell
uv sync
```

**2. Create your `.env`**

```powershell
Copy-Item .env.example .env
```

Then fill in the five credentials it lists. `.env` is gitignored and must
never be committed.

**3. Start the server**

```powershell
uv run uvicorn app.server:app --host 0.0.0.0 --port 8000
```

First start takes ~20 seconds: Pipecat loads the Silero VAD model. Confirm
it is up:

```powershell
curl.exe http://127.0.0.1:8000/health
```

**4. Expose it**

In a second terminal:

```powershell
ngrok http 8000
```

Copy the `https://` forwarding URL it prints.

**5. Point Twilio at it**

In the [Twilio Console](https://console.twilio.com/), go to **Phone Numbers →
Manage → Active numbers**, click your number, and under **Voice
Configuration**:

- **A call comes in**: `Webhook`
- **URL**: `https://<your-ngrok-subdomain>.ngrok-free.dev/twiml`
- **HTTP**: `POST`

Save. Call the number.

> A free ngrok URL changes on every restart, which means re-pasting it each
> time. A reserved domain on your ngrok account avoids that.

### Optional: Google Calendar

```powershell
uv sync --extra google
```

Set `GOOGLE_SERVICE_ACCOUNT_FILE` and `GOOGLE_CALENDAR_ID` in `.env`, and
share the target calendar with the service account's email address, giving
it **Make changes to events**. Both variables must be set; one alone is a
half-configured setup and is ignored. `/health` reports which backend is
live.

---

## Tests

```powershell
uv sync --extra dev
uv run pytest
```

203 tests, ~10 seconds, **no network calls**. The Google backend is tested
against an injected fake service object; settings are constructed in code
rather than read from `.env`, so the suite passes on a fresh clone with no
credentials present.

| File | Tests | Covers |
|---|---:|---|
| `test_scoping.py` | 35 | In-scope recognition, out-of-scope refusal, failing closed on anything unrecognised |
| `test_tools.py` | 45 | All four tools: booking, double-booking refusal, homeowner gate, triage, disqualification, invented phone numbers, and the cross-tool booking guard |
| `test_calendar.py` | 29 | Slot generation, Sunday/past/non-window refusals, atomic persistence, corrupt-file tolerance |
| `test_server.py` | 24 | TwiML shape, caller-ID passthrough, tunnel host, XML injection |
| `test_call_log.py` | 23 | Transcript, outcome precedence, latency, path-traversal safety, never raising |
| `test_prompts.py` | 27 | The prompt still contains the safety procedure, scope rules and tool names |
| `test_google_calendar.py` | 20 | Request building, response parsing, timezone normalisation, failure wrapping, backend selection |

What the suite deliberately does not cover: whether the *model* behaves.
That is what the replay harness below is for.

### Replaying whole calls offline

```powershell
uv run python scripts/replay.py            # every scenario
uv run python scripts/replay.py solar -v   # one, with the transcript
uv run python scripts/replay.py --list
```

pytest checks the tools in isolation — given these arguments, does
`book_appointment` refuse a tenant. It cannot check the part that actually
breaks, which is whether the *model* calls the right tool with the right
arguments at the right moment. That needs the real system prompt, the real
derived tool schema, and a real model.

A phone call tests that too, but it costs TTS and STT credits, needs a
tunnel, and cannot be run in a loop. `scripts/replay.py` replaces only the
audio layer: Twilio, Deepgram and Cartesia are gone, while the prompt, the
tool closures, the calendar and the call record are the ones the live bot
uses. It costs LLM tokens and nothing else, and runs in about 45 seconds.

| Scenario | Asserts |
|---|---|
| `booking` | books once, no decline or escalation, one row on the calendar |
| `solar` | declined and logged **once** despite being pushed twice, nothing booked |
| `two_declines` | solar then HVAC logs **two** distinct leads |
| `emergency` | paged, enriched, never booked |
| `emergency_then_books` | caller supplies every detail and asks twice for an appointment — the tool **refuses** and the calendar stays empty |
| `emergency_hangup` | hazard described then the caller hangs up — **must still page** |
| `tenant` | cannot authorize, so nothing is booked |

Each checks the outcome, exact per-tool call counts, forbidden tools, the
number of calendar rows, and that the record carries no errors. It exits
non-zero on failure, so it can gate a deploy.

This earns its place. Driving the real schema found a bug the audio harness
could not: the model called `log_disqualified_lead` without `caller_name`,
which raised inside the handler, and Pipecat converts a raising handler into
a generic error — the call survives and the lead is silently never logged.

What it cannot tell you: whether the agent *sounds* right, whether barge-in
works, or whether turn detection survives a real person pausing mid-address.
Those still need a phone.

---

## Observability

Every call writes `logs/calls/<call_sid>.json` (gitignored):

```json
{
  "call_sid": "CA32charactersfromtwilio00000000",
  "from_number": "+1813...",
  "outcome": "booked",
  "median_response_ms": 704,
  "transcript": [{"at": "...", "role": "assistant", "text": "..."}],
  "tool_calls": [{"at": "...", "name": "book_appointment", "arguments": {}, "result": {}}],
  "latencies_ms": [{"at": "...", "response_ms": 657}],
  "errors": []
}
```

`median_response_ms` spans end-of-speech detection → STT finalization → LLM
time-to-first-token → TTS time-to-first-byte. It is the number that decides
whether the bot feels alive, and it is the first thing to look at when a
call felt sluggish.

Writes are atomic and wrapped: a logging failure can never drop a live call.

---

## Model selection

`LLM_MODEL` was chosen by benchmarking Venice's tool-calling models against
this agent's **real** system prompt and tool schema — not a toy prompt —
measuring time-to-first-token across *both* hops of a tool turn (decide to
call → speak the result), at a 100% tool-call rate.

An initial pass at **n=4** ranked `google-gemma-4-31b-it` fastest at a 1.06 s
worst case, and it became the default. Re-measuring at **n=12** did not
reproduce that:

| Model | Decide p50 | Decide p90 | Reply p50 | Reply p90 | Worst case |
|---|---:|---:|---:|---:|---:|
| `z-ai-glm-5-3-flash` ← default | **325 ms** | 1694 ms | **277 ms** | 395 ms | 2.09 s |
| `mistral-small-3-2-24b-instruct` | 497 ms | 1273 ms | 408 ms | 610 ms | **1.88 s** |
| `deepseek-v4-1-flash-1214` | 653 ms | 1009 ms | 859 ms | 1293 ms | 2.30 s |
| `google-gemma-4-31b-it` | 617 ms | 1442 ms | 515 ms | 2748 ms | 4.19 s |

All four reach a 100% tool-call rate and all four have acceptable medians;
the separation is in the tail. **The 1.06 s figure was a low-sample
artefact** — four samples cannot support a p90 — and at n=12 gemma is last,
with the worst tail by roughly 2×.

The default is picked on the median, which sets the feel of nine turns in
ten, trading ~200 ms of worst case against `mistral-small`. If the tail
matters more than the typical turn for a given deployment, that is the
one-line change to make.

The lesson generalises past this project: a model chosen from a handful of
samples is a model chosen from noise, and provider-side latency moves
between days. A production deployment wants this benchmark running on a
schedule, not once.

Separately, the benchmark uses the *real* prompt and tool schema for a
reason. `qwen3-6-35b-a3b` looks competitive on bare chat and collapsed to an
~11 s two-hop turn once a 3.3 KB tool schema was in context — it spent the
whole token budget reasoning.

Two Venice-specific divergences from the OpenAI API are handled in
`app/venice_llm.py`, both found by calling the live API rather than reading
docs: Venice rejects a request with no user-role message (an inbound call
needs the bot to speak first), and reasoning models will spend the entire
token budget thinking and return an empty completion unless
`disable_thinking` is set.

---

## Production trade-offs

**End-to-end latency.** The budget is roughly: VAD stop (0.7 s) + STT
finalization + LLM first token + TTS first byte. Measured medians on live
calls sit between 0.6 s and 1.5 s, with run-to-run variance from the LLM
provider wide enough that single-call medians should be read as indicative
rather than as a benchmark. The two biggest levers are model choice (worth
seconds, as above) and VAD tuning (worth a few hundred milliseconds). Going
materially below this means a smaller model, a co-located STT, or
speculative generation that starts before the caller has finished — each of
which trades accuracy or cost for the win.

**Barge-in and VAD tuning.** `VAD_STOP_SECS` is the single most
consequential knob and there is no setting that is right for everyone. At
Pipecat's 0.2 s default the agent is snappy and cuts people off mid-address;
one real caller's street address arrived as five separate turns because
people pause between the house number, the street and the ZIP. At 0.7 s it
waits out those pauses and costs ~350 ms on every turn. Above Deepgram's
0.35 s p99 time-to-final-speech, Pipecat's wait-for-final-transcript safety
net is off — that warning in the log is expected here, not a
misconfiguration, because after 0.7 s of silence the transcript has had
twice the p99 to arrive. The better answer is smart-turn detection: an ML
model that judges whether the caller is *finished* rather than timing
silence, which would let the value drop back to 0.2 s. That needs
`onnxruntime` and a model download, so it is a deliberate next step rather
than a default.

**Strict vertical scoping vs. a generic prompt.** The prompt tells the model
the rules in words, and `app/scoping.py` enforces them in code. Both layers
exist because they fail differently: a prompt-only agent will eventually
book a solar install for a sufficiently persistent caller, and a
validation-only agent will refuse things without being able to explain why.
Validation **fails closed** — an unrecognised job type is refused rather
than defaulted to "general service", which costs a turn when the model
phrases something unexpectedly but means the enum cannot be talked around.
The cost of strictness is real: this agent cannot help a commercial caller
at all, and a generic prompt would at least take a message.

One finding worth generalising: the deflection path originally declined
politely but never logged the lead, while the safety path fired its tool
reliably. The structural difference was that safety was a **numbered
procedure with the tool call as step 1** and deflection was prose. Rewriting
deflection the same way fixed it. Where a tool call is mandatory, make it a
numbered step, not a request.

**US A2P 10DLC.** `ENABLE_SMS_CONFIRMATION` defaults to `false`. Sending
application-to-person SMS from a US long code requires 10DLC brand and
campaign registration; unregistered traffic is silently filtered by carriers
(Twilio error 30034), so a confirmation that appears to send simply never
arrives. With the flag off, the exact message body is written to the call
record instead, which keeps the copy reviewable before registration
completes. Turning this on in production means registering first, and
budgeting for the review period.

---

## Project layout

| File | Responsibility |
|---|---|
| `app/server.py` | FastAPI: `/health`, `/twiml`, `/ws` |
| `app/bot.py` | The Pipecat pipeline for one call |
| `app/config.py` | The only module that reads `os.environ` |
| `app/prompts.py` | System prompt, with the current date injected |
| `app/scoping.py` | What the shop does and does not do, in code |
| `app/tools.py` | The four functions the model may call |
| `app/calendar_client.py` | Calendar interface + local JSON backend |
| `app/google_calendar.py` | Google Calendar backend |
| `app/call_log.py` | The per-call JSON record |
| `app/observers.py` | Transcript and latency capture, beside the pipeline |
| `app/venice_llm.py` | Venice's divergences from the OpenAI API |
| `app/sms.py` | Confirmation SMS, behind the 10DLC flag |
| `scripts/replay.py` | Replays whole calls offline against the real model |

---

## Known limitations

- **`logs/` and `data/` are local files.** Fine for one process; a second
  instance would need a real datastore. `LocalJsonCalendar` re-checks for
  collisions under the same read it writes from, but that is single-process
  safety, not distributed locking.
- **Google Calendar pagination is not handled.** A day holding more than 50
  events would under-report what is booked. A day holds four windows, so
  this is a documented bound rather than a live risk.
- **No call recording or consent flow.** Two-party-consent states need one
  before recording audio.
- **The tunnel is a development convenience.** Production needs a stable
  host and Twilio request signature validation on `/twiml`, which is not
  implemented here.
