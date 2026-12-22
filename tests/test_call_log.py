"""The per-call JSON record.

This is the observability deliverable: one file per call holding the
transcript, every tool call and its result, the outcome, and the response
latencies. It is what you read after a call went wrong.

Two properties matter more than the contents. It must never raise, because a
logging failure must not drop a live call. And the outcome must not be
downgraded once an emergency has been flagged.
"""

from __future__ import annotations

import json

from app.call_log import CallRecord, Outcome


def a_record(tmp_path, **overrides) -> CallRecord:
    fields = {
        "call_sid": "CAtest00000000000000000000000001",
        "from_number": "+18135550142",
        "log_dir": tmp_path / "calls",
    }
    fields.update(overrides)
    return CallRecord(**fields)


class TestTranscript:
    def test_turns_are_recorded_in_order(self, tmp_path):
        record = a_record(tmp_path)
        record.add_turn("assistant", "Thanks for calling Bayline Electrical.")
        record.add_turn("user", "I need an EV charger installed.")
        assert [t["text"] for t in record.transcript] == [
            "Thanks for calling Bayline Electrical.",
            "I need an EV charger installed.",
        ]

    def test_tool_calls_keep_arguments_and_results(self, tmp_path):
        record = a_record(tmp_path)
        record.add_tool_call("check_availability", {"date": "2027-01-04"}, result={"ok": True})
        entry = record.tool_calls[0]
        assert entry["name"] == "check_availability"
        assert entry["arguments"] == {"date": "2027-01-04"}
        assert entry["result"] == {"ok": True}

    def test_a_failed_tool_call_records_the_error(self, tmp_path):
        record = a_record(tmp_path)
        record.add_tool_call("book_appointment", {"start_iso": "nonsense"}, error="bad time")
        assert record.tool_calls[0]["error"] == "bad time"

    def test_errors_are_recorded_with_their_source(self, tmp_path):
        record = a_record(tmp_path)
        record.add_error("tts", "websocket closed")
        assert record.errors[0]["where"] == "tts"
        assert "websocket" in record.errors[0]["message"]


class TestOutcome:
    def test_it_starts_incomplete(self, tmp_path):
        # A call that drops before anything is decided is incomplete, which
        # is the honest default.
        assert a_record(tmp_path).outcome is Outcome.INCOMPLETE

    def test_it_can_be_set(self, tmp_path):
        record = a_record(tmp_path)
        record.set_outcome(Outcome.BOOKED)
        assert record.outcome is Outcome.BOOKED

    def test_an_emergency_is_never_downgraded(self, tmp_path):
        # Triage fired, so this call is an emergency however it ended.
        record = a_record(tmp_path)
        record.set_outcome(Outcome.EMERGENCY)
        record.set_outcome(Outcome.BOOKED)
        record.set_outcome(Outcome.DISQUALIFIED)
        record.set_outcome(Outcome.INCOMPLETE)
        assert record.outcome is Outcome.EMERGENCY

    def test_an_emergency_can_still_be_reaffirmed(self, tmp_path):
        record = a_record(tmp_path)
        record.set_outcome(Outcome.EMERGENCY)
        record.set_outcome(Outcome.EMERGENCY)
        assert record.outcome is Outcome.EMERGENCY

    def test_other_outcomes_overwrite_each_other(self, tmp_path):
        record = a_record(tmp_path)
        record.set_outcome(Outcome.INCOMPLETE)
        record.set_outcome(Outcome.BOOKED)
        assert record.outcome is Outcome.BOOKED


class TestLatency:
    def test_no_turns_means_no_median(self, tmp_path):
        assert a_record(tmp_path).median_response_ms() is None

    def test_a_turn_is_timed(self, tmp_path):
        record = a_record(tmp_path)
        record.mark_user_stopped()
        record.mark_bot_started()
        assert len(record.latencies_ms) == 1
        assert record.latencies_ms[0]["response_ms"] >= 0

    def test_a_reply_with_no_preceding_turn_is_ignored(self, tmp_path):
        # The greeting is spoken before the caller has said anything, so
        # there is no clock running. It must not be timed as a 0ms response.
        record = a_record(tmp_path)
        record.mark_bot_started()
        assert record.latencies_ms == []

    def test_the_median_is_the_middle_value(self, tmp_path):
        record = a_record(tmp_path)
        for ms in (100, 900, 500):
            record.latencies_ms.append({"at": "x", "response_ms": ms})
        assert record.median_response_ms() == 500


class TestPersistence:
    def test_the_record_lands_on_disk(self, tmp_path):
        record = a_record(tmp_path)
        record.add_turn("user", "hello")
        record.finish()
        assert record.path.exists()

    def test_the_written_json_holds_the_whole_call(self, tmp_path):
        record = a_record(tmp_path)
        record.add_turn("assistant", "Thanks for calling.")
        record.add_tool_call("flag_safety_emergency", {"address": "77 Spark Lane"}, result={"ok": True})
        record.set_outcome(Outcome.EMERGENCY)
        record.finish()

        written = json.loads(record.path.read_text(encoding="utf-8"))
        assert written["outcome"] == "emergency"
        assert written["from_number"] == "+18135550142"
        assert written["transcript"][0]["text"] == "Thanks for calling."
        assert written["tool_calls"][0]["name"] == "flag_safety_emergency"
        assert written["ended_at"]

    def test_the_file_is_named_for_the_call(self, tmp_path):
        record = a_record(tmp_path)
        record.flush()
        assert record.path.name == "CAtest00000000000000000000000001.json"

    def test_no_temp_file_is_left_behind(self, tmp_path):
        # Writes are temp-file-then-replace so a killed process cannot leave
        # a half-written record.
        record = a_record(tmp_path)
        record.finish()
        assert list(record.log_dir.glob("*.tmp")) == []


class TestFilenameSafety:
    """call_sid comes from Twilio and lands in a filename."""

    def test_path_traversal_is_stripped(self, tmp_path):
        record = a_record(tmp_path, call_sid="../../../etc/passwd")
        assert record.path.parent == record.log_dir
        assert "/" not in record.path.name
        assert ".." not in record.path.name

    def test_a_windows_traversal_is_stripped(self, tmp_path):
        record = a_record(tmp_path, call_sid=r"..\..\windows\system32\config")
        assert record.path.parent == record.log_dir
        assert "\\" not in record.path.name

    def test_an_empty_sid_still_produces_a_file(self, tmp_path):
        record = a_record(tmp_path, call_sid="")
        assert record.path.name == "unknown.json"

    def test_a_sid_of_only_punctuation_produces_a_file(self, tmp_path):
        record = a_record(tmp_path, call_sid="../..")
        assert record.path.name == "unknown.json"

    def test_a_sanitised_record_still_writes(self, tmp_path):
        record = a_record(tmp_path, call_sid="../../../etc/passwd")
        record.finish()
        assert record.path.exists()
        assert record.path.parent == record.log_dir


class TestLoggingNeverBreaksTheCall:
    def test_an_unwritable_directory_is_survived(self, tmp_path):
        # A file where the log directory should be makes mkdir fail. The
        # record must swallow it: a logging failure must not drop the call.
        blocked = tmp_path / "calls"
        blocked.write_text("I am a file, not a directory", encoding="utf-8")
        record = a_record(tmp_path)
        record.add_turn("user", "hello")
        record.set_outcome(Outcome.BOOKED)
        record.finish()  # must not raise
        assert record.outcome is Outcome.BOOKED
