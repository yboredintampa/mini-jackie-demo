"""The two HTTP surfaces Twilio talks to.

Only /health and /twiml are covered here. /ws needs a real media stream, and
the pipeline behind it is exercised by the scripted call harness instead.

/twiml earns its tests: it is publicly reachable over the tunnel, it echoes
request data into an XML document, and it already shipped one silent bug
where a missing dependency cost caller ID on every single call.
"""

from __future__ import annotations

from xml.etree import ElementTree

import pytest
from fastapi.testclient import TestClient

from app.server import app


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def stream_element(xml: str):
    root = ElementTree.fromstring(xml)
    stream = root.find("./Connect/Stream")
    assert stream is not None, f"no <Connect><Stream> in: {xml}"
    return stream


class TestHealth:
    def test_it_reports_the_live_configuration(self, client):
        # This is the one endpoint a human hits to see what is actually
        # running, so it names the model and the calendar backend in use.
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["business"]
        assert body["llm_model"]
        assert body["calendar"] in ("LocalJsonCalendar", "GoogleCalendarClient")

    def test_it_exposes_no_secrets(self, client):
        # A public health endpoint must not leak credentials.
        text = client.get("/health").text.lower()
        for forbidden in ("key", "token", "secret", "password", "sid"):
            assert forbidden not in text


class TestTwiml:
    def test_it_returns_parseable_twiml(self, client):
        response = client.post("/twiml", data={"CallSid": "CAtest", "From": "+18135550142"})
        assert response.status_code == 200
        root = ElementTree.fromstring(response.text)
        assert root.tag == "Response"

    def test_it_connects_rather_than_starts_the_stream(self, client):
        # <Start> gives a one-way stream. Bidirectional audio needs <Connect>,
        # and getting this wrong produces a call where the bot cannot be heard.
        response = client.post("/twiml", data={"From": "+18135550142"})
        root = ElementTree.fromstring(response.text)
        assert root.find("./Connect/Stream") is not None
        assert root.find("./Start") is None

    def test_the_stream_url_is_an_absolute_wss_url(self, client):
        response = client.post("/twiml", data={"From": "+18135550142"})
        url = stream_element(response.text).attrib["url"]
        assert url.startswith("wss://")
        assert url.endswith("/ws")

    def test_the_tunnel_host_is_honoured(self, client):
        # Behind ngrok the Host header is the tunnel's, so the stream URL has
        # to follow it or Twilio dials back to localhost.
        response = client.post(
            "/twiml",
            data={"From": "+18135550142"},
            headers={"x-forwarded-host": "example.ngrok-free.dev"},
        )
        url = stream_element(response.text).attrib["url"]
        assert url == "wss://example.ngrok-free.dev/ws"

    def test_caller_id_is_passed_through(self, client):
        # The media stream carries no caller ID, so it rides as a Stream
        # parameter. Losing it means asking callers to recite their own number.
        response = client.post("/twiml", data={"From": "+18135550142"})
        parameter = stream_element(response.text).find("./Parameter")
        assert parameter is not None
        assert parameter.attrib["name"] == "from_number"
        assert parameter.attrib["value"] == "+18135550142"

    def test_a_get_still_answers(self, client):
        # Twilio can be configured with either verb; a 405 here is a dead line.
        response = client.get("/twiml")
        assert response.status_code == 200
        assert stream_element(response.text) is not None

    def test_a_missing_from_field_is_not_fatal(self, client):
        response = client.post("/twiml", data={"CallSid": "CAtest"})
        assert response.status_code == 200
        parameter = stream_element(response.text).find("./Parameter")
        assert parameter.attrib["value"] == ""

    def test_an_empty_body_is_not_fatal(self, client):
        # Whatever arrives, the call must still be bridged.
        response = client.post("/twiml", content=b"", headers={"content-type": "text/plain"})
        assert response.status_code == 200
        assert stream_element(response.text) is not None


class TestTwimlInjection:
    """/twiml is public over the tunnel and echoes request data into XML."""

    @pytest.mark.parametrize(
        "hostile",
        [
            '"/><Say>owned</Say><Stream url="wss://x/ws',
            "+1813555<>&'\"0142",
            "<!--",
            "&entity;",
        ],
    )
    def test_a_hostile_from_value_cannot_break_the_document(self, client, hostile):
        response = client.post("/twiml", data={"From": hostile})
        # The response must still be well-formed XML with exactly the verbs
        # we intended - no injected <Say>, no second <Stream>.
        root = ElementTree.fromstring(response.text)
        assert root.tag == "Response"
        assert len(root.findall("./Connect/Stream")) == 1
        assert root.find(".//Say") is None

    def test_a_hostile_from_value_does_not_reach_the_parameter(self, client):
        response = client.post("/twiml", data={"From": '"/><Say>owned</Say>'})
        value = stream_element(response.text).find("./Parameter").attrib["value"]
        assert "<" not in value
        assert ">" not in value


class TestSanitizeCallerId:
    """Unit coverage for the sanitizer, independent of the endpoint."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("+18135550142", "+18135550142"),
            ("8135550142", "8135550142"),
            ("+1 (813) 555-0142", "+18135550142"),
            ("", ""),
            ("anonymous", ""),
            ('"/><Say>owned</Say>', ""),
            ("&entity;", ""),
            ("<!--", ""),
        ],
    )
    def test_it_keeps_numbers_and_drops_everything_else(self, raw, expected):
        from app.server import sanitize_caller_id

        assert sanitize_caller_id(raw) == expected

    def test_the_result_is_always_xml_attribute_safe(self):
        from app.server import sanitize_caller_id

        for raw in ('"', "<", ">", "&", "'", "\n", "+1<script>813"):
            assert set(sanitize_caller_id(raw)) <= set("+0123456789")
