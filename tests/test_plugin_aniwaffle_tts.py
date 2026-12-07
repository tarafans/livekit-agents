from __future__ import annotations

import asyncio
import base64
import contextlib
from collections.abc import AsyncIterator

import aiohttp
import pytest
from aiohttp import web

from livekit.agents import APIConnectOptions, APIStatusError, APITimeoutError
from livekit.agents.tts import SynthesizedAudio
from livekit.plugins import aniwaffle
from livekit.plugins.aniwaffle.tts import _MarkupFilter

from .stt_reconnect import wait_until

pytestmark = pytest.mark.unit

NO_RETRY = APIConnectOptions(max_retry=0, timeout=2.0)


class FakeAniwaffle:
    """A minimal Aniwaffle TTS API: the stream answers `stop` after `delay` seconds with
    `chunks` audio events of 20 ms each, or with `error`."""

    def __init__(
        self,
        *,
        chunks: int = 3,
        delay: float = 0.0,
        error: dict | None = None,
        handshake_status: int | None = None,
    ):
        self.chunks = chunks
        self.delay = delay
        self.error = error
        self.handshake_status = handshake_status
        self.events: list[dict] = []  # every client event, across connections
        self.closed = 0  # connections the client closed or the server finished
        self.bodies: list[dict] = []  # every POST /v1/tts body

    async def ws(self, request: web.Request) -> web.StreamResponse:
        assert request.headers["Authorization"] == "Bearer test-key"
        if self.handshake_status:
            return web.json_response({"code": "unauthorized"}, status=self.handshake_status)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        respond: asyncio.Task[None] | None = None
        channels = 1
        async for msg in ws:
            event = msg.json()
            self.events.append(event)
            if event["event"] == "start":
                channels = 2 if "stereo" in event["request"]["model"] else 1
            elif event["event"] == "stop":
                respond = asyncio.create_task(self._respond(ws, channels=channels))
        if respond:
            respond.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await respond
        self.closed += 1
        return ws

    async def _respond(self, ws: web.WebSocketResponse, *, channels: int) -> None:
        await asyncio.sleep(self.delay)
        if self.error:
            await ws.send_json({"event": "error", "request_id": "rq_1", **self.error})
        else:
            for seq in range(1, self.chunks + 1):
                audio = base64.b64encode(b"\x01\x00" * 960 * channels).decode()
                await ws.send_json(
                    {
                        "event": "audio",
                        "request_id": "rq_1",
                        "seq": seq,
                        "format": "pcm_48000",
                        "audio": audio,
                        **({"channels": 2} if channels == 2 else {}),
                    }
                )
            await ws.send_json({"event": "usage", "request_id": "rq_1", "usage": {"chars": 1}})
            await ws.send_json({"event": "finish", "request_id": "rq_1", "reason": "stop"})
        await ws.close()

    async def post(self, request: web.Request) -> web.Response:
        self.bodies.append(await request.json())
        if self.error:
            return web.json_response({"request_id": "rq_1", **self.error}, status=400)
        return web.Response(
            body=b"\x01\x00" * 48000,
            headers={"Content-Type": "audio/pcm;rate=48000;channels=1", "X-Request-Id": "rq_1"},
        )

    def texts(self) -> list[str]:
        """The stream's text and flush events, with each flush as "|"."""
        return [e.get("text", "|") for e in self.events if e["event"] in ("text", "flush")]


@contextlib.asynccontextmanager
async def serve(fake: FakeAniwaffle, **kwargs: object) -> AsyncIterator[aniwaffle.TTS]:
    app = web.Application()
    app.router.add_get("/v1/tts/stream", fake.ws)
    app.router.add_post("/v1/tts", fake.post)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    async with aiohttp.ClientSession() as session:
        tts = aniwaffle.TTS(
            api_key="test-key",
            base_url=f"http://127.0.0.1:{port}",
            http_session=session,
            **kwargs,  # type: ignore[arg-type]
        )
        try:
            yield tts
        finally:
            await tts.aclose()
            await runner.cleanup()


async def _speak(
    tts: aniwaffle.TTS, *chunks: str, conn_options: APIConnectOptions = NO_RETRY
) -> list[SynthesizedAudio]:
    stream = tts.stream(conn_options=conn_options)
    for chunk in chunks:
        stream.push_text(chunk)
    stream.end_input()
    async with stream:
        return [ev async for ev in stream]


async def test_stream_flushes_at_sentence_ends_outside_spans() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        chunks = ["<hap", "py>やった！", "本当に", "ありがとう。", "</happy>", "また明日ね。"]
        frames = await _speak(tts, *chunks)
    assert sum(ev.frame.duration for ev in frames) == pytest.approx(0.06)
    assert fake.events[0] == {
        "event": "start",
        "request": {
            "voice_id": "builtin_voice_062",
            "model": "waffle:0.1-preview",
            "output_format": "pcm_48000",
        },
    }
    # the span stays open across its two sentences, so the only flush is after it closes
    assert fake.texts() == [
        "<happy>やった！",
        "本当に",
        "ありがとう。",
        "</happy>",
        "|",
        "また明日ね。",
    ]
    assert fake.events[-1] == {"event": "stop"}


async def test_stream_closes_spans_left_open() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        await _speak(tts, "Sure. <whispering>It's a ", "secret. Don't tell")
    assert "".join(t for t in fake.texts() if t != "|") == (
        "Sure. <whispering>It's a secret. Don't tell</whispering>"
    )
    assert fake.texts().count("|") == 1  # only after "Sure. "


async def test_empty_reply_is_silent_and_sends_no_stop() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        assert await _speak(tts) == []
    assert fake.events == [{"event": "start", "request": fake.events[0]["request"]}]


async def test_interruption_closes_the_socket_without_stop() -> None:
    fake = FakeAniwaffle()
    async with serve(fake) as tts:
        stream = tts.stream(conn_options=NO_RETRY)
        stream.push_text("Half a sentence that")
        await wait_until(lambda: len(fake.events) == 2)
        await stream.aclose()
        await wait_until(lambda: fake.closed == 1)
    # text reaches the API as it arrives; closing the socket ends the request ungenerated
    assert fake.texts() == ["Half a sentence that"]
    assert {"event": "stop"} not in fake.events


async def test_stereo_model_returns_two_channels() -> None:
    fake = FakeAniwaffle()
    async with serve(fake, model="waffle:0.1-stereo-preview", sample_rate=48000) as tts:
        assert tts.num_channels == 2
        frames = await _speak(tts, "<left:near>こっちだよ。</left:near>")
    assert {ev.frame.num_channels for ev in frames} == {2}
    assert fake.texts() == ["<left:near>こっちだよ。</left:near>"]


async def test_timeout_counts_from_the_stop() -> None:
    fake = FakeAniwaffle()
    conn_options = APIConnectOptions(max_retry=0, timeout=0.03)
    async with serve(fake) as tts:
        stream = tts.stream(conn_options=conn_options)
        stream.push_text("A reply from a slow LLM.")
        await asyncio.sleep(0.07)  # a pause before the stop does not count
        stream.end_input()
        async with stream:
            assert len([ev async for ev in stream]) > 0

        fake.delay = 10.0  # the API goes silent after the stop
        with pytest.raises(APITimeoutError):
            await _speak(tts, "Hello there.", conn_options=conn_options)


@pytest.mark.parametrize(
    ("error", "status", "retryable"),
    [
        ({"code": "invalid_request", "retryable": False, "detail": "Bad tag."}, 400, False),
        ({"code": "rate_limited", "retryable": True, "retry_after_s": 2}, 429, True),
        ({"code": "provider_unavailable", "retryable": True}, 500, True),
    ],
)
async def test_stream_errors_map_to_status(error: dict, status: int, retryable: bool) -> None:
    fake = FakeAniwaffle(error=error)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
    assert (exc.value.status_code, exc.value.retryable) == (status, retryable)
    assert (exc.value.body, exc.value.request_id) == (error["code"], "rq_1")


async def test_rejected_key_fails_the_handshake() -> None:
    fake = FakeAniwaffle(handshake_status=401)
    async with serve(fake) as tts:
        with pytest.raises(APIStatusError) as exc:
            await _speak(tts, "Hello there.")
    assert (exc.value.status_code, exc.value.retryable) == (401, False)


async def test_synthesize_posts_filtered_text() -> None:
    fake = FakeAniwaffle()
    async with serve(fake, voice="my_voice", model="waffle:0.1-flash-preview") as tts:
        frame = await tts.synthesize("[笑] <happy>Hi!", conn_options=NO_RETRY).collect()
        fake.error = {"code": "invalid_voice", "retryable": False}
        with pytest.raises(APIStatusError) as exc:
            await tts.synthesize("Hello.", conn_options=NO_RETRY).collect()
    assert frame.duration == pytest.approx(1.0, abs=0.02)
    assert fake.bodies[0] == {
        "text": " <happy>Hi!</happy>",
        "voice_id": "my_voice",
        "model": "waffle:0.1-flash-preview",
        "output_format": "pcm_48000",
    }
    assert (exc.value.status_code, exc.value.body) == (400, "invalid_voice")


@pytest.mark.parametrize(
    ("text", "stereo", "expected"),
    [
        # Waffle tags are kept, other markup is removed
        (
            "<happy>Hi</happy> [laughing] [笑]<think>ok</think>",
            False,
            "<happy>Hi</happy> [laughing] ok",
        ),
        ("[face:joy]<Whispering>Psst</Whispering>", False, "<whispering>Psst</whispering>"),
        ('<expr type="expression" label="happy"/>Hi<happy/>', False, "Hi"),
        # literal markup characters are escaped
        ("1 < 2 \\ [", False, "1 \\< 2 \\\\ \\["),
        # out-of-order nesting drops the inner span, stray closers are dropped
        ("<whispering><happy>a</happy></whispering>", False, "<whispering>a</whispering>"),
        ("<happy><sad>a</sad></happy>b</sad>", False, "<happy>a</happy>b"),
        # closing an outer span closes the spans inside it; open spans are closed at the end
        (
            "<happy><whispering>a</happy> <sad>b",
            False,
            "<happy><whispering>a</whispering></happy> <sad>b</sad>",
        ),
        # position spans need Waffle Stereo
        ("<left:near>a</left:near>", False, "a"),
        (
            "<left:near><happy>a</happy></left:near>",
            True,
            "<left:near><happy>a</happy></left:near>",
        ),
    ],
)
def test_markup_filter(text: str, stereo: bool, expected: str) -> None:
    markup = _MarkupFilter(stereo=stereo)
    assert "".join(markup.push(text)) + markup.end() == expected


@pytest.mark.parametrize(
    ("text", "parts"),
    [
        ("Hi. How are you? Fine", ["Hi. ", "How are you? ", "Fine"]),
        ("It costs 3.5 dollars.", ["It costs 3.5 dollars."]),
        ("「やった！」って。次", ["「やった！」って。", "次"]),
        ("<sad>だめ。むり。</sad>うん", ["<sad>だめ。むり。</sad>", "うん"]),
    ],
)
def test_markup_filter_splits_at_sentence_ends(text: str, parts: list[str]) -> None:
    assert _MarkupFilter(stereo=False).push(text) == parts


@pytest.mark.parametrize(
    ("text", "streamed"),
    [
        # a tag split across chunks is held back until it is complete
        ("<happy>だよ。</happy>次", "<happy>だよ。</happy>|次"),
        # a "<" or "[" that cannot start a tag goes out at once, so the flush is not delayed
        ("1 < 2 だよ。次", "1 \\< 2 だよ。|次"),
        ("<3 だよ。次", "\\<3 だよ。|次"),
        ("[ " + "あ" * 32 + "。次", "\\[ " + "あ" * 32 + "。|次"),
    ],
)
def test_markup_filter_streams_in_chunks(text: str, streamed: str) -> None:
    markup = _MarkupFilter(stereo=False)
    chunks = [text[i : i + 3] for i in range(0, len(text), 3)]
    assert "".join("|".join(markup.push(chunk)) for chunk in chunks) == streamed
    assert markup.end() == ""
