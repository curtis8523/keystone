"""Tests for ``vision.fallback``: failover, time budget, circuit breaker and recovery."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator, Callable
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port
from PIL import Image

from keystone import doctor, vision_failover, vlm_openvino
from keystone.app import KeystoneRuntime
from keystone.config import Config, VisionConfig, VisionFallbackConfig, load_config
from keystone.metrics import render_metrics
from keystone.vision_failover import FailoverVisionClient, WindowClosedError, create_vision_client
from keystone.vlm import CameraNotAllowedError, VisionClient
from keystone.vlm_openvino import OpenVinoCaptioner, _Cancelled
from keystone.worker import _VlmGate

_buffer = BytesIO()
Image.new("RGB", (64, 36), (80, 90, 100)).save(_buffer, format="JPEG")
JPEG = _buffer.getvalue()


class Backend:
    """A vision server that answers in both API styles and can be broken in different ways."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.status = 200
        self.delay = 0.0
        self.answer = json.dumps({"description": f"Seen by {name}.", "tags": [], "subjects": []})
        self.models = [name]
        self.list_status = 200
        self.captions = 0
        self.probes = 0
        self.keys: list[str | None] = []
        self.url = ""

    async def chat(self, request: web.Request) -> web.Response:
        self.captions += 1
        self.keys.append(request.headers.get("Authorization"))
        await request.read()
        await asyncio.sleep(self.delay)
        if self.status != 200:
            return web.Response(status=self.status, text="Can't process 'private request'")
        message = {"content": self.answer}
        return web.json_response({"message": message, "choices": [{"message": message}]})

    async def list_models(self, request: web.Request) -> web.Response:
        self.probes += 1
        self.keys.append(request.headers.get("Authorization"))
        if self.list_status == 0:  # drop the connection
            assert request.transport is not None
            request.transport.close()
        return web.json_response(
            {"models": [{"name": m} for m in self.models], "data": [{"id": m} for m in self.models]},
            status=self.list_status or 200,
        )


@pytest.fixture
async def backends() -> AsyncIterator[tuple[Backend, Backend]]:
    pair = Backend("primary-model"), Backend("fallback-model")
    servers = []
    for backend in pair:
        app = web.Application()
        for path in ("/api/chat", "/v1/chat/completions"):
            app.router.add_post(path, backend.chat)
        for path in ("/api/tags", "/v1/models"):
            app.router.add_get(path, backend.list_models)
        server = TestServer(app)
        await server.start_server()
        backend.url = str(server.make_url("")).rstrip("/")
        servers.append(server)
    yield pair
    for server in servers:
        await server.close()


@pytest.fixture(autouse=True)
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vision_failover, "RETRY_BASE_S", 0.05)
    monkeypatch.setattr(vision_failover, "RETRY_MAX_S", 0.2)


def _config(primary: Backend, fallback: Backend, **options: Any) -> VisionConfig:
    return VisionConfig(**{
        "provider": "ollama", "base_url": primary.url, "model": primary.name,
        "fallback": VisionFallbackConfig(
            provider="openai-compatible", base_url=fallback.url, model=fallback.name
        ),
    } | options)


@pytest.fixture
async def client(backends: tuple[Backend, Backend]) -> AsyncIterator[FailoverVisionClient]:
    client = create_vision_client(_config(*backends, timeout_seconds=2.0))
    assert isinstance(client, FailoverVisionClient)
    yield client
    await client.close()


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0.01)


def _no_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a backend down for the whole test."""
    monkeypatch.setattr(vision_failover, "RETRY_BASE_S", 60.0)
    monkeypatch.setattr(vision_failover, "RETRY_MAX_S", 900.0)


# ---------------------------------------------------------------------------
# Failover
# ---------------------------------------------------------------------------


async def test_healthy_primary_answers_alone(client, backends):
    primary, fallback = backends
    result = await client.describe([JPEG])
    assert result.description == "Seen by primary-model."
    assert result.answered_by == {"role": "primary", "provider": "ollama", "model": "primary-model"}
    assert (primary.captions, fallback.captions) == (1, 0)


@pytest.mark.parametrize("status", [401, 404, 429, 500, 503])
async def test_primary_error_falls_back_and_later_captions_skip_it(client, backends, monkeypatch, status):
    _no_retry(monkeypatch)
    primary, fallback = backends
    primary.status = status
    result = await client.describe([JPEG])
    assert result.description == "Seen by fallback-model."
    assert result.answered_by["role"] == "fallback"
    await client.describe([JPEG])
    assert (primary.captions, fallback.captions) == (1, 2)

    state = client.status()
    assert state["primary"]["down"] and f"HTTP {status}" in state["primary"]["lastError"]
    assert state["primary"]["retryAt"] is None or state["primary"]["retryAt"] > time.time() * 1000
    assert not state["fallback"]["down"] and state["fallback"]["captions"] == 2
    assert client.ready and client.last_error is None


async def test_unreachable_primary_falls_back(backends, monkeypatch):
    _no_retry(monkeypatch)
    client = create_vision_client(_config(*backends, base_url=f"http://127.0.0.1:{unused_port()}"))
    try:
        assert (await client.describe([JPEG])).answered_by["role"] == "fallback"
        assert client.primary.down
    finally:
        await client.close()


async def test_primary_timeout_leaves_time_for_the_fallback(client, backends, monkeypatch):
    _no_retry(monkeypatch)
    backends[0].delay = 30
    started = time.monotonic()
    result = await client.describe([JPEG])
    assert result.answered_by["role"] == "fallback"
    assert 0.9 < time.monotonic() - started < 2.0  # both attempts fit in vision.timeout_seconds
    assert client.primary.down and "no answer within" in client.primary.last_error


UNUSABLE_ANSWERS = [
    "", "<think>A person", '{"description": "Person at the', '```json\n{"description": "Person',
    'Here is the JSON: {"description": "Person', "{}", '{"description": "", "tags": ["lowercase"]}', "[]", "null",
    '{"tags": "person"}', '{"tags": {"person": 1}}', '{"tags": 5}', '{"tags": [true, " "]}',
    '{"description": true}', '{"description": ["A person"]}', '{"description": {"text": "A person"}}',
]


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
async def test_unusable_answer_falls_back_for_this_request_only(client, backends, answer):
    primary, _ = backends
    primary.answer = answer
    assert (await client.describe([JPEG])).answered_by["role"] == "fallback"
    assert not client.primary.down and client.primary.last_error
    await client.describe([JPEG])
    assert primary.captions == 2


async def test_rejected_request_does_not_mark_the_primary_down(client, backends):
    backends[0].status = 400
    assert (await client.describe([JPEG])).answered_by["role"] == "fallback"
    assert not client.primary.down


@pytest.mark.parametrize("answer", UNUSABLE_ANSWERS)
async def test_unusable_fallback_answer_is_not_a_caption(client, backends, answer):
    backends[0].answer = backends[1].answer = answer
    with pytest.raises(RuntimeError, match=r"primary .* Vision model returned .* fallback .* Vision model returned"):
        await client.describe([JPEG])
    assert client.primary.captions == client.fallback.captions == 0


@pytest.mark.parametrize("answer", ["A dog crosses the driveway.", "A van marked {ACME} parks [left bay]."])
@pytest.mark.parametrize("role", ["primary", "fallback"])
async def test_plain_text_answers_stay_usable(client, backends, answer, role):
    backends[0].answer = answer if role == "primary" else ""
    backends[1].answer = answer
    result = await client.describe([JPEG])
    assert (result.description, result.answered_by["role"]) == (answer, role)


async def test_tags_replace_a_description_that_is_not_text(client, backends):
    backends[0].answer = '{"description": true, "tags": ["person", 5]}'
    result = await client.describe([JPEG])
    assert (result.description, result.tags, result.answered_by["role"]) == ("person", ["person"], "primary")


async def test_server_error_text_stays_out_of_status_logs_and_errors(client, backends, monkeypatch, caplog):
    _no_retry(monkeypatch)
    caplog.set_level(logging.DEBUG)
    backends[0].status = 500
    await client.describe([JPEG])
    assert client.status()["primary"]["lastError"] == "Ollama HTTP 500"
    backends[1].status = 400
    with pytest.raises(RuntimeError) as error:
        await client.describe([JPEG])
    assert error.value.__cause__ is None and error.value.__context__ is None
    assert "private request" not in json.dumps(client.status()) + caplog.text + str(error.value)


async def test_both_down_reports_both_errors_and_keeps_trying(client, backends, monkeypatch):
    _no_retry(monkeypatch)
    primary, fallback = backends
    primary.status = fallback.status = 500
    with pytest.raises(RuntimeError, match=r"primary \(ollama primary-model\).*HTTP 500.*fallback \(.*HTTP 500"):
        await client.describe([JPEG])
    assert not client.ready and "HTTP 500" in client.last_error

    # With nothing else to ask, a caption still tries both, so it finds a server that came back.
    primary.status = 200
    assert (await client.describe([JPEG])).answered_by["role"] == "primary"
    assert not client.primary.down and client.ready


async def test_primary_marked_down_is_the_last_resort_when_the_fallback_fails(client, backends, monkeypatch):
    _no_retry(monkeypatch)
    primary, fallback = backends
    primary.status = 500
    await client.describe([JPEG])
    primary.status, fallback.status = 200, 500
    assert (await client.describe([JPEG])).answered_by["role"] == "primary"


async def test_cancelling_a_caption_is_not_a_failure(client, backends):
    backends[0].delay = 30
    task = asyncio.create_task(client.describe([JPEG]))
    await _until(lambda: backends[0].captions == 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not client.primary.down and backends[1].captions == 0


async def test_camera_filter_applies_to_both(backends):
    client = create_vision_client(_config(*backends, allowed_cameras=["front"]))
    try:
        with pytest.raises(CameraNotAllowedError):
            await client.describe([JPEG], camera_id="back")
        assert backends[0].captions == backends[1].captions == 0
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Time budget
# ---------------------------------------------------------------------------


async def test_primary_gets_the_time_the_fallback_does_not_need(backends):
    client = create_vision_client(_config(*backends, timeout_seconds=75))
    try:
        # Nothing is known about the fallback yet, so the time is halved.
        assert client._limit(client.primary, 75, True) == 37.5
        client.fallback.succeeded(4.0)
        assert client._limit(client.primary, 75, True) == 60
        client.fallback.succeeded(24.0)
        assert client._limit(client.primary, 75, True) == 45
        # A fallback that is down gets nothing, unless the primary is down too.
        client.fallback.failed("HTTP 500", outage=True)
        assert client._limit(client.primary, 75, True) == 75
        client.primary.failed("HTTP 500", outage=True)
        assert client._limit(client.primary, 75, True) == 60
        client.fallback.client.config.timeout_seconds = 20
        assert client._limit(client.fallback, 75, False) == 20
    finally:
        await client.close()


@pytest.mark.parametrize("marked_down", [True, False])
async def test_slow_primary_gets_all_the_time_when_the_fallback_cannot_load(
    backends, tmp_path, monkeypatch, marked_down
):
    _no_retry(monkeypatch)
    monkeypatch.setattr(OpenVinoCaptioner, "_load_sync", lambda self: setattr(self, "state", "failed"))
    client = _local_fallback(backends[0], tmp_path)
    client.config.timeout_seconds = 1.5
    backends[0].delay = 0.9  # more than half
    try:
        if marked_down:
            await client.prepare()
        assert client.fallback.down == marked_down
        for _ in range(2):
            assert (await client.describe([JPEG])).answered_by["role"] == "primary"
        assert not client.primary.down
    finally:
        await client.close()


async def test_fallback_that_is_down_still_gets_a_try_when_the_primary_fails_early(client, backends, monkeypatch):
    _no_retry(monkeypatch)
    client.fallback.failed("HTTP 500", outage=True)
    backends[0].status = 500
    assert (await client.describe([JPEG])).answered_by["role"] == "fallback"
    assert client.primary.down and not client.fallback.down


async def test_short_protect_window_does_not_mark_the_primary_down(backends, monkeypatch):
    monkeypatch.setattr(vision_failover, "_CALLBACK_HEADROOM_S", 0.4)
    backends[0].delay = 30
    client = create_vision_client(_config(*backends, timeout_seconds=75))
    started = time.monotonic()
    try:
        result = await client.describe([JPEG], deadline=started + 1.4)
        assert result.answered_by["role"] == "fallback" and not client.primary.down
        assert time.monotonic() - started < 1.0  # leaves time for the callback
    finally:
        await client.close()


async def test_fallback_alone_stays_within_the_protect_window(client, backends, monkeypatch):
    _no_retry(monkeypatch)
    monkeypatch.setattr(vision_failover, "_CALLBACK_HEADROOM_S", 0.4)
    client.primary.failed("HTTP 500", outage=True)
    backends[1].delay = 30
    started = time.monotonic()
    with pytest.raises(WindowClosedError, match="no answer within"):
        await client.describe([JPEG], deadline=started + 1.0)
    assert time.monotonic() - started < 1.0
    assert backends[0].captions == 0 and not client.fallback.down


async def test_caption_that_misses_the_window_is_tried_again_for_local_history(client, backends, monkeypatch):
    _no_retry(monkeypatch)
    monkeypatch.setattr(vision_failover, "_CALLBACK_HEADROOM_S", 0.0)
    client.primary.failed("HTTP 500", outage=True)
    backends[1].delay = 0.6
    result = await client.describe([JPEG], deadline=time.monotonic() + 0.3, late=True)
    assert result.answered_by["role"] == "fallback" and backends[1].captions == 2


@pytest.mark.parametrize("late", [True, False])
async def test_short_window_is_used_before_a_late_try(backends, late):
    backends[0].delay = 30
    client = create_vision_client(_config(*backends, timeout_seconds=75))
    deadline = time.monotonic() + 3.0  # 1 s without the callback's 2 s
    try:
        result = await client.describe([JPEG], deadline=deadline, late=late)
        assert result.answered_by["role"] == "fallback" and time.monotonic() < deadline - 2.0
        assert (backends[0].captions, backends[1].captions) == (1, 1) and not client.primary.down
    finally:
        await client.close()


async def test_closed_window_only_leaves_a_late_caption(client, backends):
    with pytest.raises(WindowClosedError, match="no time left"):
        await client.describe([JPEG], deadline=time.monotonic() + 1)
    assert backends[0].captions == backends[1].captions == 0 and client.ready
    result = await client.describe([JPEG], deadline=time.monotonic() - 1, late=True)
    assert result.answered_by["role"] == "primary" and backends[0].captions == 1


# ---------------------------------------------------------------------------
# Recovery
# ---------------------------------------------------------------------------


async def test_primary_returns_after_a_background_check(client, backends):
    primary, _ = backends
    primary.status, primary.list_status = 500, 0
    await client.describe([JPEG])
    await _until(lambda: primary.probes >= 3)
    assert client.primary.down and primary.captions == 1  # checks never cost a caption

    primary.status = primary.list_status = 200
    await _until(lambda: not client.primary.down)
    assert (await client.describe([JPEG])).answered_by["role"] == "primary"
    assert client.primary.last_error is None and client.primary.retry_at is None


async def test_checks_continue_far_past_the_longest_delay(client, backends, monkeypatch):
    monkeypatch.setattr(vision_failover, "RETRY_BASE_S", 0.001)
    monkeypatch.setattr(vision_failover, "RETRY_MAX_S", 0.002)
    primary, _ = backends
    primary.status, primary.list_status = 500, 0
    await client.describe([JPEG])
    await _until(lambda: primary.probes >= 40)
    assert client.primary.down
    primary.status = primary.list_status = 200
    await _until(lambda: not client.primary.down)


async def test_retry_delay_doubles_until_a_caption_succeeds(client, monkeypatch):
    _no_retry(monkeypatch)
    primary = client.primary
    delays = []
    for _ in range(6):
        primary.failed("still broken", outage=True)
        delays.append(primary._retry_delay())
        primary._stop_recovery()
        primary._mark_up()  # a check passed, but no caption has
    assert delays == [60, 120, 240, 480, 900, 900]
    primary.succeeded(1.0)
    primary.failed("broken again", outage=True)
    assert primary._retry_delay() == 60


async def test_primary_waits_until_its_model_is_listed(client, backends, monkeypatch):
    monkeypatch.setattr(vision_failover, "RETRY_MAX_S", 60.0)
    primary, _ = backends
    primary.status, primary.models = 404, ["another-model"]
    await client.describe([JPEG])
    await _until(lambda: "no longer lists primary-model" in client.primary.last_error)
    assert client.primary.down
    primary.status, primary.models = 200, ["primary-model"]
    await _until(lambda: not client.primary.down)


@pytest.mark.parametrize(("models", "list_status"), [
    ([], 200), (["primary-model"], 403), (["primary-model"], 404), (["primary-model"], 500),
])
async def test_inconclusive_checks_end_with_one_trial_caption(client, backends, models, list_status):
    primary, fallback = backends
    primary.status, primary.models, primary.list_status = 500, models, list_status
    await client.describe([JPEG])
    await _until(lambda: client.primary.trial)
    assert primary.probes >= 3  # only after the longest delay
    assert client.primary.down and client.primary.retry_at is None

    # Only one of three concurrent captions tries it, and a failure starts the wait again.
    await asyncio.gather(*(client.describe([JPEG]) for _ in range(3)))
    assert (primary.captions, fallback.captions) == (2, 4)
    assert client.primary.down and not client.primary.trial

    await _until(lambda: client.primary.trial)
    primary.status, primary.delay = 200, 0.1
    results = await asyncio.gather(*(client.describe([JPEG]) for _ in range(3)))
    assert sorted(r.answered_by["role"] for r in results) == ["fallback", "fallback", "primary"]
    assert not client.primary.down
    assert (await client.describe([JPEG])).answered_by["role"] == "primary"


async def test_rejected_or_cancelled_trial_does_not_confirm_recovery(client, backends):
    primary, _ = backends
    primary.status = primary.list_status = 404
    await client.describe([JPEG])
    await _until(lambda: client.primary.trial)
    primary.status, primary.delay = 400, 30
    task = asyncio.create_task(client.describe([JPEG]))
    await _until(lambda: primary.captions == 2)
    assert not client.primary.trial
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert client.primary.down and client.primary.trial  # still open for the next caption
    primary.delay = 0
    assert (await client.describe([JPEG])).answered_by["role"] == "fallback"
    assert client.primary.down and not client.primary.trial
    await _until(lambda: client.primary.trial)


@pytest.mark.parametrize(("provider", "path"), [
    ("ollama", ""), ("ollama", "/api"), ("openai-compatible", ""), ("openai-compatible", "/v1"),
    ("openai-compatible", "/v1/chat/completions"),
])
async def test_probe_finds_the_model_list(backends, provider, path):
    backend = backends[0]
    client = VisionClient(VisionConfig(provider=provider, base_url=backend.url + path, model=backend.name))
    try:
        assert await client.probe()
        backend.models = [f"{backend.name}:latest"]
        assert await client.probe()
        backend.models = ["another-model"]
        assert not await client.probe()
        backend.list_status = 404  # no model list to check
        assert await client.probe() is None
        backend.list_status = 401
        with pytest.raises(RuntimeError, match="401"):
            await client.probe()
        assert not client.ready
        assert backend.captions == 0
    finally:
        await client.close()


MODEL_LOOKUPS = [  # an alias resolves to another ID
    ("anthropic", {"type": "model", "id": "m-20260101"}), ("gemini", {"name": "models/m-001"}),
]


@pytest.mark.parametrize(("provider", "model"), MODEL_LOOKUPS)
async def test_probe_looks_up_one_model(provider, model):
    status, body = 200, json.dumps(model)

    async def handler(_request: web.Request) -> web.Response:
        return web.Response(text=body, status=status, content_type="application/json")

    app = web.Application()
    app.router.add_get("/v1/models/m", handler)
    async with TestServer(app) as server:
        client = VisionClient(VisionConfig(
            provider=provider, base_url=str(server.make_url("/v1")), model="m", api_key="test-key"
        ))
        try:
            assert await client.probe()
            for body in ("{}", "[]", "null", "", "true", '{"error": {"message": "no"}}', '{"id": " ", "name": 5}'):
                assert await client.probe() is None, body
            body = "<html>Sign in</html>"
            with pytest.raises(ValueError):
                await client.probe()
            status = 404
            assert await client.probe() is False
        finally:
            await client.close()


@pytest.mark.parametrize("body", ["<html>Sign in</html>", "{}"])
@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
async def test_a_page_that_is_not_the_model_only_earns_one_trial(backends, provider, body):
    lookups = attempts = 0

    async def lookup(_request: web.Request) -> web.Response:
        nonlocal lookups
        lookups += 1
        return web.Response(text=body, content_type="text/html" if body.startswith("<") else "application/json")

    async def caption(_request: web.Request) -> web.Response:
        nonlocal attempts
        attempts += 1
        return web.Response(status=500)

    app = web.Application()
    app.router.add_get("/v1/models/m", lookup)
    app.router.add_post("/{path:.*}", caption)
    async with TestServer(app) as server:
        client = create_vision_client(_config(
            *backends, provider=provider, base_url=str(server.make_url("/v1")), model="m", api_key="test-key"
        ))
        try:
            await client.describe([JPEG])
            await _until(lambda: client.primary.trial)
            assert lookups >= 3 and client.primary.down
            attempts = 0
            results = await asyncio.gather(*(client.describe([JPEG]) for _ in range(3)))
            assert {r.answered_by["role"] for r in results} == {"fallback"}
            assert attempts == 1 and client.primary.down
        finally:
            await client.close()


@pytest.mark.parametrize("body", ["5", '{"models": 5}', '{"data": {"id": "primary-model"}}'])
async def test_model_list_of_another_shape_is_no_match(body):
    async def handler(_request: web.Request) -> web.Response:
        return web.Response(text=body, content_type="application/json")

    app = web.Application()
    app.router.add_get("/api/tags", handler)
    async with TestServer(app) as server:
        client = VisionClient(VisionConfig(provider="ollama", base_url=str(server.make_url("")), model="primary-model"))
        try:
            assert await client.probe() is False
        finally:
            await client.close()


# ---------------------------------------------------------------------------
# Built-in model as a backend
# ---------------------------------------------------------------------------


def _local_fallback(primary: Backend, tmp_path: Path) -> FailoverVisionClient:
    return create_vision_client(VisionConfig(
        provider="ollama", base_url=primary.url, model=primary.name,
        fallback=VisionFallbackConfig(provider="openvino", model=str(tmp_path / "exported"), frame_layout="strip"),
    ))


async def test_built_in_fallback_that_fails_to_load_is_loaded_again_later(backends, tmp_path, monkeypatch):
    loads = 0

    def load(self: OpenVinoCaptioner) -> None:
        nonlocal loads
        loads += 1
        self.state, self.last_error = ("ready", None) if loads >= 4 else ("failed", "GPU hang")

    monkeypatch.setattr(OpenVinoCaptioner, "_load_sync", load)
    client = _local_fallback(backends[0], tmp_path)
    try:
        await client.prepare()
        assert client.fallback.down and client.fallback.last_error == "GPU hang"
        assert client.ready and client.local is client.fallback.client.local
        await _until(lambda: not client.fallback.down)
        assert loads == 4 and backends[0].captions == 0
    finally:
        await client.close()


async def test_not_ready_while_the_only_backend_up_is_loading(backends, tmp_path, monkeypatch):
    _no_retry(monkeypatch)
    client = _local_fallback(backends[0], tmp_path)
    try:
        monkeypatch.setattr(client.local, "state", "loading")
        assert client.ready  # the primary answers
        client.primary.failed("HTTP 500", outage=True)
        assert not client.ready and client.last_error == "HTTP 500"
        state = client.status()["fallback"]
        assert not state["ready"] and not state["down"]
        monkeypatch.setattr(client.local, "state", "ready")
        assert client.ready and client.status()["fallback"]["ready"]
    finally:
        await client.close()


async def test_captions_wait_their_turn_for_the_built_in_model(backends, tmp_path, monkeypatch):
    _no_retry(monkeypatch)
    client = _local_fallback(backends[0], tmp_path)
    client.config.timeout_seconds = client.fallback.client.config.timeout_seconds = 0.5
    active = most = 0

    async def generate(*_args: Any, **_options: Any) -> str:
        nonlocal active, most
        active += 1
        most = max(most, active)
        await asyncio.sleep(0.3)
        active -= 1
        return "A dog crosses the driveway."

    monkeypatch.setattr(client.local, "state", "ready")
    monkeypatch.setattr(client.local, "generate", generate)
    client.primary.failed("HTTP 500", outage=True)
    try:
        # The last one waits longer than timeout_seconds, which only starts with its turn.
        results = await asyncio.gather(*(client.describe([JPEG]) for _ in range(4)))
        assert {r.answered_by["role"] for r in results} == {"fallback"} and most == 1

        # Protect's window still counts, but a queue that outlasts it is no outage.
        monkeypatch.setattr(vision_failover, "_CALLBACK_HEADROOM_S", 0.0)
        first = asyncio.create_task(client.describe([JPEG]))
        await _until(lambda: active == 1)
        with pytest.raises(WindowClosedError, match="no answer within"):
            await client.describe([JPEG], deadline=time.monotonic() + 0.1)
        assert active == 1 and not client.fallback.down
        await first
    finally:
        await client.close()


class LocalModel:
    """Stands in for the pipeline on the captioner's worker thread. A cancelled run leaves when allowed."""

    def __init__(self, client: FailoverVisionClient, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started: list[str] = []
        self.active = self.most = 0
        self.finish = threading.Event()  # runs answer
        self.leave = threading.Event()  # cancelled runs stop
        self.leave.set()
        monkeypatch.setattr(client.local, "state", "ready")
        monkeypatch.setattr(client.local, "_session", object())
        monkeypatch.setattr(client.local, "_tensors", lambda images: images)
        monkeypatch.setattr(client.local, "_run", self.run)

    def run(self, _session, _system, user, _tensors, _schema, _max_tokens, cancel, **_options) -> str:
        name = next(n for n in ("first", "second", "summary") if n in user)
        self.started.append(name)
        self.active += 1
        self.most = max(self.most, self.active)
        try:
            while not self.finish.is_set():
                if cancel.wait(0.005):
                    self.leave.wait(5)
                    raise _Cancelled()
            return f"Seen by {name}."
        finally:
            self.active -= 1


@pytest.fixture
async def local_only(backends, tmp_path, monkeypatch) -> AsyncIterator[tuple[FailoverVisionClient, LocalModel]]:
    """The primary is down, so every caption needs the built-in model."""
    _no_retry(monkeypatch)
    backends[0].status = 500
    client = _local_fallback(backends[0], tmp_path)
    model = LocalModel(client, monkeypatch)
    client.primary.failed("HTTP 500", outage=True)
    yield client, model
    model.finish.set()
    model.leave.set()
    await client.close()


async def test_summary_interrupts_the_running_caption_and_passes_the_waiting_one(local_only):
    client, model = local_only
    first = asyncio.create_task(client.describe([JPEG], hint="first"))
    await _until(lambda: model.started == ["first"])
    second = asyncio.create_task(client.describe([JPEG], hint="second"))
    await asyncio.sleep(0.02)
    summary = asyncio.create_task(
        client.describe([JPEG], hint="summary", summary_only=True, deadline=time.monotonic() + 15)
    )
    await _until(lambda: "summary" in model.started)
    model.finish.set()
    assert (await summary).description == "Seen by summary."
    assert (await first).description == "Seen by first."
    assert (await second).description == "Seen by second."
    # The interrupted caption keeps its place ahead of the one that came after it.
    assert model.started == ["first", "summary", "first", "second"] and model.most == 1
    assert not client.fallback.down and client.fallback.captions == 3


async def test_summary_reaches_the_local_model_when_every_vision_slot_is_taken(local_only):
    client, model = local_only
    gate = _VlmGate(2)

    async def caption(name: str) -> str:
        async with gate.caption("cam", name) as slot:
            return (await gate.describe_caption(slot, lambda: client.describe([JPEG], hint=name))).description

    first = asyncio.create_task(caption("first"))
    await _until(lambda: model.started == ["first"])
    second = asyncio.create_task(caption("second"))  # holds the other slot, waiting for the model
    await _until(lambda: len(gate._describing) == 2)
    async with asyncio.timeout(3), gate.summary("event"):
        summary = asyncio.create_task(client.describe([JPEG], hint="summary", summary_only=True))
        await _until(lambda: "summary" in model.started)
        model.finish.set()
        assert (await summary).description == "Seen by summary."
    assert await first == "Seen by first." and await second == "Seen by second."
    assert model.most == 1 and not client.fallback.down


async def test_summaries_wait_for_each_other(local_only):
    client, model = local_only
    first = asyncio.create_task(client.describe([JPEG], hint="first", summary_only=True))
    await _until(lambda: model.started == ["first"])
    second = asyncio.create_task(client.describe([JPEG], hint="second", summary_only=True))
    await asyncio.sleep(0.05)
    assert model.started == ["first"]
    model.finish.set()
    await asyncio.gather(first, second)
    assert model.started == ["first", "second"]


async def test_interrupted_caption_that_misses_the_window_is_no_outage(local_only, monkeypatch):
    monkeypatch.setattr(vision_failover, "_CALLBACK_HEADROOM_S", 0.0)
    client, model = local_only
    caption = asyncio.create_task(client.describe([JPEG], hint="first", deadline=time.monotonic() + 0.4))
    await _until(lambda: model.started == ["first"])
    summary = asyncio.create_task(client.describe([JPEG], hint="summary", summary_only=True))
    with pytest.raises(WindowClosedError):
        await caption
    assert not client.fallback.down
    model.finish.set()
    assert (await summary).description == "Seen by summary."


async def test_local_turn_lasts_until_a_cancelled_run_has_left(local_only):
    client, model = local_only
    client.fallback.client.config.timeout_seconds = 0.3
    model.leave.clear()
    first = asyncio.create_task(client.describe([JPEG], hint="first"))
    await _until(lambda: model.started == ["first"])
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first  # the caller doesn't wait for the model

    second = asyncio.create_task(client.describe([JPEG], hint="second"))
    await asyncio.sleep(0.5)  # longer than its time limit, which hasn't started
    assert not second.done() and not client.fallback.down and model.started == ["first"]
    model.finish.set()
    model.leave.set()
    assert (await second).description == "Seen by second."


async def test_stuck_local_run_gives_up_its_turn(local_only, monkeypatch):
    monkeypatch.setattr(vlm_openvino, "_HANG_GRACE_S", 0.2)
    client, model = local_only
    model.leave.clear()
    first = asyncio.create_task(client.describe([JPEG], hint="first"))
    await _until(lambda: model.started == ["first"])
    first.cancel()
    async with asyncio.timeout(3):
        with pytest.raises(RuntimeError, match="is stuck"):
            await client.describe([JPEG], hint="second")
    assert client.fallback.down


async def test_cancelled_waiters_leave_the_local_queue(local_only):
    client, model = local_only
    first = asyncio.create_task(client.describe([JPEG], hint="first"))
    await _until(lambda: model.started == ["first"])
    waiting = [
        asyncio.create_task(client.describe([JPEG], hint="second", summary_only=summary)) for summary in (False, True)
    ]
    await asyncio.sleep(0)
    for task in waiting:
        task.cancel()
    await asyncio.gather(*waiting, return_exceptions=True)
    model.finish.set()
    assert (await first).description == "Seen by first."
    assert (await client.describe([JPEG], hint="second")).description == "Seen by second."


async def test_built_in_model_is_held_to_its_own_timeout(backends, tmp_path, monkeypatch):
    _no_retry(monkeypatch)
    client = _local_fallback(backends[0], tmp_path)
    client.fallback.client.config.timeout_seconds = 0.2

    async def generate(*_args: Any, **_options: Any) -> str:
        await asyncio.sleep(30)
        return ""

    monkeypatch.setattr(client.local, "state", "ready")
    monkeypatch.setattr(client.local, "generate", generate)
    backends[0].status = 500
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="fallback .*no answer within"):
            await client.describe([JPEG])
        assert time.monotonic() - started < 2
    finally:
        await client.close()


async def test_cancelled_waits_share_one_model_load(tmp_path, monkeypatch):
    loads = 0

    def load(self: OpenVinoCaptioner) -> None:
        nonlocal loads
        loads += 1
        time.sleep(0.2)
        self.state = "ready"

    monkeypatch.setattr(OpenVinoCaptioner, "_load_sync", load)
    captioner = OpenVinoCaptioner(VisionConfig(provider="openvino", model=str(tmp_path)))
    try:
        for _ in range(3):
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.02):
                    await captioner.prepare()
        await captioner.prepare()
        assert captioner.state == "ready" and loads == 1
    finally:
        captioner.close()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def _load(tmp_path: Path, vision: str, **options: Any) -> Config:
    path = tmp_path / "config.yaml"
    path.write_text(f"state_dir: {tmp_path.as_posix()}\nvision:\n{vision}", encoding="utf-8")
    return load_config(path, **options)


FALLBACK_YAML = """\
  api_key: primary-secret
  language: French
  custom_prompt: Describe it.
  extra_body: {reasoning_effort: none}
  fallback:
    provider: OpenAI-Compatible
    base_url: http://192.0.2.30:8000/v1
    model: backup
"""


def test_fallback_config_shares_prompts_but_no_backend_settings(tmp_path):
    vision = _load(tmp_path, FALLBACK_YAML, use_env=False).vision
    fallback = vision.fallback_config()
    assert (fallback.provider, fallback.model) == ("openai-compatible", "backup")
    assert (fallback.language, fallback.custom_prompt) == ("French", "Describe it.")
    assert fallback.api_key == "" and fallback.extra_body == {}
    assert fallback.fallback_config() is None


async def test_primary_key_never_reaches_the_fallback(backends, monkeypatch):
    primary, fallback = backends
    primary.status = primary.list_status = 500
    client = create_vision_client(_config(*backends, provider="openai-compatible", api_key="primary-secret"))
    try:
        await client.describe([JPEG])
        await _until(lambda: primary.probes >= 1)
    finally:
        await client.close()
    assert set(primary.keys) == {"Bearer primary-secret"} and fallback.keys == [None]


def test_without_a_fallback_nothing_changes(tmp_path):
    vision = _load(tmp_path, "  model: m\n", use_env=False).vision
    assert vision.fallback_config() is None
    client = create_vision_client(vision)
    assert type(client) is VisionClient and not client.failover
    for provider in ("disabled", '""'):
        assert _load(tmp_path, f"  fallback: {{provider: {provider}}}\n", use_env=False).vision.fallback_config() is None
    assert _load(tmp_path, "  provider: disabled\n" + FALLBACK_YAML, use_env=False).vision.fallback_config() is None


def test_fallback_env_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_VISION_FALLBACK_PROVIDER", "ollama")
    monkeypatch.setenv("KEYSTONE_VISION_FALLBACK_BASE_URL", "http://192.0.2.31:11434")
    monkeypatch.setenv("KEYSTONE_VISION_FALLBACK_MODEL", "small")
    monkeypatch.setenv("KEYSTONE_VISION_FALLBACK_API_KEY", "env-secret")
    messages: list[tuple[int, str]] = []
    fallback = _load(tmp_path, "  model: m\n", env_messages=messages).vision.fallback
    assert (fallback.provider, fallback.base_url, fallback.model) == ("ollama", "http://192.0.2.31:11434", "small")
    text = "\n".join(message for _, message in messages)
    assert "vision.fallback.model=small" in text and "env-secret" not in text + repr(fallback)


def test_openvino_fallback_uses_model_defaults_and_one_gpu_plugin(tmp_path):
    cfg = _load(tmp_path, "  max_concurrency: 3\n  fallback: {provider: openvino}\n", use_env=False)
    fallback = cfg.vision.fallback_config()
    assert (fallback.model, fallback.frame_layout) == ("qwen3-vl-4b", "strip")
    assert fallback.model_dir == str(cfg.state_dir / "models" / "vision")
    assert cfg.vision.max_concurrency == 3 and cfg.vision.frame_layout == "separate"
    assert cfg.acceleration.openvino_onnx_backend == "openvino"


def test_openvino_fallback_without_captions_keeps_onnx_runtime(tmp_path):
    vision = "  provider: disabled\n  fallback: {provider: openvino}\n"
    assert _load(tmp_path, vision, use_env=False).acceleration.openvino_onnx_backend == "onnxruntime"


def test_built_in_fallback_problems_name_the_fallback_setting(tmp_path, capsys):
    cfg = _load(tmp_path, "  model: m\n  fallback: {provider: openvino, auto_download: false}\n", use_env=False)
    fallback = cfg.vision.fallback_config()
    doctor._report_local_vision(fallback, lambda label, _ok: print(label))
    assert "(vision.fallback.auto_download is off)" in capsys.readouterr().out
    captioner = OpenVinoCaptioner(fallback)
    try:
        with pytest.raises(RuntimeError, match=r"vision\.fallback\.auto_download is off"):
            captioner._model_path()
    finally:
        captioner.close()


@pytest.mark.parametrize(("fallback", "error"), [
    ("secret-value", "vision.fallback must be a mapping"),
    ("[{api_key: secret-value}]", "vision.fallback must be a mapping"),
    ("{model: m}", "vision.fallback.provider must be set"),
    ("{provider: olama, api_key: secret-value}", "vision.fallback.provider must be one of"),
    ("{provider: ollama, model: m}", "needs base_url and model"),
    ("{provider: ollama, base_url: 'http://192.0.2.30'}", "needs base_url and model"),
    ("{provider: openvino, frame_layout: grid}", "vision.fallback.frame_layout must be one of"),
    ("{provider: openvino, extra_body: []}", "vision.fallback.extra_body must be a mapping"),
    ("{provider: openvino, timeout_seconds: 0}", "vision.fallback.timeout_seconds must be above 0"),
])
def test_invalid_fallback_is_rejected_without_printing_it(tmp_path, fallback, error):
    with pytest.raises(ValueError, match=error) as caught:
        _load(tmp_path, f"  fallback: {fallback}\n", use_env=False)
    assert "secret-value" not in str(caught.value)


def test_two_built_in_models_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="can't be openvino"):
        _load(tmp_path, "  provider: openvino\n  fallback: {provider: openvino}\n", use_env=False)


def test_missing_fallback_key_names_the_right_setting():
    vision = VisionConfig(fallback=VisionFallbackConfig(
        provider="openai", base_url="http://192.0.2.30", model="m", api_key="${UNSET_FALLBACK_KEY}"
    ))
    with pytest.raises(ValueError, match=r"^vision\.fallback\.api_key references unset"):
        create_vision_client(vision)


# ---------------------------------------------------------------------------
# Status, metrics and doctor
# ---------------------------------------------------------------------------


async def test_status_and_metrics_show_both_backends(backends, tmp_path, monkeypatch):
    _no_retry(monkeypatch)
    config = Config(state_dir=tmp_path, vision=_config(*backends))
    runtime = KeystoneRuntime(config)
    backends[0].status = 503
    try:
        await runtime.vision.describe([JPEG])
        status = runtime.get_status()
    finally:
        await runtime.vision.close()
        await runtime.embedder.close()
        runtime.history.close()
    vision = status["vision"]
    assert vision["ready"] and vision["lastError"] is None and "local" not in vision
    assert vision["failover"]["primary"]["down"]
    assert vision["failover"]["fallback"] | {"captions": 1, "down": False, "model": "fallback-model"} == (
        vision["failover"]["fallback"]
    )
    json.dumps(vision, allow_nan=False)
    text = render_metrics(status)
    assert 'keystone_vision_answers_total{backend="fallback"} 1' in text
    assert 'keystone_vision_backend_up{backend="primary"} 0' in text
    assert 'keystone_vision_backend_up{backend="fallback"} 1' in text


def test_doctor_reports_which_backend_answers(monkeypatch, capsys):
    status = {"vision": {"failover": {
        "primary": {"captions": 7, "down": True, "lastError": "HTTP 500"},
        "fallback": {"captions": 3, "down": False, "lastError": None},
    }}}
    response = MagicMock(status=200)
    response.read.side_effect = lambda *_: json.dumps(status).encode()
    monkeypatch.setattr(doctor, "HTTPConnection", MagicMock(
        return_value=MagicMock(getresponse=MagicMock(return_value=response))
    ))
    doctor._report_vision_failover(Config())
    out = capsys.readouterr().out
    assert "primary 7, fallback 3" in out and "WARN  Vision primary is down: HTTP 500" in out
    status.clear()
    doctor._report_vision_failover(Config())
    assert "unavailable" in capsys.readouterr().out


async def test_failover_is_logged_once_per_outage(client, backends, monkeypatch, caplog):
    _no_retry(monkeypatch)
    backends[0].status = 500
    with caplog.at_level(logging.INFO, logger="keystone.vision_failover"):
        for _ in range(3):
            await client.describe([JPEG])
    assert sum("is down" in record.message for record in caplog.records) == 1


async def test_generate_json_fails_over(client, backends):
    backends[0].status = 500
    assert client.json_ready
    result = await client.generate_json(
        "Read it", [JPEG], system_prompt="", schema=None, schema_name="x", max_tokens=50, temperature=0
    )
    assert result["model"] == "fallback-model" and result["data"]["description"] == "Seen by fallback-model."


async def test_generate_json_uses_a_gemini_fallback_without_a_base_url(backends, monkeypatch):
    client = create_vision_client(VisionConfig(
        provider="ollama", base_url=backends[0].url, model=backends[0].name,
        fallback=VisionFallbackConfig(provider="gemini", model="m", api_key="test-key"),
    ))
    monkeypatch.setattr(client.fallback.client, "_call_gemini", AsyncMock(return_value='{"plate": "ABC"}'))
    backends[0].status = 500
    try:
        result = await client.generate_json(
            "Read it", [JPEG], system_prompt="", schema=None, schema_name="x", max_tokens=50, temperature=0
        )
    finally:
        await client.close()
    assert result["provider"] == "gemini" and result["data"] == {"plate": "ABC"}


@pytest.mark.parametrize("url", ["http://user:url-secret@127.0.0.1:99999", "ftp://user:url-secret@127.0.0.1"])
async def test_status_hides_credentials_in_a_base_url(url):
    # aiohttp's error for a URL it can't use is the URL itself.
    client = create_vision_client(VisionConfig(
        provider="ollama", base_url=url, model="m",
        fallback=VisionFallbackConfig(provider="openai-compatible", base_url=url, model="m"),
    ))
    try:
        with pytest.raises(RuntimeError, match=r"check vision\.base_url.*check vision\.fallback\.base_url") as error:
            await client.describe([JPEG])
        assert "url-secret" not in json.dumps(client.status()) + str(error.value)
    finally:
        await client.close()
