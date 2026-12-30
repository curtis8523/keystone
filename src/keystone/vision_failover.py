"""``vision.fallback``: a second caption backend for when the primary one is down.

Each backend is a complete :class:`~keystone.vlm.VisionClient`, so nothing learned about one server
(or its API key) reaches the other. A backend that fails is marked down and checked again in the
background, with a delay that doubles up to 15 minutes and never gives up.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp
from keystone_perception.vlm import (
    CameraNotAllowedError,
    VisionError,
    VisionHTTPError,
    VisionResult,
)

from .config import AccelerationConfig, VisionConfig
from .vlm import VisionClient

LOG = logging.getLogger(__name__)

RETRY_BASE_S = 60.0
RETRY_MAX_S = 900.0
# Kept back for the fallback even when it usually answers faster: its model may have to load first.
_MIN_RESERVE_S = 15.0
_MIN_ATTEMPT_S = 1.0
# Protect also has to receive the caption before its window closes.
_CALLBACK_HEADROOM_S = 2.0
# Statuses that reject one request (an image too large, an unsupported field), not the server.
_REQUEST_REJECTED = frozenset({400, 413, 415, 422})


def create_vision_client(
    config: VisionConfig, *, acceleration: AccelerationConfig | None = None
) -> VisionClient | FailoverVisionClient:
    """The caption client for ``config``: a plain one, or a primary and fallback pair."""
    fallback = config.fallback_config()
    if fallback is None:
        return VisionClient(config, acceleration=acceleration)
    return FailoverVisionClient(
        VisionClient(config, acceleration=acceleration, failover=True),
        VisionClient(fallback, acceleration=acceleration, failover=True),
    )


def _is_outage(client: VisionClient, exc: Exception) -> bool:
    """Whether ``exc`` means the backend is down, rather than that it failed this one request."""
    if isinstance(exc, VisionHTTPError):
        return exc.status not in _REQUEST_REJECTED
    if isinstance(exc, aiohttp.ContentTypeError):  # a 200 that isn't JSON
        return False
    if isinstance(exc, (aiohttp.ClientError, TimeoutError)):
        return True
    return client.local is not None and not client.ready


@dataclass(order=True)
class _Place:
    """One request's place in line for the built-in model."""

    caption: bool  # AI Summaries go first
    number: int = field(default_factory=itertools.count().__next__)
    turn: asyncio.Future[None] | None = field(default=None, compare=False)
    attempt: asyncio.Timeout | None = field(default=None, compare=False)
    interrupted: bool = field(default=False, compare=False)

    def interrupt(self) -> None:
        """End its turn with a ``TimeoutError``."""
        if self.attempt is not None:
            if self.attempt.expired():
                return
            self.attempt.reschedule(asyncio.get_running_loop().time())
        self.interrupted = True


class _LocalQueue:
    """Turns for the built-in model, which answers one request at a time.

    An AI Summary has seconds to answer, so it interrupts a caption, which then tries again.
    """

    def __init__(self, local: Any) -> None:
        self._local = local
        self._waiting: list[_Place] = []
        self._current: _Place | None = None
        self._leaving = False

    @asynccontextmanager
    async def turn(self, place: _Place) -> AsyncIterator[None]:
        place.turn = asyncio.get_running_loop().create_future()
        place.attempt, place.interrupted = None, False
        self._waiting.append(place)
        self._call_next()
        if not place.caption and self._current is not None and self._current.caption:
            self._current.interrupt()
        try:
            await place.turn
            if place.interrupted:  # before it started
                raise TimeoutError
            yield
        finally:
            if self._current is not place:
                self._waiting.remove(place)
            else:
                self._current = None
                # A cancelled run holds the model until its next token.
                leaving = self._local.leaving
                if leaving is not None and not leaving.done():
                    self._leaving = True
                    leaving.add_done_callback(self._left)
                self._call_next()

    def _left(self, _leaving: asyncio.Future[str]) -> None:
        self._leaving = False
        self._call_next()

    def _call_next(self) -> None:
        if self._current is not None or self._leaving:
            return
        # A cancelled request stays in line until its task notices.
        if (place := min((p for p in self._waiting if not p.turn.done()), default=None)) is not None:
            self._waiting.remove(place)
            self._current = place
            place.turn.set_result(None)


class _Backend:
    """One vision client and its circuit breaker."""

    def __init__(self, role: str, client: VisionClient) -> None:
        self.role = role
        self.client = client
        self.down = False
        self._queue = _LocalQueue(client.local) if client.local is not None else None
        # Down, but one request may try it: the background checks can't tell whether it works.
        self.trial = False
        self.last_error: str | None = None
        self.last_error_at: int | None = None
        self.retry_at: int | None = None
        self.captions = 0
        # Outages and failed checks since the last answer. A successful check doesn't reset it: a
        # server can list its models while every caption fails, and must still back off.
        self._failures = 0
        self._seconds: deque[float] = deque(maxlen=8)
        self._recovery: asyncio.Task[None] | None = None

    @property
    def ready(self) -> bool:
        """Able to answer now: not marked down, and a built-in model is loaded."""
        return not self.down and self.client.ready

    @property
    def label(self) -> str:
        return f"{self.client.config.provider} {self.model}"

    @property
    def model(self) -> str:
        return Path(self.client.config.model).name if self.client.local is not None else self.client.config.model

    @property
    def expected_seconds(self) -> float:
        """How long an answer may take, from the slowest recent one."""
        if not self._seconds:
            return self.client.config.timeout_seconds
        return max(_MIN_RESERVE_S, 1.25 * max(self._seconds))

    def succeeded(self, seconds: float) -> None:
        self.captions += 1
        self._seconds.append(seconds)
        self._failures = 0
        self.last_error = None
        self._stop_recovery()
        if self.down:
            self._mark_up()

    def failed(self, error: str, *, outage: bool) -> None:
        self.last_error = error
        self.last_error_at = int(time.time() * 1000)
        if self._recovery is not None or not (outage or self.down):
            return
        self.down, self.trial = True, False
        self._failures += 1
        LOG.warning(
            "Vision %s (%s) is down, checking again in %.0fs: %s",
            self.role, self.label, self._retry_delay(), error,
        )
        self._recovery = asyncio.create_task(self._recover(), name=f"vision-{self.role}-recovery")

    def turn(self, place: _Place) -> AbstractAsyncContextManager[None]:
        return nullcontext() if self._queue is None else self._queue.turn(place)

    def claim_trial(self) -> bool:
        claimed, self.trial = self.trial, False
        return claimed

    def return_trial(self) -> None:
        """The request that claimed the trial ended without testing the backend."""
        self.trial = self.down and self._recovery is None

    def _retry_delay(self) -> float:
        return min(RETRY_BASE_S * 2 ** min(self._failures - 1, 10), RETRY_MAX_S)

    async def _recover(self) -> None:
        while True:
            delay = self._retry_delay()
            self.retry_at = int((time.time() + delay) * 1000)
            await asyncio.sleep(delay)
            responded, error = True, self.last_error
            try:
                listed = await self.client.probe()
                if listed is False:
                    error = f"the server no longer lists {self.model}"
            except Exception as exc:
                listed = False
                responded, error = isinstance(exc, (VisionHTTPError, ValueError)), self.describe_error(exc)
            if listed:
                self._mark_up()
                return
            # Some servers have no model list, leave models out of it, or refuse it to a key that can
            # caption. If this one at least responds, one caption at a time finds out in the end.
            if responded and delay >= RETRY_MAX_S:
                LOG.info("Vision %s (%s) may be back, trying it with the next caption", self.role, self.label)
                self.trial = True
                self.retry_at = self._recovery = None
                return
            self._failures += 1
            self.last_error = error
            self.last_error_at = int(time.time() * 1000)
            LOG.info(
                "Vision %s (%s) is still down, checking again in %.0fs: %s",
                self.role, self.label, self._retry_delay(), error,
            )

    def _mark_up(self) -> None:
        self.down = self.trial = False
        self.retry_at = self._recovery = None
        LOG.info("Vision %s (%s) is back", self.role, self.label)

    def _stop_recovery(self) -> None:
        if self._recovery is not None:
            self._recovery.cancel()
            self._recovery = None

    def describe_error(self, exc: Exception) -> str:
        """``exc`` for status and logs, without the server's own text: it can quote the private request."""
        if isinstance(exc, VisionError):
            return exc.summary
        name = type(exc).__name__
        if isinstance(exc, (aiohttp.InvalidURL, aiohttp.NonHttpUrlClientError)):
            return f"{name}: check {self.client.config.section}.base_url"
        if str(exc) and (isinstance(exc, aiohttp.ClientConnectorError) or self.client.local is not None):
            return f"{name}: {exc}"[:500]
        return name

    async def close(self) -> None:
        recovery = self._recovery
        self._stop_recovery()
        if recovery is not None:
            await asyncio.gather(recovery, return_exceptions=True)
        await self.client.close()

    def status(self) -> dict[str, Any]:
        config, local = self.client.config, self.client.local
        return {
            "provider": config.provider,
            "model": self.model,
            "ready": self.ready,
            "down": self.down,
            "lastError": self.last_error,
            "lastErrorAt": self.last_error_at,
            "retryAt": self.retry_at,
            "captions": self.captions,
            **({"local": local.status()} if local is not None else {}),
        }


class WindowClosedError(RuntimeError):
    """No backend answered, and Protect's window left one of them less than its usual time."""


class FailoverVisionClient:
    """Two vision clients behind the interface of one.

    ``vision.timeout_seconds`` covers a whole caption. The primary gets that time (or what is left
    of Protect's window) minus what the fallback is expected to need.
    """

    def __init__(self, primary: VisionClient, fallback: VisionClient) -> None:
        self.config = primary.config
        self.primary = _Backend("primary", primary)
        self.fallback = _Backend("fallback", fallback)
        self._backends = (self.primary, self.fallback)
        self._closing = False

    @property
    def enabled(self) -> bool:
        return True

    @property
    def local(self) -> Any:
        """The built-in model, whichever backend runs it (config allows one)."""
        return self.primary.client.local or self.fallback.client.local

    @property
    def ready(self) -> bool:
        return any(backend.ready for backend in self._backends)

    @property
    def last_error(self) -> str | None:
        """The primary's error while neither backend is ready. ``status()`` has each one's own."""
        return None if self.ready else self.primary.last_error

    @property
    def json_ready(self) -> bool:
        return any(backend.client.json_ready for backend in self._backends)

    async def prepare(self) -> None:
        """Load the built-in model ahead of the first caption, retrying in the background if it fails."""
        for backend in self._backends:
            client = backend.client
            if client.local is None:
                continue
            await client.prepare()
            if not client.ready and not self._closing:
                backend.failed(client.last_error or "the local model did not load", outage=True)

    def begin_shutdown(self) -> None:
        self._closing = True
        for backend in self._backends:
            backend.client.begin_shutdown()

    async def close(self) -> None:
        self.begin_shutdown()
        for backend in self._backends:
            await backend.close()

    def status(self) -> dict[str, Any]:
        return {backend.role: backend.status() for backend in self._backends}

    async def describe(
        self, images: list[bytes], *, deadline: float | None = None, late: bool = False, **options: Any
    ) -> VisionResult:
        """:meth:`VisionClient.describe`, from whichever backend answers.

        ``deadline`` (``time.monotonic()``) is when Protect stops waiting for the caption. With
        ``late``, a caption that misses it gets a second try with the full time, for local history.
        """
        def ask(client: VisionClient) -> Awaitable[VisionResult]:
            return client.describe(images, **options)

        summary = bool(options.get("summary_only"))
        try:
            backend, result = await self._first_answer(self._backends, ask, deadline, summary=summary)
        except WindowClosedError as exc:
            if not late:
                raise
            LOG.info("No caption within Protect's window (%s). Trying again for local history", exc)
            backend, result = await self._first_answer(self._backends, ask, summary=summary)
        result.answered_by = {
            "role": backend.role, "provider": backend.client.config.provider, "model": backend.model,
        }
        return result

    async def generate_json(self, prompt: str, images: list[bytes], **options: Any) -> dict[str, Any]:
        backends = tuple(backend for backend in self._backends if backend.client.json_ready)
        _, result = await self._first_answer(
            backends, lambda client: client.generate_json(prompt, images, **options)
        )
        return result

    async def _first_answer[T](
        self,
        backends: tuple[_Backend, ...],
        ask: Callable[[VisionClient], Awaitable[T]],
        deadline: float | None = None,
        *,
        summary: bool = False,
    ) -> tuple[_Backend, T]:
        started = time.monotonic()
        full_end = started + self.config.timeout_seconds
        window_end = math.inf if deadline is None else deadline - _CALLBACK_HEADROOM_S
        if window_end <= started:
            raise WindowClosedError("no time left before Protect stops waiting")
        errors: list[str] = []
        cut_short = False
        # A backend that is down only gets a try when the other one failed too, or for its trial.
        for backend in sorted(backends, key=lambda backend: backend.down and not backend.trial):
            started = time.monotonic()
            if errors and min(full_end, window_end) - started < (_MIN_ATTEMPT_S if backend.down else 0):
                cut_short |= window_end < full_end
                break
            reserve = backend is self.primary and not errors and len(backends) > 1
            trial = backend.claim_trial()
            place = _Place(caption=not summary)
            while True:
                limit, full_limit = 0.0, math.inf  # until its turn, when only the window can end the wait
                try:
                    # Waiting for other captions only counts against Protect's window.
                    async with asyncio.timeout(window_end - started) as window, backend.turn(place):
                        waited = time.monotonic() - started
                        started += waited
                        full_end += waited
                        limit = self._limit(backend, min(full_end, window_end) - started, reserve)
                        full_limit = self._limit(backend, full_end - started, reserve)
                        window.reschedule(None)
                        async with asyncio.timeout(limit) as place.attempt:
                            result = await ask(backend.client)
                except (CameraNotAllowedError, asyncio.CancelledError):
                    if trial:
                        backend.return_trial()
                    raise
                except Exception as exc:
                    seconds = time.monotonic() - started
                    if place.interrupted and isinstance(exc, TimeoutError):
                        LOG.info("Vision %s paused a caption for an AI Summary; retrying after it", backend.role)
                        started += seconds
                        full_end += seconds
                        continue
                    timed_out = isinstance(exc, TimeoutError) and not str(exc)
                    error = f"no answer within {seconds:.0f}s" if timed_out else backend.describe_error(exc)
                    cut_short |= timed_out and limit < full_limit
                    # Missing a window that Protect made very short doesn't mean the backend is down.
                    rushed = timed_out and limit < min(_MIN_RESERVE_S, full_limit)
                    backend.failed(error, outage=_is_outage(backend.client, exc) and not rushed)
                    errors.append(f"{backend.role} ({backend.label}): {error}")
                    break
                backend.succeeded(time.monotonic() - started)
                if errors:
                    LOG.warning("Vision %s answered instead of %s", backend.role, errors[0])
                return backend, result
        # Not chained to the last error, whose text can quote the private request.
        raise (WindowClosedError if cut_short else RuntimeError)("; ".join(errors))

    def _limit(self, backend: _Backend, budget: float, reserve: bool) -> float:
        """Seconds ``backend`` gets out of ``budget``, after what ``reserve`` keeps for the fallback."""
        if reserve and self.fallback.ready:
            budget -= min(self.fallback.expected_seconds, budget / 2)
        elif reserve and self.primary.down:  # neither is known to work, so both get a try
            budget -= min(_MIN_RESERVE_S, budget / 2)
        return min(budget, backend.client.config.timeout_seconds)
