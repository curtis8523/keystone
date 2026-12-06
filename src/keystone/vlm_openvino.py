"""Built-in local vision captions with OpenVINO GenAI (``vision.provider: openvino``).

The model runs in-process on a dedicated worker thread, so captions need no external inference
service. Models come from a pinned catalog (``data/openvino_vlm_models.json``): each file is
downloaded on first use from a fixed Hugging Face commit and checked against its SHA-256.
The device follows ``acceleration.openvino_device`` (or ``vision.device``), with a CPU fallback.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import threading
import time
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path
from typing import Any

from .brand import USER_AGENT
from .config import AccelerationConfig, VisionConfig

LOG = logging.getLogger(__name__)

CATALOG: dict[str, dict[str, Any]] = json.loads(
    resources.files("keystone").joinpath("data/openvino_vlm_models.json").read_text(encoding="utf-8")
)
OPENVINO_MODELS = tuple(CATALOG)
DEFAULT_OPENVINO_MODEL = "qwen3-vl-4b"
_MODEL_FILE = "openvino_language_model.xml"  # present in every exported VLM folder
_VERIFIED_MARKER = ".keystone-verified"
_HF_URL = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
_CHUNK = 1024 * 1024
# Hint that detections share the GPU first. Even without it, detection latency barely moves while a
# caption generates (the caption itself slows down); the hint is kept for GPUs that honour it.
_GPU_PROPERTIES = {"MODEL_PRIORITY": "LOW"}
_WARMUP_SIZE = (1540, 288)  # Keystone's 3-frame strip, so the first caption doesn't compile shapes

Downloader = Callable[[str, Path, str, Callable[[int], None]], None]
_MAX_TAGS = 12  # small models can repeat tags until max_tokens cuts the JSON off
_MAX_ITEMS = 6


def _bounded_schema(schema: Any) -> Any:
    """Copy ``schema`` with ``maxItems`` on every array, so the grammar ends lists in time."""
    if isinstance(schema, list):
        return [_bounded_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out = {key: _bounded_schema(value) for key, value in schema.items()}
    if out.get("type") == "array" and "maxItems" not in out:
        out["maxItems"] = _MAX_ITEMS
    props = out.get("properties")
    if isinstance(props, dict) and isinstance(props.get("tags"), dict) and props["tags"].get("type") == "array":
        props["tags"] = {**props["tags"], "maxItems": schema["properties"]["tags"].get("maxItems", _MAX_TAGS)}
    return out


def normalize_openvino_model(value: Any, *, ollama_default: str = "") -> str:
    """Return a catalog key (``qwen3-vl-2b`` | ``-4b`` | ``-8b``) or a local model folder.

    Accepts the key, ``2b``/``4b``/``8b``, or the Hugging Face repo id. An empty value, or the
    Ollama default model left over from the stock config, selects the default model.
    """
    text = str(value or "").strip()
    if not text or (ollama_default and text == ollama_default):
        return DEFAULT_OPENVINO_MODEL
    lowered = text.lower()
    for key, spec in CATALOG.items():
        if lowered in (key, key.rsplit("-", 1)[-1], spec["repo"].lower()):
            return key
    if text.startswith(("/", "./", "~")) or (len(text) > 2 and text[1] == ":"):
        return str(Path(text).expanduser())  # a folder exported by the user (optimum-cli)
    choices = ", ".join(OPENVINO_MODELS)
    raise ValueError(
        f"vision.model {text!r} is not a built-in OpenVINO caption model. Use one of {choices}, "
        "or the path of an exported OpenVINO VLM folder."
    )


def _download_file(url: str, dest: Path, expected_sha256: str, on_bytes: Callable[[int], None]) -> None:
    tmp = dest.with_name(dest.name + ".part")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as handle:
            while chunk := resp.read(_CHUNK):
                hasher.update(chunk)
                handle.write(chunk)
                on_bytes(len(chunk))
        digest = hasher.hexdigest()
        if digest != expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {digest}")
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            hasher.update(chunk)
    return hasher.hexdigest()


def ensure_openvino_model(
    key: str,
    model_dir: Path,
    *,
    auto_download: bool = True,
    downloader: Downloader | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Make sure every file of catalog model ``key`` is in ``model_dir/key`` with the pinned hash.

    A marker file records a fully verified revision, so later starts only compare file sizes
    instead of re-hashing gigabytes.
    """
    spec = CATALOG[key]
    folder = model_dir / key
    marker = folder / _VERIFIED_MARKER
    files: dict[str, dict[str, Any]] = spec["files"]
    total = sum(int(f["size"]) for f in files.values())
    sizes_ok = all((folder / rel).is_file() and (folder / rel).stat().st_size == f["size"] for rel, f in files.items())
    if sizes_ok and marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec["revision"]:
        return folder
    marker.unlink(missing_ok=True)
    fetch = downloader or _download_file
    done = 0

    def advance(n: int) -> None:
        nonlocal done
        done += n
        if on_progress is not None:
            on_progress(done, total)

    for rel, meta in files.items():
        path = folder / rel
        if path.is_file() and path.stat().st_size == meta["size"] and _sha256(path) == meta["sha256"]:
            advance(int(meta["size"]))
            continue
        if not auto_download:
            raise RuntimeError(
                f"{key}: {rel} is missing or changed in {folder} and vision.auto_download is off"
            )
        url = _HF_URL.format(repo=spec["repo"], revision=spec["revision"], path=rel)
        LOG.info("Downloading %s -> %s", url, path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch(url, path, meta["sha256"], advance)
    marker.write_text(spec["revision"] + "\n", encoding="utf-8")
    return folder


def device_candidates(requested: str) -> tuple[list[str], str | None]:
    """Devices to try in order, ending with CPU, plus why the requested device wasn't usable."""
    from .ort_runtime import GPU_WATCHDOG, _resolve_openvino_device

    if GPU_WATCHDOG.suspended:
        return ["CPU"], "GPU suspended after repeated device losses"
    resolved, reason = _resolve_openvino_device(requested)
    if resolved is None:
        return ["CPU"], reason
    _mode, sep, targets = resolved.upper().partition(":")
    names = targets.split(",") if sep else [resolved.upper()]
    out = [n.strip() for n in names if n.strip() and n.strip() != "AUTO"]
    out = [n for n in out if n != "CPU"] + ["CPU"]
    return list(dict.fromkeys(out)), reason


class _Cancelled(Exception):
    """The caller gave up; generation stopped early."""


class _PipelineRunner:
    """Adapts a VLMPipeline to ``run()`` so ``GuardedSession`` counts its runs and reports GPU loss."""

    def __init__(self, pipe: Any) -> None:
        self.pipe = pipe

    def run(self, system: str, user: str, tensors: list[Any], config: Any, streamer: Any) -> Any:
        self.pipe.start_chat(system)
        try:
            return self.pipe.generate(user, images=tensors, generation_config=config, streamer=streamer)
        finally:
            self.pipe.finish_chat()


class OpenVinoCaptioner:
    """One local VLM. Loads lazily, generates one caption at a time on its own thread."""

    def __init__(self, vision: VisionConfig, acceleration: AccelerationConfig | None = None) -> None:
        accel = acceleration or AccelerationConfig()
        self.model = vision.model
        self.spec = CATALOG.get(self.model)
        self.model_dir = Path(vision.model_dir or "models/vision")
        self.requested_device = (vision.device or accel.openvino_device or "AUTO:GPU,CPU").strip()
        self.cache_dir = str(Path(accel.openvino_cache_dir) / "genai") if accel.openvino_cache_dir else ""
        self.auto_download = bool(vision.auto_download)
        self.label = f"vlm:{self.model if self.spec else Path(self.model).name}"
        self.state = "idle"  # idle | downloading | loading | ready | failed
        self.device: str | None = None
        self.fallback_reason: str | None = None
        self.last_error: str | None = None
        self.download_done = 0
        self.download_total = int(self.spec["size"]) if self.spec else 0
        self.load_seconds: float | None = None
        self.generations = 0
        self.total_ms = 0.0
        self.last_ms: float | None = None
        self.busy_since: float | None = None
        self.structured = True
        self.downloader: Downloader | None = None
        self.pipeline_factory: Callable[[str, str, dict[str, Any]], Any] | None = None
        self._session: Any = None
        self._prepare_lock = asyncio.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="keystone-vlm")

    # -- loading -------------------------------------------------------------------------------
    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self.state == "ready":
                return
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._executor, self._load_sync)

    def _progress(self, done: int, total: int) -> None:
        self.download_done, self.download_total = done, total

    def _model_path(self) -> Path:
        if self.spec is None:
            path = Path(self.model)
            if not (path / _MODEL_FILE).is_file():
                raise RuntimeError(f"{path} is not an exported OpenVINO VLM folder (no {_MODEL_FILE})")
            return path
        self.state = "downloading"
        return ensure_openvino_model(
            self.model, self.model_dir, auto_download=self.auto_download,
            downloader=self.downloader, on_progress=self._progress,
        )

    def _new_pipeline(self, path: str, device: str, props: dict[str, Any]) -> Any:
        if self.pipeline_factory is not None:
            return self.pipeline_factory(path, device, props)
        import openvino_genai

        return openvino_genai.VLMPipeline(path, device, **props)

    def _load_sync(self) -> None:
        from .ort_runtime import OPENVINO_EP, GuardedSession

        self._session = None
        try:
            path = str(self._model_path())
            self.state = "loading"
            candidates, reason = device_candidates(self.requested_device)
            errors: list[str] = [reason] if reason else []
            started = time.monotonic()
            for device in candidates:
                props: dict[str, Any] = {"CACHE_DIR": self.cache_dir} if self.cache_dir else {}
                if device.startswith("GPU"):
                    props.update(_GPU_PROPERTIES)
                try:
                    try:
                        pipe = self._new_pipeline(path, device, props)
                    except Exception as exc:
                        if "MODEL_PRIORITY" not in props or "priority" not in str(exc).lower():
                            raise
                        props.pop("MODEL_PRIORITY")  # older plugin builds reject the hint
                        pipe = self._new_pipeline(path, device, props)
                    session = GuardedSession(
                        _PipelineRunner(pipe), label=self.label, provider=f"{OPENVINO_EP}({device})",
                        requested_provider=f"{OPENVINO_EP}({self.requested_device})",
                        fallback_reason="; ".join(errors) or None,
                    )
                    self._session = session
                    self.device = device
                    self._warm_up()
                    break
                except Exception as exc:
                    self._session = None
                    errors.append(f"{device}: {type(exc).__name__}: {exc}"[:400])
                    LOG.warning("Local vision model failed on %s: %s", device, exc)
            if self._session is None:
                raise RuntimeError("; ".join(errors) or "no OpenVINO device could load the model")
            self.fallback_reason = "; ".join(errors) or None
            self.load_seconds = round(time.monotonic() - started, 1)
            self.last_error = None
            self.state = "ready"
            LOG.info("Local vision model %s ready on %s in %.1fs", self.model, self.device, self.load_seconds)
        except Exception as exc:
            self.state = "failed"
            self.last_error = f"{type(exc).__name__}: {exc}"[:2000]
            LOG.error("Local vision model %s failed to load: %s", self.model, self.last_error)

    def _warm_up(self) -> None:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", _WARMUP_SIZE, (40, 40, 40)).save(buf, format="JPEG")
        schema = {"type": "object", "properties": {"description": {"type": "string"}}, "required": ["description"]}
        self._generate_sync("Return JSON.", "Describe this image.", [buf.getvalue()], schema, 32, None, count=False)

    # -- generation ----------------------------------------------------------------------------
    async def generate(
        self, system: str, user: str, images: list[bytes], *, schema: dict[str, Any] | None = None,
        max_tokens: int = 220,
    ) -> str:
        """Run one prompt with JPEG images. Also the entry point for other image questions."""
        await self.prepare()
        if self.state != "ready":
            raise RuntimeError(f"Local vision model not ready: {self.last_error or self.state}")
        cancel = threading.Event()
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(
            self._executor, self._generate_sync, system, user, images, schema, max_tokens, cancel
        )
        try:
            return await future
        except asyncio.CancelledError:
            cancel.set()  # the streamer stops at the next token, freeing the GPU for whoever needs it
            raise

    def _generate_sync(
        self, system: str, user: str, images: list[bytes], schema: dict[str, Any] | None,
        max_tokens: int, cancel: threading.Event | None, *, count: bool = True,
    ) -> str:
        import numpy as np
        import openvino
        import openvino_genai as og
        from PIL import Image

        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        session = self._session
        if session is None:
            raise RuntimeError("Local vision model not loaded")
        tensors = [
            openvino.Tensor(np.array(Image.open(io.BytesIO(img)).convert("RGB"), dtype=np.uint8)[None])
            for img in images
        ]
        config = og.GenerationConfig()
        config.max_new_tokens = max(16, min(int(max_tokens or 220), 1024))
        config.do_sample = False
        if schema and self.structured:
            try:
                config.structured_output_config = og.StructuredOutputConfig(
                    json_schema=json.dumps(_bounded_schema(schema))
                )
            except Exception as exc:
                LOG.warning("Structured output unavailable for the local vision model: %s", exc)
                self.structured = False

        def streamer(_text: str) -> Any:
            stop = cancel is not None and cancel.is_set()
            return (og.StreamingStatus.CANCEL if stop else og.StreamingStatus.RUNNING).value

        started = time.monotonic()
        self.busy_since = started
        try:
            try:
                result = session.run(system, user, tensors, config, streamer)
            except Exception as exc:
                if not (schema and self.structured) or (cancel is not None and cancel.is_set()):
                    raise
                LOG.warning("Structured generation failed (%s); retrying without a schema", exc)
                self.structured = False
                config.structured_output_config = None
                result = session.run(system, user, tensors, config, streamer)
        except Exception:
            if count:
                self.state = "idle"  # reload on the next caption (GuardedSession reported any GPU loss)
            raise
        finally:
            self.busy_since = None
        if cancel is not None and cancel.is_set():
            raise _Cancelled()
        if count:
            elapsed = (time.monotonic() - started) * 1000
            self.generations += 1
            self.total_ms += elapsed
            self.last_ms = round(elapsed)
        texts = getattr(result, "texts", None)
        return str(texts[0] if texts else result)

    # -- lifecycle and status ------------------------------------------------------------------
    def close(self) -> None:
        self._session = None
        self._executor.shutdown(wait=False, cancel_futures=True)

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": self.model,
            "label": self.spec["label"] if self.spec else Path(self.model).name,
            "state": self.state,
            "device": self.device,
            "requestedDevice": self.requested_device,
            "fallbackReason": self.fallback_reason,
            "lastError": self.last_error,
            "loadSeconds": self.load_seconds,
            "sizeBytes": self.download_total,
            "captions": self.generations,
            "lastMs": self.last_ms,
            "avgMs": round(self.total_ms / self.generations) if self.generations else None,
            "busySeconds": round(time.monotonic() - self.busy_since) if self.busy_since else 0,
            "models": [{"id": k, "label": v["label"], "sizeBytes": v["size"]} for k, v in CATALOG.items()],
        }
        if self.spec:
            out["repo"] = self.spec["repo"]
            out["revision"] = self.spec["revision"][:12]
        if self.state == "downloading":
            out["downloadedBytes"] = self.download_done
        return out
