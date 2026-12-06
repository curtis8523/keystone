"""Tests for the built-in OpenVINO caption provider (vision.provider: openvino), without a GPU."""

from __future__ import annotations

import asyncio
import enum
import hashlib
import json
import re
import sys
import types
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from keystone import embedder, vlm_openvino
from keystone.config import AccelerationConfig, Config, VisionConfig, load_config
from keystone.ort_runtime import inference_health
from keystone.vlm import VisionClient
from keystone.vlm_openvino import (
    CATALOG,
    DEFAULT_OPENVINO_MODEL,
    OpenVinoCaptioner,
    device_candidates,
    ensure_openvino_model,
    normalize_openvino_model,
)

ANSWER = json.dumps({"description": "A person walks a dog along the sidewalk.", "subjects": ["person", "animal"],
                     "tags": ["dog walking"]})


def _jpeg(size: tuple[int, int] = (320, 180)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (60, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Fake OpenVINO runtime: the real one needs an Intel GPU or a large CPU download
# ---------------------------------------------------------------------------


class _Status(enum.Enum):
    RUNNING = 0
    STOP = 1
    CANCEL = 2


class _GenerationConfig:
    max_new_tokens = 0
    do_sample = True
    structured_output_config: Any = None


class _StructuredOutputConfig:
    def __init__(self, json_schema: str) -> None:
        self.json_schema = json_schema


class _Result:
    def __init__(self, text: str) -> None:
        self.texts = [text]


class FakePipeline:
    """Records calls; streams a few tokens so cancellation can be observed."""

    def __init__(self, path: str, device: str, props: dict[str, Any], *, text: str = ANSWER, tokens: int = 3,
                 token_delay: float = 0.0, fail: Exception | None = None) -> None:
        self.path, self.device, self.props = path, device, props
        self.text, self.tokens, self.token_delay, self.fail = text, tokens, token_delay, fail
        self.calls: list[dict[str, Any]] = []
        self.cancelled = False
        self.chat_open = False

    def start_chat(self, system: str) -> None:
        self.chat_open = True

    def finish_chat(self) -> None:
        self.chat_open = False

    def generate(self, user: str, images: list[Any], generation_config: Any, streamer: Any) -> _Result:
        import time

        self.calls.append({"user": user, "images": images, "config": generation_config})
        if self.fail is not None:
            raise self.fail
        for _ in range(self.tokens):
            if streamer("tok") == _Status.CANCEL.value:
                self.cancelled = True
                return _Result('{"description": "partial')
            time.sleep(self.token_delay)
        return _Result(self.text)


@pytest.fixture
def fake_openvino(monkeypatch: pytest.MonkeyPatch) -> None:
    genai = types.ModuleType("openvino_genai")
    genai.GenerationConfig = _GenerationConfig
    genai.StructuredOutputConfig = _StructuredOutputConfig
    genai.StreamingStatus = _Status
    ov = types.ModuleType("openvino")
    ov.Tensor = lambda array: array
    monkeypatch.setitem(sys.modules, "openvino_genai", genai)
    monkeypatch.setitem(sys.modules, "openvino", ov)
    monkeypatch.setattr(vlm_openvino, "device_candidates", lambda requested: (["GPU", "CPU"], None))


def _local_model(tmp_path: Path) -> str:
    folder = tmp_path / "exported"
    folder.mkdir()
    (folder / "openvino_language_model.xml").write_text("<net/>")
    return str(folder)


def _captioner(tmp_path: Path, factory, **vision: Any) -> OpenVinoCaptioner:
    cfg = VisionConfig(provider="openvino", model=vision.pop("model", _local_model(tmp_path)), **vision)
    cap = OpenVinoCaptioner(cfg, AccelerationConfig(openvino_cache_dir=str(tmp_path / "ov_cache")))
    cap.pipeline_factory = factory
    return cap


# ---------------------------------------------------------------------------
# Catalog and model names
# ---------------------------------------------------------------------------


def test_catalog_pins_three_models_with_hashes():
    assert set(CATALOG) == {"qwen3-vl-2b", "qwen3-vl-4b", "qwen3-vl-8b"}
    assert DEFAULT_OPENVINO_MODEL in CATALOG
    for key, spec in CATALOG.items():
        assert spec["repo"].startswith("OpenVINO/Qwen3-VL-"), key
        assert re.fullmatch(r"[0-9a-f]{40}", spec["revision"]), key
        assert "openvino_language_model.xml" in spec["files"], key
        assert "openvino_vision_embeddings_model.xml" in spec["files"], key
        assert spec["size"] == sum(f["size"] for f in spec["files"].values())
        for rel, meta in spec["files"].items():
            assert re.fullmatch(r"[0-9a-f]{64}", meta["sha256"]), rel
            assert ".." not in rel and not rel.startswith("/")
    sizes = [CATALOG[k]["size"] for k in ("qwen3-vl-2b", "qwen3-vl-4b", "qwen3-vl-8b")]
    assert sizes == sorted(sizes)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", DEFAULT_OPENVINO_MODEL),
        ("qwen3.5:9b", DEFAULT_OPENVINO_MODEL),  # the stock Ollama model left in the config
        ("qwen3-vl-8b", "qwen3-vl-8b"),
        ("2B", "qwen3-vl-2b"),
        ("OpenVINO/Qwen3-VL-4B-Instruct-int4-ov", "qwen3-vl-4b"),
    ],
)
def test_normalize_openvino_model(value: str, expected: str):
    assert normalize_openvino_model(value, ollama_default="qwen3.5:9b") == expected


def test_normalize_openvino_model_paths_and_errors():
    assert normalize_openvino_model("/models/my-vlm") == str(Path("/models/my-vlm"))
    with pytest.raises(ValueError, match="qwen3-vl-2b, qwen3-vl-4b, qwen3-vl-8b"):
        normalize_openvino_model("llava:7b")


def test_openvino_provider_config_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\ndevice:\n  advertise_ip: 127.0.0.1\n"
        "vision:\n  provider: OpenVINO\n  max_concurrency: 3\n",
        encoding="utf-8",
    )
    vision = load_config(yml).vision
    assert vision.provider == "openvino"
    assert vision.model == DEFAULT_OPENVINO_MODEL
    assert vision.max_concurrency == 1
    assert vision.frame_layout == "strip"  # the default "separate" becomes one labelled strip
    assert vision.model_dir == str(tmp_path / "models" / "vision")
    assert vision.auto_download is True

    monkeypatch.setenv("KEYSTONE_VISION_MODEL", "8b")
    monkeypatch.setenv("KEYSTONE_VISION_DEVICE", "CPU")
    monkeypatch.setenv("KEYSTONE_VISION_AUTO_DOWNLOAD", "false")
    vision = load_config(yml).vision
    assert (vision.model, vision.device, vision.auto_download) == ("qwen3-vl-8b", "CPU", False)

    monkeypatch.setenv("KEYSTONE_VISION_MODEL", "llava:7b")
    with pytest.raises(ValueError, match="not a built-in OpenVINO caption model"):
        load_config(yml)


def test_other_providers_keep_their_model(tmp_path: Path):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert (cfg.vision.provider, cfg.vision.model) == ("ollama", "qwen3.5:9b")
    assert VisionClient(cfg.vision).local is None


# ---------------------------------------------------------------------------
# Download and verification
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_model(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    contents = {"openvino_language_model.xml": b"<net/>", "sub/weights.bin": b"\x00" * 1000}
    spec = {
        "repo": "OpenVINO/Tiny", "revision": "a" * 40, "label": "Tiny",
        "size": sum(len(v) for v in contents.values()),
        "files": {k: {"size": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in contents.items()},
    }
    monkeypatch.setitem(CATALOG, "tiny", spec)
    return contents


def test_ensure_model_downloads_verifies_and_skips_next_time(tmp_path: Path, tiny_model: dict[str, bytes]):
    fetched: list[str] = []
    progress: list[tuple[int, int]] = []

    def downloader(url: str, dest: Path, sha: str, advance) -> None:
        rel = url.split(f"/resolve/{'a' * 40}/", 1)[1]
        fetched.append(rel)
        dest.write_bytes(tiny_model[rel])
        advance(len(tiny_model[rel]))

    folder = ensure_openvino_model("tiny", tmp_path, downloader=downloader,
                                   on_progress=lambda d, t: progress.append((d, t)))
    assert sorted(fetched) == sorted(tiny_model)
    assert (folder / "sub" / "weights.bin").read_bytes() == tiny_model["sub/weights.bin"]
    assert progress[-1] == (1006, 1006)
    assert (folder / ".keystone-verified").read_text().strip() == "a" * 40

    fetched.clear()
    ensure_openvino_model("tiny", tmp_path, downloader=downloader)
    assert fetched == []  # verified marker + sizes: nothing re-downloaded or re-hashed

    (folder / "sub" / "weights.bin").write_bytes(b"\x01" * 1000)  # same size, different content
    (folder / ".keystone-verified").unlink()
    ensure_openvino_model("tiny", tmp_path, downloader=downloader)
    assert fetched == ["sub/weights.bin"]


def test_close_stops_a_model_download_in_progress(tmp_path: Path, tiny_model: dict[str, bytes]):
    cap = OpenVinoCaptioner(VisionConfig(provider="openvino", model="tiny", model_dir=str(tmp_path)))
    fetched: list[str] = []

    def downloader(url: str, dest: Path, sha: str, advance) -> None:
        fetched.append(url)
        advance(1)
        cap.close()  # shutdown arrives mid-download
        advance(1)

    cap.downloader = downloader
    cap._load_sync()
    assert len(fetched) == 1  # the next file was never started
    assert cap.state == "failed" and "_Cancelled" in (cap.last_error or "")
    assert not (tmp_path / "tiny" / ".keystone-verified").exists()


def test_ensure_model_rejects_a_bad_hash_and_respects_auto_download(tmp_path: Path, tiny_model: dict[str, bytes]):
    def evil(url: str, dest: Path, sha: str, advance) -> None:
        data = b"tampered"
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"SHA-256 mismatch for {dest.name}")

    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_openvino_model("tiny", tmp_path, downloader=evil)
    assert not (tmp_path / "tiny" / ".keystone-verified").exists()
    with pytest.raises(RuntimeError, match="auto_download is off"):
        ensure_openvino_model("tiny", tmp_path / "empty", auto_download=False)


def test_download_file_removes_partial_file_on_hash_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class _Resp(BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(embedder.urllib.request, "urlopen", lambda req, timeout: _Resp(b"payload"))
    dest = tmp_path / "f.bin"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        embedder._download_file("https://example.invalid/f.bin", dest, "0" * 64, lambda n: None)
    assert not dest.exists() and not (tmp_path / "f.bin.part").exists()
    good = hashlib.sha256(b"payload").hexdigest()
    seen: list[int] = []
    embedder._download_file("https://example.invalid/f.bin", dest, good, seen.append)
    assert dest.read_bytes() == b"payload" and sum(seen) == len(b"payload")


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------


def test_device_candidates_follow_acceleration_and_fall_back_to_cpu(monkeypatch: pytest.MonkeyPatch):
    from keystone import ort_runtime

    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: ("AUTO:GPU,CPU", None))
    assert device_candidates("AUTO:GPU,CPU") == (["GPU", "CPU"], None)
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: ("GPU.1", None))
    assert device_candidates("GPU.1") == (["GPU.1", "CPU"], None)
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: ("CPU", "no GPU found"))
    assert device_candidates("GPU") == (["CPU"], "no GPU found")
    monkeypatch.setattr(ort_runtime, "_resolve_openvino_device", lambda d: (None, "probe crashed"))
    assert device_candidates("GPU") == (["CPU"], "probe crashed")
    monkeypatch.setattr(ort_runtime.GPU_WATCHDOG, "suspended", True)
    assert device_candidates("GPU")[0] == ["CPU"]


@pytest.mark.parametrize(
    ("accel", "device", "expected"),
    [
        ({}, "", "AUTO:GPU,CPU"),
        ({}, "GPU.1", "GPU.1"),
        ({"enabled": False}, "", "CPU"),
        ({"enabled": False}, "GPU", "CPU"),  # CPU mode wins over vision.device, like every other model
        ({"cpu_models": ["vlm:qwen3-vl-4b"]}, "GPU", "CPU"),
        ({"cpu_models": ["vlm:qwen3-vl-8b"]}, "", "AUTO:GPU,CPU"),
    ],
)
def test_cpu_mode_and_cpu_models_keep_captions_on_cpu(accel: dict[str, Any], device: str, expected: str):
    vision = VisionConfig(provider="openvino", model="qwen3-vl-4b", device=device)
    assert OpenVinoCaptioner(vision, AccelerationConfig(**accel)).requested_device == expected


# ---------------------------------------------------------------------------
# Loading, generation, cancellation
# ---------------------------------------------------------------------------


async def test_loads_on_gpu_with_low_priority_and_compile_cache(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    cap = _captioner(tmp_path, lambda p, d, props: pipes.append(FakePipeline(p, d, props)) or pipes[-1])
    try:
        await cap.prepare()
        assert cap.state == "ready" and cap.device == "GPU" and cap.fallback_reason is None
        assert pipes[0].props == {"CACHE_DIR": str(tmp_path / "ov_cache" / "genai"), "MODEL_PRIORITY": "LOW"}
        assert len(pipes[0].calls) == 1  # warm-up at the strip size
        assert pipes[0].calls[0]["images"][0].shape == (1, 288, 1540, 3)
        health = inference_health()[cap.label]
        assert health["provider"] == "OpenVINOExecutionProvider(GPU)" and health["runs"] == 1
    finally:
        cap.close()


async def test_falls_back_to_cpu_when_the_gpu_cannot_load(tmp_path: Path, fake_openvino):
    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        if device == "GPU":
            raise RuntimeError("clGetPlatformIDs failed")
        return FakePipeline(path, device, props)

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        assert cap.state == "ready" and cap.device == "CPU"
        assert "GPU: RuntimeError: clGetPlatformIDs failed" in cap.fallback_reason
        assert cap.status()["fallbackReason"] == cap.fallback_reason
    finally:
        cap.close()


async def test_retries_without_the_priority_hint_when_rejected(tmp_path: Path, fake_openvino):
    seen: list[dict[str, Any]] = []

    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        seen.append(dict(props))
        if "MODEL_PRIORITY" in props:
            raise RuntimeError("Unsupported property MODEL_PRIORITY by GPU plugin")
        return FakePipeline(path, device, props)

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        assert cap.device == "GPU" and "MODEL_PRIORITY" not in seen[-1]
    finally:
        cap.close()


async def test_load_failure_is_reported_not_raised(tmp_path: Path, fake_openvino):
    cap = _captioner(tmp_path, lambda p, d, props: (_ for _ in ()).throw(RuntimeError(f"{d} broken")))
    try:
        await cap.prepare()
        assert cap.state == "failed" and "CPU: RuntimeError: CPU broken" in cap.last_error
        with pytest.raises(RuntimeError, match="not ready"):
            await cap.generate("sys", "user", [_jpeg()])
    finally:
        cap.close()


async def test_missing_exported_folder_fails_cleanly(tmp_path: Path, fake_openvino):
    cap = _captioner(tmp_path, FakePipeline, model=str(tmp_path / "nope"))
    try:
        await cap.prepare()
        assert cap.state == "failed" and "not an exported OpenVINO VLM folder" in cap.last_error
    finally:
        cap.close()


async def test_describe_tiles_frames_and_sends_the_schema(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    client = VisionClient(VisionConfig(provider="openvino", model=_local_model(tmp_path), frame_layout="strip"))
    assert client.local is not None
    client.local.pipeline_factory = lambda p, d, props: pipes.append(FakePipeline(p, d, props)) or pipes[-1]
    try:
        result = await client.describe([_jpeg(), _jpeg(), _jpeg()], frame_offsets_s=[0.0, 2.0, 4.0],
                                       focus_objects=["animal"])
        assert result.description == "A person walks a dog along the sidewalk."
        call = pipes[0].calls[-1]
        assert len(call["images"]) == 1  # three frames tiled into one labelled strip
        assert "horizontal strip shows 3 chronological frames" in call["user"]
        sent = json.loads(call["config"].structured_output_config.json_schema)
        assert sent["required"] == ["description", "tags"]
        # Capped lists: a small model repeating tags can't run into max_tokens mid-JSON.
        assert sent["properties"]["tags"]["maxItems"] == 12
        assert sent["properties"]["subjects"]["maxItems"] == 6
        assert call["config"].do_sample is False and call["config"].max_new_tokens == 220
        assert client.ready and client.last_error is None
        status = client.local.status()
        assert status["state"] == "ready" and status["device"] == "GPU"
        assert client.local.active_provider == "OpenVINOExecutionProvider(GPU)"
    finally:
        await client.close()


async def test_cancelled_caption_stops_generation_and_frees_the_model(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []

    def factory(path: str, device: str, props: dict[str, Any]) -> FakePipeline:
        pipes.append(FakePipeline(path, device, props, tokens=400, token_delay=0.01))
        return pipes[-1]

    cap = _captioner(tmp_path, factory)
    try:
        await cap.prepare()
        pipes[0].tokens = 400
        task = asyncio.create_task(cap.generate("sys", "user", [_jpeg()], schema={"type": "object"}))
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        pipes[0].tokens, pipes[0].token_delay = 3, 0.0
        started = asyncio.get_running_loop().time()
        text = await asyncio.wait_for(cap.generate("sys", "user", [_jpeg()]), timeout=2)
        assert json.loads(text)["description"]
        assert pipes[0].cancelled
        assert asyncio.get_running_loop().time() - started < 1.0  # did not wait for 400 tokens
    finally:
        cap.close()


async def test_generation_error_counts_and_reloads(tmp_path: Path, fake_openvino):
    pipes: list[FakePipeline] = []
    cap = _captioner(tmp_path, lambda p, d, props: pipes.append(FakePipeline(p, d, props)) or pipes[-1])
    try:
        await cap.prepare()
        pipes[0].fail = RuntimeError("decoder exploded")
        with pytest.raises(RuntimeError, match="decoder exploded"):
            await cap.generate("sys", "user", [_jpeg()])
        assert cap.state == "idle"
        assert inference_health()[cap.label]["failures"] >= 1
        text = await cap.generate("sys", "user", [_jpeg()])  # reloads a fresh pipeline
        assert len(pipes) == 2 and json.loads(text)["description"]
    finally:
        cap.close()


async def test_structured_output_failure_retries_without_schema(tmp_path: Path, fake_openvino):
    class Picky(FakePipeline):
        def generate(self, user, images, generation_config, streamer):
            if generation_config.structured_output_config is not None and len(self.calls) >= 1:
                self.calls.append({})
                raise RuntimeError("xgrammar: unsupported schema")
            return super().generate(user, images, generation_config, streamer)

    cap = _captioner(tmp_path, lambda p, d, props: Picky(p, d, props))
    try:
        await cap.prepare()
        text = await cap.generate("sys", "user", [_jpeg()], schema={"type": "object"})
        assert json.loads(text)["description"] and cap.structured is False and cap.state == "ready"
    finally:
        cap.close()
