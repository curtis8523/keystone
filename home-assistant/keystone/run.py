"""Pass Supervisor options to the Keystone all-in-one entrypoint."""

import http.client
import json
import os
import socket
import sys
from ipaddress import AddressValueError, IPv4Address
from pathlib import Path
from urllib.parse import urlsplit

OPTIONS_PATH = Path("/data/options.json")
BALANCED_MEMORY_ENV = {
    "KEYSTONE_EMBEDDINGS_QUANTIZATION": "int8",
    "KEYSTONE_EMBEDDINGS_THREADS": "2",
}
# The README's "Tuning for 2-4 GB hosts" profiles.
MEMORY_PROFILE_ENV = {
    "full": BALANCED_MEMORY_ENV | {"KEYSTONE_EMBEDDINGS_QUANTIZATION": "fp32"},
    "balanced": BALANCED_MEMORY_ENV,
    "lite": BALANCED_MEMORY_ENV
    | {
        "KEYSTONE_EMBEDDINGS_LAZY_TEXT_MODEL": "true",
        "KEYSTONE_EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS": "300",
        "KEYSTONE_AIPORT_ANALYZE_MAX_WIDTH": "640",
        "KEYSTONE_AIPORT_DETECTOR_VARIANT": "yolox_tiny",
    },
}
FEATURE_ENV = {
    "speech_to_text": "KEYSTONE_STT_ENABLED",
    "license_plate_recognition": "KEYSTONE_LPR_ENABLED",
    "enhance_face": "KEYSTONE_ENHANCE_ENABLED",
    "face_recognition": "KEYSTONE_FACES_ENABLED",
    "ai_port": "KEYSTONE_AIPORT_ENABLED",
}
# Supervisor proxies Ingress from 172.30.32.2 to a host-network app at the
# hassio gateway address. Keep the dashboard off the LAN.
INGRESS_ENV = {
    "KEYSTONE_WEB_BIND_HOST": "172.30.32.1",
    "KEYSTONE_WEB_ALLOWED_CLIENTS": "172.30.32.2",
}


class _UnixHTTPConnection(http.client.HTTPConnection):
    """HTTP over the per-app API socket that newer Supervisor versions provide."""

    def __init__(self, path: str) -> None:
        super().__init__("supervisor", timeout=10)
        self.socket_path = path

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


def ingress_port() -> int:
    """Return the free port Supervisor assigned for Ingress (``ingress_port: 0``)."""
    if socket_path := os.environ.get("SUPERVISOR_SOCKET"):
        connection = _UnixHTTPConnection(socket_path)
    else:
        connection = http.client.HTTPConnection("supervisor", timeout=10)
    token = os.environ.get("SUPERVISOR_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        connection.request("GET", "/addons/self/info", headers=headers)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"HTTP {response.status}")
        return int(json.loads(response.read())["data"]["ingress_port"])
    finally:
        connection.close()


def dashboard_environment() -> dict[str, str]:
    try:
        return {"KEYSTONE_WEB_PORT": str(ingress_port())}
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
        # Keep the AI Key and AI Port running without the dashboard.
        print(f"Dashboard off: could not read the Ingress port from Supervisor ({exc}).", file=sys.stderr)
        return {"KEYSTONE_WEB_ENABLED": "false"}


def app_environment(options: dict[str, str | bool | None]) -> dict[str, str]:
    def option(name: str) -> str:
        return str(options.get(name) or "").strip()

    try:
        address = IPv4Address(option("controller_ip"))
    except AddressValueError:
        raise ValueError("Set controller_ip to your Protect console's LAN IPv4 address.") from None

    profile_env = MEMORY_PROFILE_ENV.get(option("memory_profile") or "balanced")
    if profile_env is None:
        raise ValueError("Set memory_profile to full, balanced, or lite.")

    env = {variable: str(options.get(name, True)).lower() for name, variable in FEATURE_ENV.items()}
    # Off by default, as in standalone installs: the first backfill can take hours.
    env["KEYSTONE_EMBEDDINGS_RETROACTIVE"] = str(options.get("backfill_older_events", False)).lower()
    env |= INGRESS_ENV | profile_env
    embeddings_model = option("embeddings_model") or "openai-vit-l-14"
    env["KEYSTONE_EMBEDDINGS_MODEL"] = embeddings_model
    if embeddings_model == "laion-vit-l-14":
        env["KEYSTONE_EMBEDDINGS_QUANTIZATION"] = "fp32"
    env["KEYSTONE_CONTROLLER_HOST"] = str(address)
    provider = option("vision_provider") or "ollama"
    url = option("vision_base_url")
    model = option("vision_model")
    api_key = option("vision_api_key")
    if provider == "disabled" or (provider == "ollama" and not url):
        env["KEYSTONE_VISION_PROVIDER"] = "disabled"
        return env

    if provider == "openvino":
        # Built-in model (amd64/Intel image): no endpoint or key; Keystone validates the model.
        env["KEYSTONE_VISION_PROVIDER"] = provider
        if model:
            env["KEYSTONE_VISION_MODEL"] = model
        return env
    if provider not in {"ollama", "openai-compatible", "openai", "anthropic"}:
        raise ValueError("Select a supported vision_provider.")
    if provider == "openai-compatible" and not url:
        raise ValueError("Set vision_base_url for the OpenAI-compatible endpoint.")
    if url:
        try:
            parsed = urlsplit(url)
            valid = (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.username is None
                and not any(char.isspace() for char in url)
            )
        except ValueError:
            valid = False
        if not valid:
            raise ValueError("Set vision_base_url to an HTTP(S) URL without credentials.")
    if provider != "ollama" and not model:
        raise ValueError("Set vision_model to the model ID served by the vision provider.")
    if provider in {"openai", "anthropic"} and not api_key:
        raise ValueError("Set vision_api_key for the hosted vision provider.")

    env["KEYSTONE_VISION_PROVIDER"] = provider
    for key, value in (("BASE_URL", url), ("MODEL", model), ("API_KEY", api_key)):
        if value:
            env[f"KEYSTONE_VISION_{key}"] = value
    return env


def main() -> None:
    try:
        options = json.loads(OPTIONS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise SystemExit("Could not read Supervisor app options from /data/options.json.") from None
    try:
        env = app_environment(options)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    os.execvpe("tini", ["tini", "--", "/app/docker/aio-entrypoint.sh"], os.environ | env | dashboard_environment())


if __name__ == "__main__":
    main()
