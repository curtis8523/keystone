import logging
from dataclasses import asdict

from keystone import cli
from keystone.config import load_config


def test_run_reports_effective_environment_overrides(tmp_path, monkeypatch, caplog):
    path = tmp_path / "config.yaml"
    path.write_text(
        """
faces:
  enabled: true
lpr:
  enabled: false
acceleration:
  provider: auto
controller:
  api_key: hidden-old
device:
  password: hidden-old
  postgres_admin_url: postgresql://hidden-old@192.0.2.10/postgres
vision:
  base_url: https://alice:hidden-old@192.0.2.10/v1
stt:
  api_key: hidden-old
notifier:
  mqtt_password: hidden-old
  webhook_url: https://192.0.2.10/hidden-old
"""
    )
    secrets = {
        "CONTROLLER_API_KEY": "controller.api_key",
        "DEVICE_PASSWORD": "device.password",
        "DEVICE_POSTGRES_ADMIN_URL": "device.postgres_admin_url",
        "STT_API_KEY": "stt.api_key",
        "MQTT_PASSWORD": "notifier.mqtt_password",
        "WEBHOOK_URL": "notifier.webhook_url",
    }
    overrides = {
        **dict.fromkeys(secrets, "hidden-new|still-applied"),
        "LOG_LEVEL": "DEBUG",
        "FACES_ENABLED": "false",
        "LPR_ENABLED": "false",
        "VISION_API_KEY": "hidden-new",
        "VISION_BASE_URL": "https://bob:hidden-new@192.0.2.20/v1",
        "VISION_MODEL": "local|model",
        "AIPORT_ANIMAL_CLIP_POSITIVE_PROMPTS": '["wide|narrow"]',
        "STT_THREADS": "3",
    }
    for suffix, value in overrides.items():
        monkeypatch.setenv(f"KEYSTONE_{suffix}", value)

    caplog.set_level(logging.INFO)

    async def check_startup(cfg):
        assert cfg.faces.enabled is False
        assert cfg.notifier.mqtt_password == "hidden-new|still-applied"
        assert cfg.vision.model == "local|model"
        assert cfg.aiport.animal_clip_positive_prompts == ["wide|narrow"]
        assert asdict(cfg).keys() == asdict(load_config(path, use_env=False)).keys()

        info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
        expected = {
            "log_level=DEBUG from KEYSTONE_LOG_LEVEL (default: INFO)",
            "faces.enabled=false from KEYSTONE_FACES_ENABLED (config.yaml: true)",
            "stt.threads=3 from KEYSTONE_STT_THREADS (default: 2)",
            "vision.api_key=*** from KEYSTONE_VISION_API_KEY (default: ***)",
            "vision.base_url=https://192.0.2.20/v1 from KEYSTONE_VISION_BASE_URL "
            "(config.yaml: https://192.0.2.10/v1)",
            "vision.model=local|model from KEYSTONE_VISION_MODEL (default: qwen3.5:9b)",
            *{
                f"{field}=*** from KEYSTONE_{suffix} (config.yaml: ***)"
                for suffix, field in secrets.items()
            },
        }
        prompt_logs = [line for line in info if line.startswith("aiport.animal_clip_positive_prompts=")]
        assert len(prompt_logs) == 1
        assert sorted(info) == sorted(expected | set(prompt_logs))
        assert "hidden-old" not in caplog.text and "hidden-new" not in caplog.text

    monkeypatch.setattr(cli, "_run_daemon", check_startup)
    assert cli.main(["run", "-c", str(path)]) == 0


def test_reporting_allows_an_environment_override_to_repair_invalid_yaml(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("acceleration:\n  provider: invalid\n")
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "cpu")
    messages = []
    cfg = load_config(path, env_messages=messages)
    assert cfg.acceleration.provider == "cpu"
    assert messages == [
        (logging.INFO, "acceleration.provider=cpu from KEYSTONE_ACCEL_PROVIDER (config.yaml: invalid)")
    ]
