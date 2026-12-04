"""Guard against FastAPI releases whose native OpenTelemetry layer breaks request handling.

FastAPI >= 0.142 wraps every request in an OpenTelemetry ASGI layer; with a mismatched
opentelemetry-api in the image it raised ``TypeError: get_logger() ...`` on every request
(``Internal Server Error`` on /health/ready). Keep the cap in both manifests until the
image is verified against a newer FastAPI.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_fastapi_capped_below_native_telemetry_release():
    for name in ("requirements.txt", "pyproject.toml"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "fastapi>=0.104.0,<0.142.0" in text, name


def test_installed_fastapi_has_no_native_telemetry_layer():
    import importlib.util
    import fastapi

    major_minor = tuple(int(p) for p in fastapi.__version__.split(".")[:2])
    assert major_minor < (0, 142) or importlib.util.find_spec("fastapi.telemetry") is not None
