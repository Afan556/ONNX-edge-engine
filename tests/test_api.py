import io
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from edgeopt import api
from edgeopt.api import create_app
from edgeopt.config import Settings
from edgeopt.exceptions import EdgeOptError


def fake_tokenizer(text: str, **kwargs: Any) -> dict[str, Any]:
    ids = np.zeros((1, 128), dtype=np.int64)
    ids[0, 0] = len(text) % 1000
    return {"input_ids": ids, "attention_mask": np.ones_like(ids)}


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (300, 200), (10, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def _client(artifacts: Path, max_upload: int = 5 * 1024 * 1024) -> TestClient:
    settings = Settings.from_env({"ARTIFACT_DIR": str(artifacts)})
    return TestClient(create_app(settings, max_upload))


@pytest.fixture
def client(artifacts: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(api, "load_tokenizer", lambda source: fake_tokenizer)
    return _client(artifacts)


def test_health(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_models_lists_registry_and_built_variants(client: TestClient) -> None:
    by_name = {m["name"]: m for m in client.get("/models").json()}
    assert by_name["resnet18"]["variants"] == ["fp32"]
    assert by_name["distilbert-sst2"]["task"] == "nlp"


def test_predict_text(client: TestClient) -> None:
    r = client.post("/v1/predict/text", json={"model": "distilbert-sst2", "text": "great film"})
    body = r.json()
    assert r.status_code == 200
    assert {s["label"] for s in body["scores"]} == {"NEGATIVE", "POSITIVE"}
    assert sum(s["probability"] for s in body["scores"]) == pytest.approx(1.0)
    assert body["latency_ms"] > 0 and body["variant"] == "fp32"


def test_predict_text_errors(client: TestClient) -> None:
    unknown = client.post("/v1/predict/text", json={"model": "gpt-9", "text": "x"})
    assert unknown.status_code == 404 and unknown.json()["error"]["type"] == "NotFoundError"
    variant = client.post(
        "/v1/predict/text", json={"model": "distilbert-sst2", "variant": "int4", "text": "x"}
    )
    assert variant.status_code == 404 and "Available" in variant.json()["error"]["message"]
    assert (
        client.post("/v1/predict/text", json={"model": "distilbert-sst2", "text": ""}).status_code
        == 422
    )
    wrong_task = client.post("/v1/predict/text", json={"model": "resnet18", "text": "x"})
    assert wrong_task.status_code == 422


def test_predict_image(client: TestClient) -> None:
    r = client.post(
        "/v1/predict/image",
        data={"model": "resnet18"},
        files={"file": ("x.png", _png(), "image/png")},
    )
    assert r.status_code == 200
    assert len(r.json()["scores"]) == 3


def test_predict_image_errors(client: TestClient, artifacts: Path) -> None:
    bad = client.post(
        "/v1/predict/image",
        data={"model": "resnet18"},
        files={"file": ("x.png", b"junk", "image/png")},
    )
    assert bad.status_code == 422
    wrong_task = client.post(
        "/v1/predict/image",
        data={"model": "distilbert-sst2"},
        files={"file": ("x.png", _png(), "image/png")},
    )
    assert wrong_task.status_code == 422
    small = _client(artifacts, max_upload=100)
    big = small.post(
        "/v1/predict/image",
        data={"model": "resnet18"},
        files={"file": ("x.png", _png(), "image/png")},
    )
    assert big.status_code == 413


@pytest.mark.parametrize("model", ["resnet18", "distilbert-sst2"])
def test_benchmark(client: TestClient, model: str) -> None:
    r = client.post("/v1/benchmark", json={"model": model, "runs": 3, "warmup": 0})
    body = r.json()
    assert r.status_code == 200
    assert body["measurement"]["latency"]["runs"] == 3
    assert body["size_mb"] > 0


def test_benchmark_validation(client: TestClient) -> None:
    assert client.post("/v1/benchmark", json={"model": "resnet18", "runs": 0}).status_code == 422
    assert client.post("/v1/benchmark", json={"model": "resnet18", "runs": 501}).status_code == 422
    assert client.post("/v1/benchmark", json={"model": "gpt-9"}).status_code == 404


def test_internal_errors_do_not_leak(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise EdgeOptError("secret path C:/internal/model.onnx")

    monkeypatch.setattr(api, "predict_text", boom)
    r = client.post("/v1/predict/text", json={"model": "distilbert-sst2", "text": "x"})
    assert r.status_code == 500
    assert "secret" not in r.text and "server logs" in r.json()["error"]["message"]


def test_api_module_does_not_import_torch() -> None:
    code = "import sys, edgeopt.api; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
