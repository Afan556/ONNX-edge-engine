import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from edgeopt import serving
from edgeopt.exceptions import InferenceError, InputError, NotFoundError
from edgeopt.serving import (
    SessionStore,
    predict_image,
    predict_text,
    softmax,
    synthetic_feed,
)


def test_softmax_sums_to_one() -> None:
    probs = softmax(np.array([1000.0, 1001.0, 999.0]))  # large values must not overflow
    assert probs.sum() == pytest.approx(1.0)
    assert int(np.argmax(probs)) == 1


def test_store_caches_sessions(artifacts: Path) -> None:
    store = SessionStore(artifacts)
    assert store.get("resnet18", "fp32") is store.get("resnet18", "fp32")
    assert store.variants("resnet18") == ["fp32"]


def test_store_missing_dir_and_unknown_variant(artifacts: Path) -> None:
    store = SessionStore(artifacts)
    assert store.variants("nope") == []
    with pytest.raises(NotFoundError, match="Available"):
        store.get("resnet18", "int4")


def test_store_rejects_path_traversal(artifacts: Path) -> None:
    with pytest.raises(NotFoundError):
        SessionStore(artifacts).get("resnet18", "../distilbert-sst2/fp32")


def test_synthetic_feed_runs(artifacts: Path) -> None:
    session = SessionStore(artifacts).get("distilbert-sst2", "fp32")
    feed = synthetic_feed(session)
    assert feed["input_ids"].dtype == np.int64
    assert feed["input_ids"].shape == (1, 128)
    session.run(None, feed)


def test_predict_image_garbage_is_input_error(artifacts: Path) -> None:
    session = SessionStore(artifacts).get("resnet18", "fp32")
    with pytest.raises(InputError, match="decode"):
        predict_image(session, b"definitely not an image")


def test_predict_image_ok(artifacts: Path) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (1, 2, 3)).save(buf, format="PNG")
    result = predict_image(SessionStore(artifacts).get("resnet18", "fp32"), buf.getvalue())
    assert len(result.scores) == 3  # tiny model has 3 classes, fewer than top-5
    assert result.scores[0].probability >= result.scores[-1].probability


def test_inference_failure_is_wrapped(artifacts: Path) -> None:
    wrong_model = SessionStore(artifacts).get("resnet18", "fp32")  # has no input_ids input

    def tok(text: str, **kwargs: object) -> dict[str, object]:
        ids = np.zeros((1, 128), dtype=np.int64)
        return {"input_ids": ids, "attention_mask": ids}

    with pytest.raises(InferenceError):
        predict_text(wrong_model, tok, "hi")


def test_load_tokenizer_uses_transformers(monkeypatch: pytest.MonkeyPatch) -> None:
    serving.load_tokenizer.cache_clear()
    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained", lambda source: f"tok:{source}"
    )
    assert str(serving.load_tokenizer("x")) == "tok:x"
    serving.load_tokenizer.cache_clear()
