"""Framework-free serving logic: lazy session cache, input preparation, prediction."""

import io
import logging
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from edgeopt.arraytypes import NDArray
from edgeopt.exceptions import InferenceError, InputError, NotFoundError
from edgeopt.models import TEXT_MAX_LENGTH
from edgeopt.preprocess import preprocess_image
from edgeopt.session import create_session

logger = logging.getLogger(__name__)

LABELS: dict[str, tuple[str, ...]] = {"distilbert-sst2": ("NEGATIVE", "POSITIVE")}
IMAGE_TOP_K = 5

Tokenizer = Callable[..., Mapping[str, Any]]


@dataclass(frozen=True)
class Score:
    index: int
    label: str | None
    probability: float


@dataclass(frozen=True)
class Prediction:
    latency_ms: float
    scores: list[Score]


class SessionStore:
    """Lazily creates and caches one ORT session per (model, variant)."""

    def __init__(self, artifact_dir: Path, threads: int = 1) -> None:
        self._dir = artifact_dir
        self._threads = threads
        self._sessions: dict[tuple[str, str], ort.InferenceSession] = {}
        self._lock = threading.Lock()

    def variants(self, model: str) -> list[str]:
        model_dir = self._dir / model
        return sorted(p.stem for p in model_dir.glob("*.onnx")) if model_dir.is_dir() else []

    def resolve(self, model: str, variant: str) -> Path:
        """Only names that exist on disk are accepted, so input can never escape the directory."""
        available = self.variants(model)
        if variant not in available:
            raise NotFoundError(
                f"Variant {variant!r} of {model!r} is not built. Available: {available}"
            )
        return self._dir / model / f"{variant}.onnx"

    def get(self, model: str, variant: str) -> ort.InferenceSession:
        path = self.resolve(model, variant)
        with self._lock:
            session = self._sessions.get((model, variant))
            if session is None:
                logger.info("Loading session for %s/%s", model, variant)
                session = create_session(path, "all", intra_op_threads=self._threads)
                self._sessions[(model, variant)] = session
            return session


@lru_cache(maxsize=4)
def load_tokenizer(source: str) -> Tokenizer:
    from transformers import AutoTokenizer

    tokenizer: Tokenizer = AutoTokenizer.from_pretrained(source)
    return tokenizer


def softmax(logits: NDArray) -> NDArray:
    exp = np.exp(logits - np.max(logits))
    return np.asarray(exp / exp.sum())


def _rank(logits: NDArray, labels: Sequence[str] | None, top_k: int) -> list[Score]:
    probs = softmax(logits)
    order = np.argsort(probs)[::-1][:top_k]
    return [Score(int(i), labels[int(i)] if labels else None, float(probs[i])) for i in order]


def _run(
    session: ort.InferenceSession,
    feed: Mapping[str, NDArray],
    labels: Sequence[str] | None,
    top_k: int,
) -> Prediction:
    try:
        started = time.perf_counter_ns()
        logits = np.asarray(session.run(None, dict(feed))[0])[0]
        latency_ms = (time.perf_counter_ns() - started) / 1e6
    except Exception as exc:
        raise InferenceError(f"Inference failed: {exc}") from exc
    return Prediction(latency_ms, _rank(logits, labels, top_k))


def predict_text(
    session: ort.InferenceSession,
    tokenizer: Tokenizer,
    text: str,
    labels: Sequence[str] | None = None,
) -> Prediction:
    enc = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=TEXT_MAX_LENGTH,
        return_tensors="np",
    )
    feed = {
        "input_ids": np.asarray(enc["input_ids"], dtype=np.int64),
        "attention_mask": np.asarray(enc["attention_mask"], dtype=np.int64),
    }
    return _run(session, feed, labels, top_k=len(labels) if labels else IMAGE_TOP_K)


def predict_image(session: ort.InferenceSession, data: bytes) -> Prediction:
    try:
        with Image.open(io.BytesIO(data)) as img:
            tensor = preprocess_image(img)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InputError(f"Could not decode image: {exc}") from exc
    return _run(session, {"input": tensor}, None, IMAGE_TOP_K)


def synthetic_feed(session: ort.InferenceSession) -> dict[str, NDArray]:
    """Deterministic dummy inputs matching a session's declared inputs (for /benchmark)."""
    rng = np.random.default_rng(0)
    feed: dict[str, NDArray] = {}
    for spec in session.get_inputs():
        shape = [dim if isinstance(dim, int) else 1 for dim in spec.shape]
        if "float" in spec.type:
            feed[spec.name] = rng.standard_normal(shape).astype(np.float32)
        else:
            feed[spec.name] = np.ones(shape, dtype=np.int64)
    return feed
