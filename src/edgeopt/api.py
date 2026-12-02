"""FastAPI microservice exposing the same engine the CLI uses."""

import logging
import threading
from typing import Annotated

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from edgeopt.benchmark import measure_in_subprocess
from edgeopt.config import Settings
from edgeopt.exceptions import (
    EdgeOptError,
    InputError,
    ModelLoadError,
    NotFoundError,
    PayloadTooLargeError,
)
from edgeopt.graph import file_size_mb
from edgeopt.logging_config import configure_logging
from edgeopt.models import REGISTRY, ModelSpec, Task, get_spec
from edgeopt.serving import (
    LABELS,
    Prediction,
    Score,
    SessionStore,
    load_tokenizer,
    predict_image,
    predict_text,
    synthetic_feed,
)
from edgeopt.stats import Measurement

logger = logging.getLogger(__name__)

DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_STATUS: dict[type[Exception], int] = {
    NotFoundError: 404,
    PayloadTooLargeError: 413,
    InputError: 422,
}


class ModelInfo(BaseModel):
    name: str
    task: str
    source: str
    variants: list[str]


class TextRequest(BaseModel):
    model: str
    variant: str = "fp32"
    text: Annotated[str, Field(min_length=1, max_length=5000)]


class PredictionOut(BaseModel):
    model: str
    variant: str
    task: str
    latency_ms: float
    scores: list[Score]


class BenchmarkRequest(BaseModel):
    model: str
    variant: str = "fp32"
    runs: Annotated[int, Field(ge=1, le=500)] = 50
    warmup: Annotated[int, Field(ge=0, le=50)] = 10


class BenchmarkOut(BaseModel):
    model: str
    variant: str
    size_mb: float
    runs: int
    warmup: int
    measurement: Measurement


def _status_for(exc: Exception) -> int:
    for cls in type(exc).__mro__:
        if cls in _STATUS:
            return _STATUS[cls]
    return 500


async def _handle_edgeopt_error(request: Request, exc: Exception) -> JSONResponse:
    status = _status_for(exc)
    if status >= 500:
        logger.error("Unhandled engine error on %s: %s", request.url.path, exc)
        message = "Internal processing error; see server logs."
    else:
        message = str(exc)
    return JSONResponse(
        status_code=status, content={"error": {"type": type(exc).__name__, "message": message}}
    )


def _spec(name: str, task: Task | None) -> ModelSpec:
    try:
        spec = get_spec(name)
    except ModelLoadError as exc:
        raise NotFoundError(str(exc)) from exc
    if task is not None and spec.task != task:
        raise InputError(
            f"Model {name!r} is a {spec.task} model; this endpoint serves {task} models"
        )
    return spec


def _to_out(spec: ModelSpec, variant: str, prediction: Prediction) -> PredictionOut:
    return PredictionOut(
        model=spec.name,
        variant=variant,
        task=spec.task,
        latency_ms=prediction.latency_ms,
        scores=prediction.scores,
    )


def create_app(
    settings: Settings | None = None, max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
) -> FastAPI:
    cfg = settings if settings is not None else Settings.from_env()
    configure_logging(cfg.log_level)
    store = SessionStore(cfg.artifact_dir)
    bench_lock = threading.Lock()  # concurrent benchmarks would distort each other's numbers

    app = FastAPI(title="edgeopt", version="0.1.0", description="ONNX inference and benchmarking")
    app.add_exception_handler(EdgeOptError, _handle_edgeopt_error)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/models")
    def models() -> list[ModelInfo]:
        return [
            ModelInfo(name=s.name, task=s.task, source=s.source, variants=store.variants(s.name))
            for s in sorted(REGISTRY.values(), key=lambda s: s.name)
        ]

    @app.post("/v1/predict/text")
    def predict_text_route(body: TextRequest) -> PredictionOut:
        spec = _spec(body.model, "nlp")
        session = store.get(spec.name, body.variant)
        tokenizer = load_tokenizer(spec.source)
        result = predict_text(session, tokenizer, body.text, LABELS.get(spec.name))
        return _to_out(spec, body.variant, result)

    @app.post("/v1/predict/image")
    def predict_image_route(
        model: Annotated[str, Form()],
        file: Annotated[UploadFile, File()],
        variant: Annotated[str, Form()] = "fp32",
    ) -> PredictionOut:
        spec = _spec(model, "vision")
        payload = file.file.read(max_upload_bytes + 1)
        if len(payload) > max_upload_bytes:
            raise PayloadTooLargeError(f"Upload exceeds {max_upload_bytes} bytes")
        session = store.get(spec.name, variant)
        return _to_out(spec, variant, predict_image(session, payload))

    @app.post("/v1/benchmark")
    def benchmark_route(body: BenchmarkRequest) -> BenchmarkOut:
        spec = _spec(body.model, None)
        path = store.resolve(spec.name, body.variant)
        feed = synthetic_feed(store.get(spec.name, body.variant))
        with bench_lock:
            measurement = measure_in_subprocess(path, feed, body.warmup, body.runs, threads=1)
        return BenchmarkOut(
            model=spec.name,
            variant=body.variant,
            size_mb=file_size_mb(path),
            runs=body.runs,
            warmup=body.warmup,
            measurement=measurement,
        )

    return app
