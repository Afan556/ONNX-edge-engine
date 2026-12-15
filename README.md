# onnx-edge-engine

![CI](https://github.com/Afan556/ONNX-edge-engine/actions/workflows/ci.yml/badge.svg)

A CLI and REST microservice that converts PyTorch models to ONNX, applies graph optimization and INT8 quantization, and **benchmarks every variant** on latency (p50/p95/p99), peak RAM, and accuracy against an fp32 baseline.

> **Status:** core engine, CLI, and API are complete and tested. Docker, CI, and AWS deployment are in progress (see [Roadmap](#roadmap)).

## Why this exists

Model optimization can silently hurt accuracy or even speed. Quantization looks like a free 4x size reduction until the accuracy quietly collapses. This tool treats **measurement** as the product: every optimized variant is compared against the fp32 baseline on the same data, through the same code path, in an isolated process.

## Key results

Measured on one Windows CPU machine, batch size 1, single thread, 20 warmup + 200 timed runs. Accuracy is on the full eval split.

**ResNet-18** (Imagenette validation, n=3,925, logits restricted to the 10 matching ImageNet classes)

| Variant | Size | p50 | p95 | Accuracy | vs fp32 |
|---|---|---|---|---|---|
| fp32 | 44.6 MB | 37.4 ms | 39.2 ms | 97.73% | baseline |
| fp32_opt | 44.6 MB | 37.5 ms | 42.4 ms | 97.73% | 1.00x |
| **int8_static** | **11.3 MB** | **23.3 ms** | **24.5 ms** | **96.69%** | **1.61x faster, 4x smaller, -1.04 pts** |

**DistilBERT-SST2** (GLUE SST-2 validation, n=872, 128 tokens)

| Variant | Size | p50 | p95 | Accuracy | vs fp32 |
|---|---|---|---|---|---|
| fp32 | 255.5 MB | 136.4 ms | 146.4 ms | 91.06% | baseline |
| fp32_opt | 254.3 MB | 135.1 ms | 148.4 ms | 91.06% | 1.01x |
| **int8_dynamic** | **64.2 MB** | **93.5 ms** | **117.8 ms** | **90.37%** | **1.46x faster, 4x smaller, -0.69 pts** |
| int8_static (all ops) | 64.4 MB | 227.0 ms | 288.4 ms | 50.92% | broken, see below |

Notes on reading these numbers:

- `fp32` and `fp32_opt` have the same latency because ONNX Runtime applies graph optimizations at session load anyway. The offline-optimized file mainly improves **load time** (ResNet-18: 291 ms to 130 ms).
- The 0.69-point DistilBERT dynamic drop is within one standard error at n=872, so read it as "no measurable drop."
- Peak-RAM figures are not shown yet. The first run's worker process imported PyTorch indirectly, inflating the baseline. That is fixed (with a regression test), and clean numbers will be added after a re-run on a quiet machine.

### Case study: why static INT8 failed on DistilBERT

Static INT8 with default settings scored **50.92%** accuracy. SST-2 validation has 444 positives out of 872 samples, which is exactly 50.92%, so the model was predicting a single class for every input. Controlled experiments (300-sample eval subset, fp32 scores 89.67% on the same subset):

| Configuration | Accuracy |
|---|---|
| All supported ops, MinMax calibration | 50.92% (n=872) |
| MatMul only, MinMax calibration | 77.67% |
| MatMul only, Percentile calibration | 85.33% |

Quantizing fewer op types helped (ops like Softmax and LayerNorm are quantization-sensitive), and clipping activation outliers with percentile calibration helped further. Even so, static INT8 reached only about 1.11x speedup and 16% size reduction, while **dynamic INT8 beat it on size, speed, and accuracy**. Conclusion: static for the CNN, dynamic for the transformer. I did not profile per-node time, so the cause of the remaining slowness is a hypothesis (Q/DQ overhead around fp32 ops), not a verified finding. Full notes are in [`docs/results/`](docs/results/).

## Architecture

```mermaid
flowchart LR
    A[PyTorch model<br/>ResNet-18 / DistilBERT] -->|export + parity check| B[fp32.onnx]
    B --> C[Graph optimize<br/>fp32_opt.onnx]
    B --> D[Dynamic INT8<br/>int8_dynamic.onnx]
    B --> E[Static INT8 QDQ<br/>int8_static.onnx]
    T[(Train split<br/>calibration data)] --> E
    C & D & E & B --> F[Benchmark]
    V[(Eval split)] --> F
    F --> G[Accuracy<br/>in-process]
    F --> H[Latency + peak RAM<br/>fresh subprocess per variant]
    G & H --> R[JSON report + table]
    CLI[CLI: argparse] --> F
    API[FastAPI service] --> F
```

Optimized variants are **siblings derived from the exported fp32 model**, not a chain, because quantizing an already-fused graph degrades results.

## Tech stack

Python 3.12 · PyTorch · ONNX / ONNX Runtime · NumPy · Pillow · Hugging Face Transformers & Datasets · FastAPI / Uvicorn · pytest · mypy (strict) · ruff · psutil · Git/GitHub

## Quick start

Requires Python 3.10+ (developed on 3.12).

```bash
git clone https://github.com/<your-username>/onnx-edge-engine.git
cd onnx-edge-engine
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# Linux only: small CPU-only PyTorch first
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Optional configuration (copy `.env.example` to `.env`): `ARTIFACT_DIR`, `DATA_DIR`, `LOG_LEVEL`.

### CLI

```bash
edgeopt list-models

# Export, optimize, quantize (downloads weights and calibration data on first run)
edgeopt build resnet18
edgeopt build distilbert-sst2 --variants int8_dynamic

# Benchmark what was built (fp32 baseline is always included)
edgeopt benchmark resnet18 --runs 200 --warmup 20 --threads 1

# Build then benchmark in one step
edgeopt run-all distilbert-sst2 --variants int8_static --op-types MatMul --calibration percentile --limit 300
```

Exit codes: `0` success, `1` expected failure (message on stderr), `2` bad usage.

### API

```bash
uvicorn --factory edgeopt.api:create_app --port 8000
```

Interactive docs at `http://127.0.0.1:8000/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /models` | Supported models and the variants built on disk |
| `POST /v1/predict/text` | Sentiment prediction (DistilBERT) |
| `POST /v1/predict/image` | Image classification (ResNet-18), multipart upload |
| `POST /v1/benchmark` | Latency and RAM for one variant (runs capped at 500) |

```bash
curl -X POST http://127.0.0.1:8000/v1/predict/text \
  -H "Content-Type: application/json" \
  -d '{"model":"distilbert-sst2","variant":"int8_dynamic","text":"A wonderful, moving film."}'
```

Errors use one shape: `{"error": {"type": "...", "message": "..."}}`. Status codes: 404 unknown model or variant, 413 upload too large, 422 invalid input. 5xx responses are generic and details go to server logs.

### Quality gates

```bash
ruff check . && ruff format --check .
python -m mypy
pytest          # fails below 90% coverage
```

Most tests use tiny stand-in models, so they run fast and need no downloads. Tests that fetch real weights are marked `integration`.

## Project structure

```
src/edgeopt/
  models.py        model registry and loaders (torch imported lazily)
  data.py          calibration and eval datasets as ORT feeds
  preprocess.py    torch-free image preprocessing
  export.py        PyTorch -> ONNX with structural and numerical verification
  optimize.py      ORT graph optimization
  quantize.py      dynamic and static INT8, custom calibration reader
  pipeline.py      builds all variants into artifacts/<model>/
  session.py       the single place ORT sessions are created
  worker.py        subprocess entry point: measures one model in isolation
  benchmark.py     orchestration, accuracy, deltas, report rendering
  stats.py         percentile math and measurement records
  memory.py        cross-platform peak RSS
  serving.py       lazy session cache, input preparation, prediction
  api.py           FastAPI routes and error mapping
  cli.py           argparse CLI
  config.py        environment-driven settings
  exceptions.py    typed exception hierarchy
tests/             pytest suite (100+ tests, ~98% coverage)
docs/results/      raw benchmark JSON and investigation notes
```

## Key design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| One fresh subprocess per variant for latency/RAM | Peak RSS never decreases within a process, so shared processes contaminate later measurements | Slower benchmarks |
| Calibration from the **train** split only | Calibrating on eval data inflates quantized accuracy (leakage) | None |
| Export verified against PyTorch (checker + numeric parity) | A silently wrong conversion is worse than a failed one | Slightly slower export |
| `extended` graph optimization, not `all` | `all` adds hardware-specific layouts that may not be portable if saved | Gives up some CPU-specific speed |
| Legacy TorchScript exporter, opset 17 | Mature and predictable | Older path; newer PyTorch defaults to the dynamo exporter |
| Fixed shapes (batch 1, 128 tokens) | Fair latency comparison, simpler static quantization | No dynamic batching or variable-length gains |
| Single thread by default | Edge devices are core-limited; more reproducible | Not representative of multi-core servers |
| Torch-free worker and API | Small serving footprint, accurate RAM baseline | Required careful import structure |
| Variant names validated against files on disk | Blocks path traversal via user input | None |
| `/benchmark` serialized by a lock | Concurrent runs would corrupt each other's timings | Throughput limit on that endpoint |
| Strict typing without `# type: ignore` | Catches interface bugs early | Typed local variables where stubs return `Any` |

## What I learned

- Quantization is an experiment, not a switch. The same technique gave a clean win on one model and a total collapse on another.
- Benchmark validity needs as much care as the code: warmup, process isolation, and noticing a baseline that ran 2.7x slower than normal (a discarded "3x speedup" was machine load, not a real result).
- Tail latency (p95/p99) and baselines matter more than a single average.
- Strict typing and dependency boundaries pay off: I found and fixed an accidental PyTorch import in the benchmark worker that was inflating RAM numbers.

## Limitations

- Results come from one machine and one run, with no confidence intervals yet.
- CPU only, fixed shapes, batch size 1.
- Vision accuracy uses Imagenette (10 ImageNet classes) as a proxy, not the full ImageNet benchmark.
- The DistilBERT static-quantization diagnosis used 300-sample subsets, so differences of about 1 point are within noise.
- Peak-RAM numbers are pending a clean re-run.

## Roadmap

- [ ] Re-run all benchmarks on a quiet machine; add RAM column and repeat runs
- [ ] Multi-stage Docker build with a lean, torch-free serving image
- [ ] GitHub Actions CI (ruff, mypy, pytest with coverage gate)
- [ ] AWS deployment: S3 for artifacts, ECR for the image, EC2 for cloud-CPU benchmarks, least-privilege IAM
- [ ] Per-node profiling with the ORT profiler to explain the static INT8 result
- [ ] ARM benchmarks, more models, quantization-aware training as a fallback

## Demo

<!-- Add after the API run: screenshot of /docs, benchmark table terminal output -->
_Screenshots coming soon._

## License

MIT (add a `LICENSE` file before publishing).