FROM python:3.12-slim AS builder
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .
RUN pip install --no-cache-dir --prefix=/install ".[serve]"

FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
COPY --from=builder /install /usr/local
USER app
WORKDIR /home/app
ENV ARTIFACT_DIR=/models LOG_LEVEL=INFO
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uvicorn", "--factory", "edgeopt.api:create_app", "--host", "0.0.0.0", "--port", "8000"]