FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/uv

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./

RUN uv sync --locked --no-install-project --no-dev --no-cache

COPY src/ ./src/

RUN uv sync --locked --no-dev --no-editable --no-cache

COPY api.py app.py ./

ENV PATH="/app/.venv/bin:$PATH"

RUN useradd --create-home --uid 10001 pra && \
    mkdir -p /app/data && \
    chown pra /app/data

USER pra

EXPOSE 8000 8504

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

