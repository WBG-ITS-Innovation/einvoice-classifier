FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ARG IMAGE_TAG=einvoice:dev
ENV EINVOICE_IMAGE_TAG=${IMAGE_TAG}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

RUN --mount=from=uv,source=/uv,target=/bin/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv export --frozen --only-group runtime --no-emit-project --no-header \
        --format requirements.txt --output-file /tmp/requirements.txt \
    && pip install --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && pip uninstall -y pip

COPY einvoice/ ./einvoice/
COPY taxonomy/ ./taxonomy/
COPY thresholds/ ./thresholds/
COPY profiles/ ./profiles/
COPY preprocessor/ ./preprocessor/

RUN useradd --create-home --uid 10001 einvoice \
    && mkdir -p /models \
    && chown -R einvoice:einvoice /app /models

USER einvoice

ENTRYPOINT ["python", "-m", "einvoice"]

CMD ["config", "show"]
