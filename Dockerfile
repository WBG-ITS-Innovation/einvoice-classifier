FROM python:3.13-slim@sha256:e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90

ARG IMAGE_TAG=einvoice:dev
ENV EINVOICE_IMAGE_TAG=${IMAGE_TAG}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir -r requirements-runtime.txt \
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
