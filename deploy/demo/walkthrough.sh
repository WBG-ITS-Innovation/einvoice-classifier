#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  "$@"
}

confirm() {
  local prompt="$1"
  read -r -p "${prompt} Type destroy to continue: " reply
  if [[ "${reply}" != "destroy" ]]; then
    echo "aborted - nothing was torn down" >&2
    exit 1
  fi
}

reset_stack() {
  confirm "This deletes the einvoice_pgdata volume and everything in the database."
  run docker compose --profile dashboard --profile ops --profile demo down -v
}

if [[ "${1:-}" == "reset" ]]; then
  reset_stack
  exit 0
fi

if [[ -f .env ]]; then
  echo "+ .env already exists - keeping its password and settings"
  echo "+ its four model lines are still rewritten below, from what is on disk"
else
  run cp .env.example .env
  password="${WALKTHROUGH_PASSWORD:-walkthrough-$(date +%s)}"
  if [[ "$(uname)" == "Darwin" ]]; then
    run sed -i '' "s/CHANGE_ME/${password}/g" .env
  else
    run sed -i "s/CHANGE_ME/${password}/g" .env
  fi
fi

edit_env() {
  if [[ "$(uname)" == "Darwin" ]]; then
    run sed -i '' "$1" .env
  else
    run sed -i "$1" .env
  fi
}

for pair in \
  "EINVOICE_TIER1_MODEL:pipeline.joblib" \
  "EINVOICE_TIER2_INDEX:embeddings.npy" \
  "EINVOICE_EMBEDDING_MODEL:model.onnx" \
  "EINVOICE_TIER3_MODEL:model.onnx"; do
  variable="${pair%%:*}"
  weights="${pair##*:}"
  inside="$(grep -E "^#? *${variable}=" .env | head -1 | cut -d= -f2- || true)"
  [[ -n "${inside}" ]] || continue
  if [[ -f "models/${inside#/models/}/${weights}" ]]; then
    echo "+ ${weights} found under models/${inside#/models/} - ${variable} set, real model for that tier"
    edit_env "s|^# *${variable}=|${variable}=|"
  else
    echo "+ no ${weights} under models/${inside#/models/} - ${variable} left unset, placeholder classifier for that tier"
    edit_env "s|^${variable}=|# ${variable}=|"
  fi
done

run docker compose build
run docker compose up -d
run docker compose run --rm einvoice config show

until [[ "$(docker compose ps --format '{{.Health}}' worker)" == "healthy" ]]; do
  sleep 2
done
run docker compose ps
run docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT kind, version, action, actor FROM reference_changes ORDER BY occurred_at;"

run docker compose run --rm demo-loader --input /app/fixtures/demo-landing.jsonl

until [[ "$(docker compose exec postgres psql -U einvoice -d einvoice -tAc "SELECT count(*) FROM invoice_items WHERE state IN ('PENDING','PROCESSING')")" == "0" ]] \
   && [[ "$(docker compose exec postgres psql -U einvoice -d einvoice -tAc "SELECT count(*) FROM invoice_landing WHERE ingested_at IS NULL")" == "0" ]]; do
  sleep 2
done

run docker compose exec postgres psql -U einvoice -d einvoice -c "SELECT i.invoice_id, i.line_no, i.line_value, i.currency, i.threshold_band_id AS band, i.threshold_tau1 AS tau1, round((p.predictions->0->>'confidence')::numeric, 4) AS tier1_conf, i.final_source, i.final_category AS category, i.state FROM invoice_items i LEFT JOIN predictions_log p ON p.item_id = i.id AND p.tier = 'tier1' ORDER BY i.invoice_id, i.line_no;"

run docker compose run --rm einvoice report
