#!/usr/bin/env bash
# Backfills the synthetic series (written by `forge data promql`) into TSDB blocks and starts the seeded Prometheus
# on 127.0.0.1:8190. Uses promtool from the same image the compose service runs.
set -euo pipefail
cd "$(dirname "$0")/.."
SEED=data/promql/seed
test -f "$SEED/seed.om" || { echo "run: forge data promql --version v1" >&2; exit 1; }
rm -rf "$SEED/tsdb"
docker run --rm -v "$PWD/$SEED":/work --entrypoint promtool prom/prometheus:v3.5.0 \
  tsdb create-blocks-from openmetrics --max-block-duration=24h /work/seed.om /work/tsdb
docker compose --profile promql up -d prometheus
