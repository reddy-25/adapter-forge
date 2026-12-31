#!/usr/bin/env bash
# Runs one heavy job (training, sweeps, local-model evals, serving) under the shared machine lock.
# Waits while another project holds ~/.ai-projects-heavy.lock and always releases it on exit.
set -euo pipefail
LOCK="${HOME}/.ai-projects-heavy.lock"
until mkdir "$LOCK" 2>/dev/null; do
  echo "lock held by: $(cat "$LOCK/owner" 2>/dev/null || echo unknown); retrying in 120s" >&2
  sleep 120
done
trap 'rm -rf "$LOCK"' EXIT INT TERM
echo "adapter-forge $(date -u +%Y-%m-%dT%H:%M:%SZ) $*" > "$LOCK/owner"
"$@"
