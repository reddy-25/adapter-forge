#!/usr/bin/env bash
# Runs the remaining heavy batches in order, each taking the shared lock separately so other projects can run in
# between.
cd "$(dirname "$0")/.."
for b in m1/batch_b m2/batch_c m3/batch_d m4/batch_e; do
  log="outputs/logs/$(echo $b | tr / _).log"
  grep -q "batch .* done" "$log" 2>/dev/null && continue
  scripts/with_lock.sh "scripts/$b.sh" > "$log" 2>&1
  sleep 30
done
