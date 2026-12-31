#!/usr/bin/env bash
# Waits for batch A, then runs B and C, each taking the lock separately so other projects can run in between.
cd "$(dirname "$0")/.."
until grep -q "batch A done" outputs/logs/m1_batch_a.log 2>/dev/null; do sleep 60; done
sleep 90
scripts/with_lock.sh scripts/m1/batch_b.sh > outputs/logs/m1_batch_b.log 2>&1
sleep 90
scripts/with_lock.sh scripts/m2/batch_c.sh > outputs/logs/m2_batch_c.log 2>&1
sleep 90
scripts/with_lock.sh scripts/m3/batch_d.sh > outputs/logs/m3_batch_d.log 2>&1
sleep 90
scripts/with_lock.sh scripts/m4/batch_e.sh > outputs/logs/m4_batch_e.log 2>&1
