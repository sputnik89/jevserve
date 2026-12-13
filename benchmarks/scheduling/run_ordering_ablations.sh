#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/experiment_common.sh"

condition mixed adaptive prefix-adaptive 2
for policy in without-fast-wait without-warm-continuation without-eviction-avoidance without-emergency-wait; do
    condition mixed adaptive "$policy" 2
done
finish_experiment
