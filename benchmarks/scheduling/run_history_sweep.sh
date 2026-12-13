#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/experiment_common.sh"

for budget in 2 0 0.5 4; do
    systems mixed "$budget"
done
finish_experiment
