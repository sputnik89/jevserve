#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/experiment_common.sh"

for workload in mixed short long; do
    systems "$workload" 2
done
finish_experiment
