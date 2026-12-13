#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/experiment_common.sh"

condition mixed fixed fifo 2
condition mixed adaptive fifo 2
condition mixed adaptive prefix-adaptive 2
finish_experiment
