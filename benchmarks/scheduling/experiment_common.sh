# Shared by the four CUDA experiment entry points. Paths are relative to the repo root.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
source scripts/benchmark_env.sh
inputs=$INPUTS
checkpoint=${CHECKPOINT:-$JEV_CHECKPOINT}
python_bin=${PYTHON_BIN:-python3}
campaign=${RUN_ROOT:-local/runs/adaptive-scheduling/prefix-adaptive-evaluation}
smoke=${SMOKE_WORKLOAD:-$JEV_LONG_INPUTS/development}
mode=run
filter=
found=0
case "${1:-}" in
    --list) mode=list; shift ;;
    --only) filter=${2:?Supply a condition ID from --list}; shift 2 ;;
    --help|-h)
        echo "Usage: bash $0 [--list | --only CONDITION]"
        echo 'GPU settings: RUN_ROOT, CHECKPOINT, PYTHON_BIN, INPUTS, SMOKE_WORKLOAD'
        exit 0 ;;
esac
if (( $# )); then echo "Unexpected argument: $1" >&2; exit 2; fi

start_campaign() {
    mkdir -p "$campaign"
    # Concurrent experiments on the same GPU would contaminate timings.
    exec 9>"$campaign/.lock"
    flock -n 9 || { echo "Campaign already in use: $campaign" >&2; exit 1; }
    local identity
    identity=$(PYTHONPATH="src:." "$python_bin" - "$inputs" "$smoke" "$checkpoint" <<'PY'
import json, sys
from pathlib import Path
import torch
from scheduler.provenance import source_paths
from benchmarks.common.inputs import LONG, SCHEDULING
from benchmarks.scheduling.matrix import paper_conditions
from backend.contract import digest
from backend.model.nanojev import verify_bundle
from backend.workloads.io import load_workload
inputs, smoke, checkpoint = map(Path, sys.argv[1:])
repo = Path.cwd()
workloads = {name: load_workload(inputs/'workloads'/name)[1]['requests_sha256'] for name in SCHEDULING}
if workloads != SCHEDULING or load_workload(smoke)[1]['requests_sha256'] != LONG['development']:
    raise ValueError('Wrong scheduling inputs or development smoke workload')
plan = json.loads((inputs/'plan.json').read_text())
if plan.get('conditions') != list(paper_conditions()):
    raise ValueError('Prepare the paper inputs with benchmark prepare --paper')
if json.loads((inputs/'timing.json').read_text()) != json.loads(
        (repo/'benchmarks/scheduling/configs/benchmark.json').read_text())['timing']:
    raise ValueError('Timing parameters differ from paper')
print(json.dumps(dict(
    gpu=str(torch.cuda.get_device_properties(0).uuid),
    model=verify_bundle(checkpoint),
    source={str(p.relative_to(repo)): digest(p) for p in source_paths(repo)},
    workloads=workloads,
    smoke=LONG['development'],
    timing=digest(inputs/'timing.json'),
), sort_keys=True))
PY
)
    if [[ -e "$campaign/identity.json" ]]; then
        if [[ $(cat "$campaign/identity.json") != "$identity" ]]; then
            echo 'GPU, source, checkpoint, or inputs changed. Use a new RUN_ROOT.' >&2
            exit 1
        fi
    else
        printf '%s\n' "$identity" > "$campaign/identity.json"
    fi
    if [[ ! -e "$campaign/preflight/validation.json" ]]; then
        PYTHONPATH="src:." "$python_bin" -m scheduler.cli.gpu_validate --checkpoint "$checkpoint" \
            --workload "$smoke" --out "$campaign/preflight"
    fi
}

condition() {
    local workload=$1 backend=$2 policy=$3 budget=$4
    local id="$workload/$backend/$policy/${budget}gib"
    if [[ "$mode" == list ]]; then printf '%s\n' "$id"; return; fi
    if [[ -n "$filter" && "$filter" != "$id" ]]; then return; fi
    if (( found == 0 )); then start_campaign; fi
    found=1
    local data="$inputs/workloads/$workload" ref="$campaign/references/$workload"
    local out="$campaign/conditions/$id" audit="$campaign/audits/$id.json"
    if [[ ! -e "$ref/summary.json" ]]; then
        PYTHONPATH="src:." "$python_bin" -m benchmarks.scheduling.benchmark reference \
            --workload "$data" --checkpoint "$checkpoint" --gpu-budget-gib 20 --out "$ref"
    fi
    if [[ ! -e "$out/summary.json" ]]; then
        echo "Measuring $id"
        PYTHONPATH="src:." "$python_bin" -m scheduler.cli.run --out "$out" --workload "$data" --checkpoint "$checkpoint" \
            --backend "$backend" --policy "$policy" --prompt-order state-first --cache-tokens 8192 \
            --gpu-budget-gib 20 --history-budget-gib "$budget" --workspace-reserve-gib 2 \
            --active-sessions 16 --max-wait-seconds 30 --warmup 1 --repeats 5 \
            --trajectory-seeds 0 1 2 3 4 --timing-profile "$inputs/timing.json"
    fi
    local -a verify=("$python_bin" -m scheduler.cli.verify --run "$out" --workload "$data"
                     --checkpoint "$checkpoint" --reference "$ref")
    if [[ -e "$audit" ]]; then
        # Reconstruct the saved result without modifying the original audit.
        local temp
        temp=$(mktemp -d)
        if ! PYTHONPATH="src:." "${verify[@]}" --out "$temp/audit.json" || ! cmp "$audit" "$temp/audit.json"; then
            echo "Audit mismatch for $id. Diagnostic directory: $temp" >&2
            exit 1
        fi
        rm "$temp/audit.json"
        rmdir "$temp"
    else
        PYTHONPATH="src:." "${verify[@]}" --out "$audit"
    fi
}

systems() {
    local workload=$1 budget=$2
    condition "$workload" fixed fifo "$budget"
    condition "$workload" fixed sjf "$budget"
    condition "$workload" fixed cache-first "$budget"
    condition "$workload" adaptive prefix-adaptive "$budget"
}

finish_experiment() {
    if [[ -n "$filter" && "$found" == 0 ]]; then
        echo "Unknown condition: $filter. See --list." >&2
        exit 2
    fi
}
