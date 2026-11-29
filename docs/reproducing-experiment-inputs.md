# Reconstruct experiment inputs

Use the environment from the [experiment README](../experiments/README.md). Run these commands from the repository root only when the frozen inputs are missing. They download pinned public data and create new directories; existing evidence stays unchanged.

## Short workloads

This recreates the original public sampling and controlled short streams. The four assertions check request contents against the completed study. New manifests describe this reconstruction rather than copying historical provenance.

```sh
export JEV_SHORT_INPUTS="$PWD/data/experiment-inputs/$JEV_RUN_ID-short"
python - <<'PY'
import copy
import os
from pathlib import Path
from jevbench.gpu_workloads import prepare_tasks
from jevbench.evolving_workloads import evolving_rows, validate_episodes
from jevbench.workloads import freeze, load_workload

root = Path(os.environ['JEV_SHORT_INPUTS'])
root.mkdir(parents=True, exist_ok=False)
def save(name, rows, provenance, expected):
    validate_episodes(rows)
    manifest = freeze(rows, root / name, provenance)
    assert manifest['requests_sha256'] == expected, name
    print(name, manifest['request_count'], manifest['requests_sha256'])

for partition, expected in [
    ('dev', '287ca8f54243e911986520cc42ab78e223612c5e8368f9958e99c28215536242'),
    ('eval', '3d9bc7126a0a97c59b0dd5fb1d2e8df3d416a95448794becb1e579983532fffa'),
]:
    native = root / ('public-native-' + partition)
    prepare_tasks(native, partition=partition, limit=64, seed=0)
    rows, manifest = load_workload(native)
    name = 'public-' + partition
    for step, row in enumerate(rows):
        row['metadata'].update(episode_id=name, step=step, episode_steps=len(rows))
    save(name, rows, {'kind': 'public_request_stream', 'source_manifest': manifest}, expected)

settings = dict(records=8, steps=6, episodes=1, regions=['front', 'end'])
save('evolving-short', list(evolving_rows(**settings)),
     {'kind': 'generated_evolving', 'settings': settings},
     '169f3f5ae6323b17c0a789720c278e0fdf75e51366cb0c6d871d677809af8c91')
rows = list(evolving_rows(domains=['key-value'], records=8, steps=12, episodes=1, regions=['front']))
initial = copy.deepcopy(rows[0])
for i, row in enumerate(rows):
    row['states'] = copy.deepcopy(initial['states'])
    row['gold'] = copy.deepcopy(initial['gold'])
    for candidate in row['states'][0]['questions'][0]['candidates']:
        candidate['text'] = f"The current value is {candidate['id']}. Answer label revision {i // 2}."
    row['metadata'].update(state_version=0, events_before_read=[], candidate_revision=i // 2)
save('candidate-edits', rows, {'kind': 'candidate_text_revision_stream', 'reads': 12},
     'fef69e97a842ec861985f3759a4b2041cf57a1466da4a44c45b2cbb758f40609')
PY
```

## Long workloads

The preparation script checks the pinned Jev Decisions test-shard hash, selects the original 25 four-decision trajectories, and freezes four other trajectories for development. It checks the pilot request hash against the completed study. Scanning and tokenizing the full shard can take substantial CPU time; reuse verified frozen inputs when available.

```sh
export JEV_LONG_INPUTS="$PWD/data/experiment-inputs/$JEV_RUN_ID-long"
JEV_SHARD=$(python - <<'PY'
from huggingface_hub import hf_hub_download
from jevbench.decisions import DATASET, REVISION, SHARD
print(hf_hub_download(DATASET, SHARD, revision=REVISION, repo_type='dataset'))
PY
)
python experiments/real-decision-sharing/prepare.py \
  --shard "$JEV_SHARD" --checkpoint "$JEV_CHECKPOINT" \
  --out "$JEV_LONG_INPUTS" --workers 4
```

Continue with the run commands in the experiment README, keeping these input variables in the same shell.
