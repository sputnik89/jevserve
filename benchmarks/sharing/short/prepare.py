"""Freeze the four short streams and verify the paper's request hashes."""
import argparse
import copy
from pathlib import Path
from benchmarks.common.inputs import SHORT
from backend.workloads.public import prepare_tasks
from backend.workloads.evolving import evolving_rows, validate_episodes
from backend.workloads.io import freeze, load_workload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    root = parser.parse_args().out
    root.mkdir(parents=True, exist_ok=False)

    def save(name, rows, provenance):
        validate_episodes(rows)
        manifest = freeze(rows, root / name, provenance)
        if manifest['requests_sha256'] != SHORT[name]:
            raise ValueError(f"{name}: {manifest['requests_sha256']}")
        print(name, manifest['request_count'], manifest['requests_sha256'])

    for partition in ('dev', 'eval'):
        native = root / ('public-native-' + partition)
        prepare_tasks(native, partition=partition, limit=64, seed=0)
        rows, manifest = load_workload(native)
        name = 'public-' + partition
        for step, row in enumerate(rows):
            row['metadata'].update(episode_id=name, step=step, episode_steps=len(rows))
        save(name, rows, {'kind': 'public_request_stream', 'source_manifest': manifest})

    settings = dict(records=8, steps=6, episodes=1, regions=['front', 'end'])
    save('evolving-short', list(evolving_rows(**settings)),
         {'kind': 'generated_evolving', 'settings': settings})

    rows = list(evolving_rows(domains=['key-value'], records=8, steps=12, episodes=1, regions=['front']))
    initial = copy.deepcopy(rows[0])
    for i, row in enumerate(rows):
        row['states'] = copy.deepcopy(initial['states'])
        row['gold'] = copy.deepcopy(initial['gold'])
        for candidate in row['states'][0]['questions'][0]['candidates']:
            candidate['text'] = f"The current value is {candidate['id']}. Answer label revision {i // 2}."
        row['metadata'].update(state_version=0, events_before_read=[], candidate_revision=i // 2)
    save('candidate-edits', rows, {'kind': 'candidate_text_revision_stream', 'reads': 12})


if __name__ == '__main__':
    main()
