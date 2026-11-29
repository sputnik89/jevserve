#!/usr/bin/env python3
"""Audit saved scheduling runs without executing the model or modifying evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'src'))
from jevbench.contract import digest, model_input, validate_response, write_json
from jevbench.workloads import load_workload
from jevbench.gpu_workloads import tokenizer_tools
from jevbench.nanojev import pack_requests
from jevbench.ordering import prepare_ordered_examples
from jevserve.jevsched.types import Shape
from jevserve.jevsched.audit import audit_replay, require
from jevserve.jevsched.scheduler import SchedulerConfig
from dataclasses import asdict
from types import SimpleNamespace


def verify_sources(directory, metadata):
    path = directory / 'source.tar.gz'
    require(digest(path) == metadata['source_archive_sha256'], 'Source archive hash differs')
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        require(len(members) == len(metadata['source_hashes']) and
                {m.name for m in members} == set(metadata['source_hashes']), 'Source archive coverage differs')
        for member in members:
            require(member.isfile(), 'Source archive contains a non-file')
            require(hashlib.sha256(archive.extractfile(member).read()).hexdigest() == metadata['source_hashes'][member.name],
                    'Archived source hash differs')


def saved_replays(directory, metadata, summary):
    args = metadata['arguments']
    count = args['repeats']
    require(type(count) is int and count > 0, 'Invalid replay count')
    names = [f'replay-{i:03d}.json' for i in range(count)]
    require(set(summary['replay_sha256']) == set(names) and len(summary['runs']) == count, 'Missing measured replay')
    config = SchedulerConfig(args['policy'], int(args['gpu_budget_gib'] * 1024**3),
                             int(args['history_budget_gib'] * 1024**3), args['max_wait_seconds'])
    for i, name in enumerate(names):
        path = directory / name
        require(digest(path) == summary['replay_sha256'][name], 'Saved replay hash differs')
        result = json.loads(path.read_text())
        memory = result['memory']
        require(memory['status'] == 'measured' and memory['budget_satisfied'] is True, 'Allocator budget was exceeded or unmeasured')
        require(memory['budget_bytes'] == config.memory_budget_bytes and
                0 <= memory['peak_allocated_bytes'] <= memory['peak_reserved_bytes'] <= config.memory_budget_bytes,
                'Measured allocator values violate the configured budget')
        require(result['scheduler']['config'] == asdict(config), 'Scheduling config changed between run and replay')
        require(result['scheduler']['execution'] == metadata['executor'], 'Fixed backend changed between run and replay')
        for key, value in metadata['timing_model_parameters'].items():
            require(result['scheduler']['timing_model'][key] == value, 'Timing prior changed between run and replay')
        for key, arg in [('slo_seconds', 'slo_seconds'), ('trajectory_arrival_interval_seconds', 'arrival_interval_seconds'),
                         ('successor_think_seconds', 'think_seconds')]:
            require(result['arrival_model'][key] == args[arg], 'Arrival model changed between run and replay')
        require(result['arrival_model'].get('active_sessions') == args.get('active_sessions'), 'Active session limit changed')
        seeds = args.get('trajectory_seeds')
        require(seeds is None or len(seeds) == count, 'Missing paired seeds')
        require(result['arrival_model'].get('trajectory_seed') == (seeds[i] if seeds else None), 'Trajectory seed changed')
        require(summary['runs'][i] == {k: result[k] for k in ('complete', 'metrics', 'memory')}, 'Summary differs from measured replay')
        yield name, result


def verify_run(run, workload, checkpoint, reference, out=None):
    a = SimpleNamespace(run=Path(run), workload=Path(workload), checkpoint=Path(checkpoint),
                        reference=Path(reference), out=Path(out) if out is not None else None)
    require(a.out is None or not a.out.exists(), 'Use a new audit output path')
    read = lambda p: json.loads(p.read_text())
    meta, summary = read(a.run / 'run.json'), read(a.run / 'summary.json')
    verify_sources(a.run, meta)
    rows, manifest = load_workload(a.workload)
    refmeta = read(a.reference / 'summary.json')
    if 'source_archive_sha256' in refmeta:
        verify_sources(a.reference, refmeta)
    require(meta['workload_sha256'] == refmeta['workload_sha256'] == manifest['requests_sha256'], 'Workload identity differs')
    identity = meta['executor']['model']
    for key in ('checkpoint_sha256', 'tokenizer_sha256', 'precision'):
        require(identity[key] == refmeta['executor'][key], 'Model identity differs: ' + key)
    order = meta['executor']['prompt_order']
    require(order == refmeta['executor']['prompt_order'], 'Prompt order differs')
    require(meta['gpu_uuid'] == refmeta['gpu_uuid'], 'GPU identity differs')
    require(refmeta['config']['strategy'] in ('full-path-microbatching', 'full-path-batching'), 'Reference must be independent')
    refpath = a.reference / 'replay-000.json'
    require(digest(refpath) == refmeta['replay_sha256'][refpath.name], 'Reference replay hash differs')
    refresult = read(refpath)
    require(refresult['complete'], 'Independent reference is incomplete')
    reference = refresult['records']
    for row in rows:
        require(validate_response(row, reference[row['id']]['response']) == reference[row['id']]['decoded'], 'Invalid reference')
    tokenizer, upstream, _ = tokenizer_tools(a.checkpoint)
    shapes = {}
    for row in rows:
        payload, _ = pack_requests([model_input(row)])
        ex, = prepare_ordered_examples(payload, tokenizer, identity['max_length'], upstream, order)
        suffixes = [tokenizer.encode(f'Candidate:\n{text}\nDecision:', add_special_tokens=False) + [tokenizer.eos_token_id]
                    for text in ex['candidate_texts']]
        prefix = ex['leaf_tokens'][0][:-len(suffixes[0])]
        require(all(path == prefix + suffix for path, suffix in zip(ex['leaf_tokens'], suffixes)), 'Noncommon prefix')
        shapes[row['id']] = Shape(tuple(prefix), tuple(map(len, suffixes)))
    audits = {}
    for name, result in saved_replays(a.run, meta, summary):
        audits[name] = audit_replay(rows, result, shapes, reference, validate_response)
    verification = {'status': 'accepted', 'workload_sha256': manifest['requests_sha256'],
                      'run_sha256': digest(a.run / 'run.json'), 'summary_sha256': digest(a.run / 'summary.json'),
                      'reference_summary_sha256': digest(a.reference / 'summary.json'), 'replays': audits}
    if a.out is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(a.out, verification)
    return verification, rows, shapes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True, help='Pinned tokenizer/model metadata; weights not loaded')
    p.add_argument('--reference', type=Path, required=True, help='Same-order independent worker directory')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    verification, _, _ = verify_run(a.run, a.workload, a.checkpoint, a.reference, a.out)
    audits = verification['replays']
    print(f'Accepted {len(audits)} replays; exact-token provenance and independent outputs verified.')


if __name__ == '__main__':
    main()
