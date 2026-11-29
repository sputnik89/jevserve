#!/usr/bin/env python3
"""Frozen, resumable cross-request-only experiment matrix; fresh worker per run."""
import argparse
import copy
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor

# Run from benchmark/ with the pinned environment, without installing the package.
BENCHMARK = Path(__file__).resolve().parents[3] / "benchmark"
sys.path.insert(0, str(BENCHMARK))
from jevbench.cli import verify
from jevbench.contract import canonical, digest, loads, read_json, write_json
from jevbench.evolving_workloads import evolving_rows, validate_episodes
from jevbench.gpu_workloads import audit_workload, prepare_tasks, prepare_token_grid
from jevbench.ordering_experiment import compare_matrix, condition_directory
from jevbench.workloads import freeze, load_workload


def as_stream(rows, episode):
    rows = copy.deepcopy(list(rows))
    for step, row in enumerate(rows):
        row.setdefault('metadata', {}).update(episode_id=episode, step=step, episode_steps=len(rows))
    return rows


def prepare(root, checkpoint, preserved):
    workloads = root / 'workloads'
    workloads.mkdir(exist_ok=True)
    specs = []

    def save(name, rows, provenance, ordering=False):
        out = workloads / name
        if not out.exists():
            validate_episodes(rows)
            freeze(rows, out, provenance)
        frozen, manifest = load_workload(out)
        audit = root / 'audits' / (name + '.json')
        if not audit.exists():
            audit_workload(out, checkpoint, audit)
        specs.append({'name': name, 'requests': len(frozen), 'ordering': ordering,
                      'sha256': manifest['requests_sha256'], 'path': str(out)})

    examples = [loads(line) for line in Path('examples/requests.jsonl').read_text().splitlines() if line.strip()]
    save('smoke', as_stream(examples, 'smoke'), {'kind': 'integration_payloads', 'cross_request_stream': True})
    # Preserve the exact historical development sample when present, independently
    # of its obsolete execution results. Otherwise recreate from pinned sources.
    dev_hash = '01bc6a2b3fb3dc8e191bd72ec9cb315afc30d18610dbf95ac99ec5e487398ffd'
    for partition in ('dev', 'eval'):
        native = workloads / ('public-native-' + partition)
        if not native.exists():
            candidate = preserved / dev_hash
            if partition == 'dev' and candidate.is_dir():
                rows, manifest = load_workload(candidate)
                freeze(rows, native, {'kind': 'preserved_frozen_input', 'source_manifest': manifest})
            else:
                prepare_tasks(native, partition=partition, limit=64, seed=0)
        rows, manifest = load_workload(native)
        save('public-' + partition, as_stream(rows, 'public-' + partition),
             {'kind': 'public_request_stream', 'source_manifest': manifest,
              'order': 'Original frozen mixed request order; no artificial state merging'})

    native = workloads / 'token-grid-native'
    if not native.exists():
        prepare_token_grid(native, checkpoint)
    rows, manifest = load_workload(native)
    # Nine genuine shape requests per state/sample. Reorder whole requests only;
    # never split candidate paths/questions into requests.
    groups = {}
    for row in rows:
        key = (row['metadata']['state_prefix_tokens'], hashlib.sha256(row['states'][0]['text'].encode()).hexdigest())
        groups.setdefault(key, []).append(row)
    stream = []
    for index, (_, group) in enumerate(sorted(groups.items())):
        group.sort(key=lambda r: (len(r['states'][0]['questions']), len(r['states'][0]['questions'][0]['candidates'])))
        stream.extend(as_stream(group, f'token-grid-state-{index}'))
    for length in (64, 512, 2048):
        subset = [r for r in stream if r['metadata']['state_prefix_tokens'] == length]
        save(f'token-grid-t{length}', subset,
             {'kind': 'full_token_grid_length_stream', 'source_manifest': manifest,
              'state_prefix_tokens': length,
              'order': 'Group exact same state/sample; ascending questions/candidates',
              'shape_cells': 9, 'state_samples': 3,
              'partition_reason': 'Keep each worker within the cluster three-hour allocation limit'})
    long_row = next(r for r in rows if r['metadata']['state_prefix_tokens'] == 2048
                    and len(r['states'][0]['questions']) == 4
                    and len(r['states'][0]['questions'][0]['candidates']) == 8)
    repeated = []
    for i in range(6):
        row = copy.deepcopy(long_row)
        row['id'] = 'long-synthetic-read-' + str(i)
        repeated.append(row)
    save('long-synthetic', as_stream(repeated, 'long-synthetic'),
         {'kind': 'unchanged_read_stream', 'reads': 6, 'state_prefix_tokens': 2048,
          'questions': 4, 'candidates': 8, 'labels': None})

    settings = {
        'evolving-short': dict(records=8, steps=6, episodes=1, regions=['front', 'end']),
        'evolving-long': dict(domains=['key-value'], records=128, steps=8, episodes=1,
                             regions=['front'], detailed=True),
        'evolving-full': dict(records=32, steps=12, episodes=2, representations=['snapshot', 'history']),
        'query-switch': dict(domains=['inventory', 'workflow'], records=128, steps=24, episodes=4,
                             regions=['front'], detailed=True, reads_per_write=3,
                             query_count=2, query_switch_every=6),
    }
    for name, config in settings.items():
        save(name, list(evolving_rows(**config)), {'kind': 'generated_evolving', 'settings': config}, True)
    candidate_rows = list(evolving_rows(domains=['key-value'], records=8, steps=12, episodes=1, regions=['front']))
    initial = candidate_rows[0]
    for i, row in enumerate(candidate_rows):
        row['states'] = copy.deepcopy(initial['states'])
        row['gold'] = copy.deepcopy(initial['gold'])
        for candidate in row['states'][0]['questions'][0]['candidates']:
            candidate['text'] = f"The current value is {candidate['id']}. Answer label revision {i // 2}."
        row['metadata'].update(state_version=0, events_before_read=[], candidate_revision=i // 2)
    save('candidate-edits', candidate_rows,
         {'kind': 'candidate_text_revision_stream', 'reads': 12,
          'state_and_question_fixed': True, 'candidate_ids_and_gold_fixed': True}, True)
    return specs


def build_plan(specs, checkpoint):
    rng = random.Random(0)
    trials = []
    for spec in specs:
        policies = [('independent', 'state-first'), ('state-only', 'state-first'), ('blind', 'state-first')]
        if spec['ordering']:
            policies += [('independent', 'question-first'), ('blind', 'question-first')]
        rng.shuffle(policies)
        for policy, order in policies:
            trials.append(dict(id=f"main/{spec['name']}/{policy}-{order}", section='main',
                workload=spec['name'], policy=policy, order=order, batch_size=1, budget=None))
    # Complete documented budget values plus a deliberately infeasible 2 GiB
    # boundary. Unsupported cached batching is explicit, not silently omitted.
    budgets = [2, 3, 8, 12, 16, 20]
    budget_trials = []
    unsupported = []
    for budget, policy, batch in itertools.product(budgets, ['independent', 'state-only', 'blind'], [1, 2, 4, 8]):
        record = dict(id=f'budget/g{budget}/{policy}-b{batch}', section='budget', workload='evolving-short',
                      policy=policy, order='state-first', batch_size=batch, budget=budget)
        if policy != 'independent' and batch != 1:
            unsupported.append({**record, 'status': 'unsupported', 'reason': 'Cached executor accepts one whole request per call'})
        else:
            budget_trials.append(record)
    rng.shuffle(budget_trials)
    return trials + budget_trials, unsupported


def aggregate(root, specs, trials, unsupported, complete=False):
    records = []
    for trial in trials:
        out = root / 'runs' / trial['id']
        receipt = out.parent / (out.name + '.receipt.json')
        if not receipt.exists():
            continue
        record = {**trial, **read_json(receipt)}
        if (out / 'summary.json').exists():
            summary = read_json(out / 'summary.json')
            record.update(metrics=summary['metrics'], validation=summary['validation'],
                          uncertainty=summary['uncertainty'], accuracy_counts=summary['accuracy_counts'],
                          accuracy_by_family=summary['accuracy_by_family'])
            if trial['policy'] != 'independent' and summary['validation']['complete']:
                replay = read_json(out / 'replay-000.json')
                reads = replay['execution_diagnostics']['reads']
                record['reuse_diagnostics'] = {key: sum(r[key] for r in reads)
                                               for key in ('reused_tokens', 'computed_tokens')}
        records.append(record)
    report = {'schema_version': 1, 'scope': 'cross_request_only', 'precision': 'fp32', 'seed': 0,
              'warmup_replays': 1, 'measured_replays': 5, 'batch_questions': 1, 'cache_tokens': 4096,
              'memory_components': False,
              'cache_policy': 'Previous completed request; immutable snapshot; input-order total-slot admission',
              'absolute_tolerance': 1e-5, 'workloads': specs, 'trials_planned': len(trials),
              'execution_layout': read_json(root / 'execution-layout.json') if (root / 'execution-layout.json').exists() else None,
              'trials_finished': len(records), 'complete': complete, 'runs': records,
              'unsupported_configurations': unsupported,
              'limits': ['No planner or packed-tree executor is part of this study.',
                         'Token-grid throughput is per fixed length stream, not individual shape-cell throughput.',
                         'Cached request batches larger than one are unsupported; no batching-capacity claim.',
                         'Generated labeled tasks are controlled workloads, not collected application traces.',
                         'Few trajectory clusters and five repeats limit statistical confidence.']}
    write_json(root / 'metrics.json', report)
    lines = ['# Cross-request-only experiment results', '',
             'FP32; one warm-up and five measured replays; original heads; request batch size 1 except declared baseline sweeps.', '',
             '| Experiment | Policy / order | Batch | Budget GiB | Requests/s | Accuracy % | Peak allocated GiB | Complete | Equivalence |',
             '|---|---|---:|---:|---:|---:|---:|---|---|']
    for r in records:
        m = r.get('metrics', {})
        fmt = lambda v, scale=1: 'N/A' if v is None else f'{v * scale:.4f}'
        equivalence = r.get('equivalence', {}).get('passed')
        lines.append(f"| {r['section']}/{r['workload']} | {r['policy']} / {r['order']} | {r['batch_size']} | "
                     f"{r['budget'] if r['budget'] is not None else 'none'} | {fmt(m.get('request_throughput_rps'))} | "
                     f"{fmt(m.get('request_accuracy'), 100)} | {fmt(m.get('peak_allocated_gpu_gib'))} | "
                     f"{r.get('validation', {}).get('complete', False)} | {equivalence if equivalence is not None else r.get('equivalence_error', 'pending')} |")
    lines += ['', f"Finished {len(records)}/{len(trials)} executable configurations; {len(unsupported)} explicitly unsupported cached batch configurations.",
              '', 'Failures/infeasible budgets remain in metrics.json and worker logs. N/A accuracy means unlabeled synthetic input.',
              'Throughput is whole-stream throughput; family accuracy is in metrics.json. No per-family throughput is inferred from aggregate time.']
    (root / 'scorecard.md').write_text('\n'.join(lines) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--preserved', required=True)
    parser.add_argument('--progress-dir')
    args = parser.parse_args()
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = str(Path(args.checkpoint).resolve())
    progress = Path(args.progress_dir) if args.progress_dir else None
    specs = prepare(root, checkpoint, Path(args.preserved))
    spec_by_name = {s['name']: s for s in specs}
    trials, unsupported = build_plan(specs, checkpoint)
    write_json(root / 'plan.json', {'workloads': specs, 'trials': trials, 'unsupported': unsupported,
                                  'source_sha256': digest(__file__)})

    def publish(complete=False):
        report = aggregate(root, specs, trials, unsupported, complete)
        if progress:
            progress.mkdir(exist_ok=True, parents=True)
            for name in ('metrics.json', 'scorecard.md', 'plan.json'):
                tmp = progress / (name + '.tmp')
                tmp.write_bytes((root / name).read_bytes())
                tmp.replace(progress / name)
        return report

    gpu_ids = [v for v in os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',') if v]
    gpu_ids = gpu_ids[:4]
    if not gpu_ids:
        raise RuntimeError('No allocated GPU devices')
    allowed_cpus = sorted(os.sched_getaffinity(0))[:len(gpu_ids)*4 + 4]
    cpu_slots = [allowed_cpus[i*4:(i+1)*4] if len(allowed_cpus) >= len(gpu_ids)*4 else []
                 for i in range(len(gpu_ids))]
    parent_cpus = allowed_cpus[len(gpu_ids)*4:]
    if parent_cpus:
        os.sched_setaffinity(0, parent_cpus)

    def slot_for(trial):
        name = trial['workload']
        if len(gpu_ids) == 2:
            return 0 if name in ('token-grid-t2048', 'token-grid-t512') else 1
        desired = (0 if name == 'token-grid-t2048' else 1 if name == 'token-grid-t64'
                   else 2 if name == 'token-grid-t512' else 3)
        return min(desired, len(gpu_ids)-1)

    buckets = [[] for _ in gpu_ids]
    for number, trial in enumerate(trials):
        buckets[slot_for(trial)].append((number, trial))
    if len(gpu_ids) > 1:
        buckets[0].sort(key=lambda pair: 0 if pair[1]['workload'] == 'token-grid-t2048' else 1)
    write_json(root / 'execution-layout.json', {
        'gpu_devices': gpu_ids, 'cpu_slots': cpu_slots, 'parent_cpus': parent_cpus,
        'gpus_per_individual_run': 1,
        'trial_queues': [[t['id'] for _, t in bucket] for bucket in buckets],
        'policy': 'Pin every strategy/order for a workload, including its budget sweep, to the same allocated GPU',
        'retained_runs': [t['id'] for t in trials if
            (root / 'runs' / t['id']).parent.joinpath(Path(t['id']).name + '.receipt.json').exists()],
        'workload_slots': {spec['name']: slot_for({'workload': spec['name']}) for spec in specs}})
    report_lock = threading.Lock()
    publish()

    def run_bucket(slot):
        for number, trial in buckets[slot]:
            out = root / 'runs' / trial['id']
            receipt = out.parent / (out.name + '.receipt.json')
            if receipt.exists():
                continue
            deadline = float(os.environ.get('JEVBENCH_ALLOCATION_DEADLINE', 'inf'))
            reserve = ((9000 if trial['workload'] == 'token-grid-t2048' else
                        3600 if trial['workload'] == 'token-grid-t512' else 1800)
                       if trial['policy'] == 'independent' and trial['workload'].startswith('token-grid-') else
                       3600 if trial['workload'].startswith('token-grid-') else
                       3600 if trial['workload'] == 'evolving-full' else
                       1800 if trial['workload'] == 'query-switch' else 900)
            if trial['workload'].startswith('token-grid-') and trial['policy'] != 'independent':
                observed = []
                for policy in ('state-only', 'blind'):
                    prior = root / 'runs/main' / trial['workload'] / (policy + '-state-first.receipt.json')
                    if prior.exists():
                        value = read_json(prior)
                        if value['exit_code'] == 0:
                            observed.append(value['wall_seconds_including_setup'])
                if observed:
                    reserve = min(9000, max(900, max(observed) * 2.2 + 300))
            if time.time() + reserve > deadline:
                with report_lock:
                    write_json(root / 'checkpoint.json', {'next_trial': trial['id'],
                               'remaining_seconds': deadline - time.time(), 'reserve_seconds': reserve,
                               'reason': 'Resume in a fresh allocation before starting another complete worker'})
                    publish()
                print('CHECKPOINT before ' + trial['id'], flush=True)
                return False
            out.parent.mkdir(parents=True, exist_ok=True)
            config = {'checkpoint_dir': checkpoint, 'precision': 'fp32', 'batch_questions': 1,
                      'seed': 0, 'cache_tokens': 4096, 'prompt_order': trial['order'], 'memory_components': False}
            if trial['policy'] == 'state-only':
                executor = 'jevbench.cached_prefix:p1'
            else:
                executor = 'jevbench.ordering:ordered'
                config['execution_strategy'] = 'independent' if trial['policy'] == 'independent' else 'prefix'
            config_path = out.parent / (out.name + '.config.json')
            write_json(config_path, config)
            cmd = [sys.executable, '-m', 'jevbench', 'run', '--workload', spec_by_name[trial['workload']]['path'],
                   '--out', str(out), '--executor', executor, '--executor-config', str(config_path),
                   '--device', 'cuda:0', '--batch-size', str(trial['batch_size']), '--warmup', '1', '--repeats', '5']
            if trial['batch_size'] == 1:
                cmd.append('--episode-stream')
            if trial['budget'] is not None:
                cmd += ['--budget-gib', str(trial['budget'])]
            print(f"START {number+1}/{len(trials)} {trial['id']}", flush=True)
            started = time.time()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_ids[slot])
            cpus = cpu_slots[slot]
            if cpus:
                cmd = ['taskset', '-c', ','.join(map(str, cpus))] + cmd
            with (out.parent / (out.name + '.log')).open('w') as log:
                process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            record = {'exit_code': process.returncode, 'wall_seconds_including_setup': time.time() - started,
                      'command': cmd, 'cuda_visible_devices': gpu_ids[slot], 'cpu_affinity': cpus,
                      'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'status': 'completed' if process.returncode == 0 else 'failed_or_infeasible'}
            with report_lock:
                write_json(receipt, record)
                print(f"END {number+1}/{len(trials)} {trial['id']} exit={process.returncode}", flush=True)
                publish()

        return True

    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as workers:
        finished = list(workers.map(run_bucket, range(len(gpu_ids))))
    if not all(finished):
        publish()
        return 75

    # Verify every completed nonreference run; never hide numerical or decoded-answer failures.
    for trial in trials:
        out = root / 'runs' / trial['id']
        receipt = out.parent / (out.name + '.receipt.json')
        record = read_json(receipt)
        reference = root / 'runs' / f"main/{trial['workload']}/independent-{trial['order']}"
        if reference == out:
            record['equivalence'] = {'passed': True, 'reference': True}
        elif (out / 'summary.json').exists() and (reference / 'summary.json').exists():
            check = out.parent / (out.name + '.equivalence.json')
            try:
                record['equivalence'] = read_json(check) if check.exists() else verify(out, reference, check, 1e-5)
            except Exception as exc:
                record['equivalence_error'] = f'{type(exc).__name__}: {exc}'
        write_json(receipt, record)

    # Reuse exact main-run artifacts for the four-condition analysis, avoiding
    # duplicate measurements. Relative symlinks remain valid in exported bundles.
    for spec in specs:
        if not spec['ordering']:
            continue
        group = root / 'ordering' / spec['name']
        group.mkdir(parents=True, exist_ok=True)
        for key, policy, order in [('A', 'independent', 'state-first'), ('B', 'blind', 'state-first'),
                                    ('C', 'independent', 'question-first'), ('D', 'blind', 'question-first')]:
            link = group / condition_directory(key)
            if not link.exists():
                link.symlink_to(os.path.relpath(root / 'runs' / f"main/{spec['name']}/{policy}-{order}", group), target_is_directory=True)
        if not (group / 'comparison.json').exists():
            try:
                compare_matrix(spec['path'], group, group / 'comparison.json')
            except Exception as exc:
                write_json(group / 'comparison-failure.json', {'error': f'{type(exc).__name__}: {exc}'})
    report = publish(True)
    print(canonical({'complete': report['complete'], 'trials_finished': report['trials_finished'],
                     'failed_or_infeasible': sum(r['exit_code'] != 0 for r in report['runs'])}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
