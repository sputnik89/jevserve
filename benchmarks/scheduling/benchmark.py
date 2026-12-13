#!/usr/bin/env python3
"""Prepare paper campaigns or run the original policy and cache comparison."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
from backend.contract import digest, model_input, validate_response, write_json
from backend.paths import sharing_inputs
from backend.workloads.io import freeze, load_workload
from scheduler.provenance import source_paths
from benchmarks.scheduling.matrix import cells, paper_conditions, workload_rows, replay_metrics, aggregate
from scheduler.audit import require
from scheduler.cli.verify import verify_run, verify_sources, saved_replays


def read(path):
    return json.loads(Path(path).read_text())


def archive_sources(out):
    files = source_paths(REPO)
    with tarfile.open(out / 'source.tar.gz', 'w:gz') as archive:
        for path in files:
            archive.add(path, arcname=str(path.relative_to(REPO)))
    return {'source_hashes': {str(p.relative_to(REPO)): digest(p) for p in files},
            'source_archive_sha256': digest(out / 'source.tar.gz')}


def prepare(args):
    config = read(args.config)
    paper = getattr(args, 'paper', False)
    conditions = list(paper_conditions()) if paper else cells(config)
    if paper:
        require(config == read(HERE / 'configs/benchmark.json'), 'Use the published paper settings')
    short, short_manifest = load_workload(args.short_workload)
    long, long_manifest = load_workload(args.long_workload)
    workloads = workload_rows(short, long)
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = [{'stream': 'short', 'manifest': short_manifest},
              {'stream': 'long', 'manifest': long_manifest}]
    manifests = {}
    for name, rows in workloads.items():
        manifests[name] = freeze(rows, args.out / 'workloads' / name, {
            'scope': 'scheduler policy comparison and cache pressure', 'sources': inputs,
            'transformation': 'Payloads/labels unchanged. Public questions become independent one-step sessions; '
                              'real trajectory metadata preserved; scheduler_cohort added for reporting only.'})
    plan = {'schema_version': 1, 'experiments': ['policy-comparison', 'cache-pressure'],
            'config': config, 'conditions': conditions, 'workloads': manifests,
            'prompt_order': 'state-first', 'precision': 'fp32',
            'sharing_scope': 'within-request plus previous successful request of same trajectory',
            'arrival_model': '16 closed-loop sessions; immediate successors/replacements; seeded trajectory order',
            'timing_prior_status': 'fixed configuration; no offline fitting in this benchmark',
            'budget_labels': 'Configured levels, not claims of measured pressure or capacity; report observed eviction.',
            'performance_status': 'not launched', **archive_sources(args.out)}
    if paper:
        from benchmarks.common.inputs import SCHEDULING, verify_inputs
        verify_inputs(args.out / 'workloads', SCHEDULING)
        plan.update(experiments=['end-to-end', 'execution-ablation', 'ordering-ablations', 'history-sweep'],
                    budget_labels='History budgets in GiB are encoded in the condition IDs.')
    write_json(args.out / 'plan.json', plan)
    write_json(args.out / 'timing.json', config['timing'])
    print(f'Prepared {len(conditions)} unique conditions / {len(conditions) * len(config["seeds"])} measured replays; no GPU work launched.')


def load_plan(path, check_current=False):
    path = Path(path)
    plan = read(path)
    require(plan['schema_version'] == 1 and plan['experiments'] == ['policy-comparison', 'cache-pressure'], 'Unexpected benchmark scope')
    require(plan['conditions'] == cells(plan['config']), 'Condition matrix differs from configuration')
    require(plan['prompt_order'] == 'state-first' and plan['precision'] == 'fp32', 'Fixed backend settings changed')
    verify_sources(path.parent, plan)
    for name, manifest in plan['workloads'].items():
        _, actual = load_workload(path.parent / 'workloads' / name)
        require(actual == manifest, 'Frozen workload manifest differs')
    require(set(plan['workloads']) == {'short', 'long', 'mixed'}, 'Workload coverage differs')
    require(read(path.parent / 'timing.json') == plan['config']['timing'], 'Timing parameters differ')
    if check_current:
        actual = {str(p.relative_to(REPO)): digest(p) for p in source_paths(REPO)}
        require(actual == plan['source_hashes'], 'Source changed after preparation; prepare a new plan or use its archived source')
    return plan


def worker_command(plan_path, plan, cell, checkpoint, out):
    config = plan['config']
    return [sys.executable, '-m', 'scheduler.cli.run',
            '--workload', str(plan_path.parent / 'workloads' / cell['workload']),
            '--checkpoint', str(checkpoint), '--out', str(out), '--policy', cell['policy'],
            '--prompt-order', plan['prompt_order'], '--cache-tokens', str(config['cache_tokens']),
            '--gpu-budget-gib', str(config['gpu_budget_gib']),
            '--history-budget-gib', str(config['history_budgets_gib'][cell['budget']]),
            '--workspace-reserve-gib', str(config['workspace_reserve_gib']),
            '--max-wait-seconds', str(config['max_wait_seconds']), '--active-sessions', str(config['active_sessions']),
            '--timing-profile', str(plan_path.parent / 'timing.json'),
            '--warmup', str(config['warmup']), '--repeats', str(len(config['seeds'])),
            '--trajectory-seeds', *map(str, config['seeds'])]


def check_condition(plan, cell, metadata, reference, gpu_uuid=None):
    config, args = plan['config'], metadata['arguments']
    expected = {'policy': cell['policy'], 'prompt_order': plan['prompt_order'],
                'cache_tokens': config['cache_tokens'], 'gpu_budget_gib': config['gpu_budget_gib'],
                'history_budget_gib': config['history_budgets_gib'][cell['budget']],
                'workspace_reserve_gib': config['workspace_reserve_gib'], 'max_wait_seconds': config['max_wait_seconds'],
                'active_sessions': config['active_sessions'], 'trajectory_seeds': config['seeds'],
                'warmup': config['warmup'], 'repeats': len(config['seeds']),
                'slo_seconds': None, 'arrival_interval_seconds': 0., 'think_seconds': 0.}
    require(all(args.get(k) == v for k, v in expected.items()), 'Condition differs from frozen plan')
    require(metadata['source_hashes'] == reference['source_hashes'] == plan['source_hashes'], 'Worker/reference source differs from frozen plan')
    require(metadata['timing_model_parameters'] == config['timing'], 'Timing parameters differ from plan')
    require(metadata['gpu_uuid'] == reference['gpu_uuid'] and (gpu_uuid is None or metadata['gpu_uuid'] == gpu_uuid),
            'Conditions must use the same physical GPU')
    require(metadata['workload_sha256'] == plan['workloads'][cell['workload']]['requests_sha256'], 'Condition workload differs from plan')


def reference_worker(args):
    from backend.utils.memory import CudaMonitor
    from backend.execution import DecisionExecution
    from scheduler.backend import FixedBackend
    rows, manifest = load_workload(args.workload)
    args.out.mkdir(parents=True, exist_ok=False)
    monitor, backend = None, None
    try:
        monitor = CudaMonitor(budget_bytes=int(args.gpu_budget_gib * 1024**3))
        backend = FixedBackend.load(args.checkpoint)
        independent = DecisionExecution(backend.predictor, backend.upstream,
                                               'full-path-microbatching', 'state-first', microbatch=1)
        identity = {'config': {'strategy': 'full-path-microbatching', 'candidate_microbatch': 1},
                    'executor': {**backend.identity, 'prompt_order': 'state-first'},
                    'gpu_uuid': str(monitor.properties.uuid), 'hardware': monitor.metadata(),
                    'workload_sha256': manifest['requests_sha256'], **archive_sources(args.out)}
        write_json(args.out / 'run.json', identity)
        records = {}
        for row in rows:
            response = independent.predict([model_input(row)])[row['id']]
            records[row['id']] = {'response': response, 'decoded': validate_response(row, response)}
        write_json(args.out / 'replay-000.json', {'complete': True, 'records': records})
        write_json(args.out / 'summary.json', {**identity, 'performance_evidence': False,
                   'replay_sha256': {'replay-000.json': digest(args.out / 'replay-000.json')}})
    except Exception as exc:
        write_json(args.out / 'failure.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        if backend:
            backend.clear()
        if monitor:
            monitor.close()


def invoke(command, directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    log_path = directory.with_name(directory.name + '.log')
    receipt_path = directory.with_name(directory.name + '.receipt.json')
    require(not log_path.exists() and not receipt_path.exists(), 'Preserve previous worker attempts; use a new run directory')
    with log_path.open('x') as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    write_json(receipt_path, {'command': command, 'exit_code': code, 'slurm_job_id': os.getenv('SLURM_JOB_ID')})
    return code


def check_receipt(directory):
    receipt = read(directory.with_name(directory.name + '.receipt.json'))
    require(receipt['exit_code'] == 0, 'Worker did not exit successfully')


def attempted(directory):
    return (directory.exists() or directory.with_name(directory.name + '.log').exists()
            or directory.with_name(directory.name + '.receipt.json').exists())


def run_matrix(args):
    args.plan = args.plan.resolve()
    plan = load_plan(args.plan, check_current=True)
    require(not args.report_out.exists(), 'Use a new report directory')
    require(args.max_conditions is None or args.max_conditions > 0, 'Maximum condition count must be positive')
    checkpoint = args.checkpoint.resolve()
    identity = {'plan_sha256': digest(args.plan), 'checkpoint': str(checkpoint),
                'source_hashes': plan['source_hashes']}
    if args.resume:
        require(read(args.out / 'benchmark-run.json') == identity, 'Resume identity differs')
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / 'benchmark-run.json', identity)
    gpu_uuid = None
    for name in plan['workloads']:
        directory = args.out / 'references' / name
        if not attempted(directory):
            command = [sys.executable, '-m', 'benchmarks.scheduling.benchmark', 'reference',
                       '--workload', str(args.plan.parent / 'workloads' / name), '--checkpoint', str(checkpoint),
                       '--out', str(directory), '--gpu-budget-gib', str(plan['config']['gpu_budget_gib'])]
            print('Independent reference:', name, flush=True)
            if invoke(command, directory):
                raise RuntimeError('Independent reference failed; preserved at ' + str(directory))
        reference = read(directory / 'summary.json')
        check_receipt(directory)
        verify_sources(directory, reference)
        require(reference['source_hashes'] == plan['source_hashes'], 'Reference source differs')
        require(gpu_uuid is None or reference['gpu_uuid'] == gpu_uuid, 'Reference GPU differs')
        gpu_uuid = reference['gpu_uuid']
    status, launched = [], 0
    for cell in plan['conditions']:
        directory = args.out / 'conditions' / cell['id']
        print('Condition:', cell['id'], flush=True)
        if not attempted(directory):
            if args.max_conditions is not None and launched >= args.max_conditions:
                status.append({'id': cell['id'], 'status': 'pending'})
                continue
            invoke(worker_command(args.plan, plan, cell, checkpoint, directory), directory)
            launched += 1
        try:
            check_receipt(directory)
            reference = args.out / 'references' / cell['workload']
            check_condition(plan, cell, read(directory / 'run.json'), read(reference / 'summary.json'), gpu_uuid)
            audit, _, _ = verify_run(directory, args.plan.parent / 'workloads' / cell['workload'], checkpoint, reference)
            status.append({'id': cell['id'], 'status': 'accepted', 'audit': audit})
        except (ValueError, OSError, KeyError) as exc:
            status.append({'id': cell['id'], 'status': 'rejected', 'error': str(exc)})
        write_json(args.out / 'progress.json', {'total': len(plan['conditions']), 'conditions': status})
    write_json(args.out / 'progress.json', {'total': len(plan['conditions']), 'conditions': status})
    args.run = args.out
    args.out = args.report_out
    return report(args)


def report(args):
    plan = load_plan(args.plan)
    run_identity = read(args.run / 'benchmark-run.json')
    require(run_identity['plan_sha256'] == digest(args.plan), 'Run refers to a different plan')
    args.out.mkdir(parents=True, exist_ok=False)
    results, gpu_uuid = [], None
    for cell in plan['conditions']:
        directory = args.run / 'conditions' / cell['id']
        entry = {**cell, 'status': 'missing'}
        if attempted(directory):
            try:
                check_receipt(directory)
                meta, summary = read(directory / 'run.json'), read(directory / 'summary.json')
                reference = args.run / 'references' / cell['workload']
                check_receipt(reference)
                check_condition(plan, cell, meta, read(reference / 'summary.json'), gpu_uuid)
                gpu_uuid = meta['gpu_uuid']
                audit, rows, shapes = verify_run(directory, args.plan.parent / 'workloads' / cell['workload'],
                                                 args.checkpoint, reference)
                samples = [replay_metrics(rows, result, shapes) for _, result in saved_replays(directory, meta, summary)]
                metrics = aggregate(samples)
                for key in ('peak_allocated_bytes', 'peak_reserved_bytes'):
                    metrics[key] = max(s[key] for s in samples)
                entry.update(status='accepted', audit=audit, metrics=metrics,
                             paired_samples=[{'seed': seed, 'metrics': sample} for seed, sample in zip(plan['config']['seeds'], samples)])
            except (ValueError, OSError, KeyError) as exc:
                entry.update(status='rejected', error=str(exc))
        results.append(entry)
    complete = all(e['status'] == 'accepted' for e in results)
    for entry in results:
        if entry['status'] != 'accepted':
            continue
        baseline = next(e for e in results if e['workload'] == entry['workload'] and
                        e['budget'] == entry['budget'] and e['policy'] == 'fifo')
        if baseline['status'] == 'accepted':
            paired = []
            for actual, base in zip(entry['paired_samples'], baseline['paired_samples']):
                require(actual['seed'] == base['seed'], 'Unpaired policy comparisons')
                paired.append({'throughput_ratio': actual['metrics']['throughput_rps'] / base['metrics']['throughput_rps'],
                               'p95_latency_ratio': actual['metrics']['overall']['latency_seconds']['p95'] /
                                                    base['metrics']['overall']['latency_seconds']['p95']})
            entry['vs_fifo'] = {'median_paired_ratios': aggregate(paired), 'ratios_by_seed': paired,
                                'seeds': plan['config']['seeds']}
    write_json(args.out / 'metrics.json', {'complete': complete, 'plan_sha256': digest(args.plan),
               'auditor_source_hashes': {str(p.relative_to(REPO)): digest(p) for p in source_paths(REPO)},
               'gpu_uuid': gpu_uuid, 'conditions': results,
               'aggregation': 'Median per-replay metrics across five paired seeds; maxima over all replays for memory and latency/wait maxima. No pooled latency quantiles.'})
    lines = ['# Scheduler policy comparison and cache pressure', '',
             'Fixed state-first FP32 combined-sharing backend, 16 closed-loop sessions, five paired admission-order seeds.',
             'Short = independent public questions; long = real trajectory segments. Mixed contains both.',
             'No deadlines, predictor-fitting study, concurrency sweep, or heuristic ablation. Timing priors and waiting threshold are fixed configuration.',
             'Budget labels denote configured levels; interpret pressure using observed eviction and lost reuse.', '',
             '| Workload | History budget | Policy | Status | Requests/s | p95 latency (s) | Max wait (s) | Short p95 (s) | Long p95 (s) | Reused tokens | Evictions | Peak allocated GiB |',
             '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(value):
        return '—' if value is None else f'{value:.4f}'
    for e in sorted(results, key=lambda x: x['id']):
        values = ['—'] * 8
        if e['status'] == 'accepted':
            m = e['metrics']
            cohort = lambda name: m['by_cohort'].get(name, {}).get('latency_seconds', {}).get('p95')
            values = list(map(fmt, [m['throughput_rps'], m['overall']['latency_seconds']['p95'],
                                   m['overall']['queue_wait_seconds']['max'], cohort('short'), cohort('long'),
                                   m['historical_tokens_reused'], m['evictions'], m['peak_allocated_bytes'] / 1024**3]))
        lines.append('| ' + ' | '.join([e['workload'], e['budget'], e['policy'], e['status'], *values]) + ' |')
    lines += ['', 'Detailed accuracy, per-source and per-cohort latency, trajectory completion, token accounting,',
              'paired replay metrics, failures, and numerical audits are in [metrics.json](metrics.json).',
              'Moderate-budget long/mixed conditions are shared between the two experiments, not repeated.']
    (args.out / 'README.md').write_text('\n'.join(lines) + '\n')
    print(f'Reported {sum(e["status"] == "accepted" for e in results)}/{len(results)} accepted conditions.', flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    p = sub.add_parser('prepare', help='Freeze inputs and sources without GPU execution')
    p.add_argument('--paper', action='store_true', help='Prepare the 29 conditions for the four paper scripts')
    p.add_argument('--short-workload', type=Path, default=sharing_inputs('short') / 'public-eval')
    p.add_argument('--long-workload', type=Path, default=sharing_inputs('long') / 'pilot')
    p.add_argument('--config', type=Path, default=HERE / 'configs/benchmark.json')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('run', help='Launch fresh CUDA workers, then audit and report')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--report-out', type=Path, required=True)
    p.add_argument('--resume', action='store_true', help='Re-audit completed cells; preserve failures and do not overwrite attempts')
    p.add_argument('--max-conditions', type=int, help='Stop between conditions after this many new workers; resume remaining cells later')
    p = sub.add_parser('report', help='Audit existing evidence and write a new report without GPU execution')
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True, help='Pinned metadata/tokenizer only')
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('reference', help='Internal independent-reference CUDA worker')
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gpu-budget-gib', type=float, required=True)
    args = parser.parse_args()
    return {'prepare': prepare, 'run': run_matrix, 'report': report, 'reference': reference_worker}[args.action](args)


if __name__ == '__main__':
    raise SystemExit(main())
