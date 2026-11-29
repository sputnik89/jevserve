"""Bounded replay, frozen protocol, and benchmark acceptance tests; no GPU jobs."""
import copy
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments/scheduler-benchmarks'))
import benchmark as harness
from jevbench.contract import model_input, write_json
from jevbench.workloads import freeze, load_workload
from jevserve.jevsched import Scheduler, SchedulerConfig
from jevserve.jevsched.audit import audit_replay
from jevserve.jevsched.benchmarking import cells, workload_rows, replay_metrics, aggregate
from jevserve.jevsched.replay import replay
from test_scheduler import Backend, Clock, row


class BenchmarkTests(unittest.TestCase):
    def config(self):
        return harness.read(harness.HERE / 'configs/benchmark.json')

    def rows(self):
        return [row(tid + str(step), tid, step) for tid in ('A', 'B', 'C', 'D') for step in range(2)]

    def fixture(self, limit=2, seed=2, policy='fifo', failure=False):
        clock = Clock()
        backend = Backend(clock)
        if failure:
            backend.fail.add('C0')
        scheduler = Scheduler(backend, SchedulerConfig(policy, 4096, 1024), clock=clock)
        rows = self.rows()
        result = replay(rows, scheduler, active_sessions=limit, trajectory_seed=seed, sleep=clock.advance)
        shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
        reference = {r['id']: {'response': {'s': {'q': {'a': .7, 'b': .3}}}, 'decoded': {'s': {'q': 'a'}}} for r in rows}
        return rows, result, shapes, reference, backend.validate

    def prepare(self, directory):
        short = [row('s0', steps=1), row('s1', steps=1)]
        long = self.rows()
        freeze(short, directory / 'short', {'fixture': True})
        freeze(long, directory / 'long', {'fixture': True})
        args = SimpleNamespace(config=harness.HERE / 'configs/benchmark.json', short_workload=directory / 'short',
                               long_workload=directory / 'long', out=directory / 'prepared')
        harness.prepare(args)
        return args.out / 'plan.json', short, long

    def test_exact_two_experiments_and_paired_worker_commands(self):
        config = self.config()
        matrix = cells(config)
        self.assertEqual(len(matrix), 28)
        self.assertEqual(len({c['id'] for c in matrix}), 28)
        self.assertEqual(sum('policy-comparison' in c['experiments'] for c in matrix), 12)
        self.assertEqual(sum('cache-pressure' in c['experiments'] for c in matrix), 24)
        self.assertEqual(sum(len(c['experiments']) == 2 for c in matrix), 8)
        for c in matrix:
            command = harness.worker_command(Path('/plan/plan.json'), {'config': config, 'prompt_order': 'state-first'},
                                             c, Path('/checkpoint'), Path('/out'))
            self.assertEqual(command[command.index('--active-sessions') + 1], '16')
            self.assertEqual(command[command.index('--trajectory-seeds') + 1:], ['0', '1', '2', '3', '4'])
            self.assertNotIn('--slo-seconds', command)
            self.assertNotIn('edf', command)
        config['active_sessions'] = 4
        with self.assertRaisesRegex(ValueError, 'no concurrency sweep'):
            cells(config)

    def test_preparation_preserves_payloads_and_disallows_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path, short, long = self.prepare(Path(directory))
            plan = harness.load_plan(path, check_current=True)
            prepared_short, _ = load_workload(path.parent / 'workloads/short')
            prepared_long, _ = load_workload(path.parent / 'workloads/long')
            mixed, _ = load_workload(path.parent / 'workloads/mixed')
            self.assertEqual([model_input(r) for r in short + long], [model_input(r) for r in mixed])
            self.assertEqual([r['gold'] for r in short + long], [r['gold'] for r in mixed])
            self.assertEqual(len({r['metadata']['episode_id'] for r in prepared_short}), len(short))
            self.assertTrue(all(r['metadata']['step'] == 0 and r['metadata']['episode_steps'] == 1 for r in prepared_short))
            self.assertEqual([r['metadata']['episode_id'] for r in long], [r['metadata']['episode_id'] for r in prepared_long])
            self.assertEqual(plan['performance_status'], 'not launched')
            self.assertFalse((path.parent / 'conditions').exists())
            with (path.parent / 'workloads/short/requests.jsonl').open('a') as stream:
                stream.write('\n')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                harness.load_plan(path)
        with self.assertRaisesRegex(ValueError, 'Truncated'):
            workload_rows(short, long[:-1])

    def test_bounded_admission_replenishes_complete_sessions_and_audits(self):
        for policy in ('fifo', 'cache-first', 'sjf', 'adaptive'):
            for limit in (1, 2, 16):
                f = self.fixture(limit=limit, policy=policy)
                self.assertEqual(audit_replay(*f)['status'], 'accepted')
                rows, result = f[:2]
                order = ['A', 'B', 'C', 'D']
                random.Random(2).shuffle(order)
                starts = [a['trajectory'] for a in result['admissions'] if a['step'] == 0]
                self.assertEqual(starts, order)
                for record in result['records']:
                    active = {a['trajectory'] for a in result['admissions'] if a['arrival'] <= record['selection_started']}
                    done = {r['trajectory'] for r in result['records'] if r['step'] == 1 and r['finish'] <= record['selection_started']}
                    self.assertLessEqual(len(active - done), limit)
                if limit == 1:
                    by_id = {r['request_id']: r for r in result['records']}
                    for before, after in zip(order, order[1:]):
                        self.assertEqual(by_id[after + '0']['arrival'], by_id[before + '1']['finish'])

    def test_release_audit_rejects_wrong_limit_seed_order_and_early_replacement(self):
        for field in ('limit', 'seed', 'order', 'replacement'):
            f = self.fixture(limit=1)
            result = f[1]
            if field == 'limit':
                result['arrival_model']['active_sessions'] = 2
            elif field == 'seed':
                result['arrival_model']['trajectory_seed'] = 123
            elif field == 'order':
                result['arrival_model']['trajectory_order'].reverse()
            else:
                result['admissions'][2]['arrival'] = result['started']
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_replay(*f)

    def test_failed_session_releases_slot_without_releasing_its_successor(self):
        rows, result, *_ = self.fixture(limit=1, failure=True)
        self.assertFalse(result['complete'])
        self.assertEqual([r['request_id'] for r in result['cancelled']], ['C1'])
        self.assertNotIn('C1', [a['request_id'] for a in result['admissions']])
        self.assertEqual(result['metrics']['completed_requests'], len(rows) - 2)
        self.assertEqual(len({a['trajectory'] for a in result['admissions']}), 4)

    def test_mixed_metrics_keep_cohorts_and_measure_lost_reuse(self):
        rows = workload_rows([row('s0', steps=1)], [row('a0'), row('a1', step=1)])['mixed']
        clock = Clock()
        backend = Backend(clock)
        scheduler = Scheduler(backend, SchedulerConfig('fifo', 4096, 0), clock=clock)
        result = replay(rows, scheduler, active_sessions=2, sleep=clock.advance)
        result['memory'] = {'peak_allocated_bytes': 200, 'peak_reserved_bytes': 400}
        shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
        metrics = replay_metrics(rows, result, shapes)
        self.assertEqual(metrics['by_cohort']['short']['requests'], 1)
        self.assertEqual(metrics['by_cohort']['long']['requests'], 2)
        self.assertEqual(metrics['historical_tokens_reused'], 0)
        self.assertEqual(metrics['historical_tokens_lost'], 8)
        self.assertEqual(metrics['overall']['accuracy'], 1.)
        self.assertEqual(aggregate([{'p95': 2, 'max': 3}, {'p95': 4, 'max': 9}]), {'p95': 3, 'max': 9})
        result['complete'] = False
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            replay_metrics(rows, result, shapes)

    def test_failed_attempt_cannot_be_overwritten_or_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'failed'
            code = harness.invoke([harness.sys.executable, '-c', 'raise SystemExit(2)'], root)
            self.assertEqual(code, 2)
            with self.assertRaisesRegex(ValueError, 'exit successfully'):
                harness.check_receipt(root)
            with self.assertRaisesRegex(ValueError, 'Preserve previous'):
                harness.invoke([harness.sys.executable, '-c', 'pass'], root)

    def test_report_marks_missing_and_failed_conditions_without_performance_metrics(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path, _, _ = self.prepare(directory)
            plan = harness.load_plan(path)
            run = directory / 'run'
            run.mkdir()
            write_json(run / 'benchmark-run.json', {'plan_sha256': harness.digest(path)})
            failed = run / 'conditions' / plan['conditions'][0]['id']
            failed.mkdir(parents=True)
            write_json(failed / 'failure.json', {'error': 'unit fixture failure'})
            args = SimpleNamespace(plan=path, run=run, checkpoint=directory / 'no-checkpoint-needed', out=directory / 'report')
            self.assertEqual(harness.report(args), 1)
            report = harness.read(args.out / 'metrics.json')
            self.assertFalse(report['complete'])
            self.assertEqual(sum(e['status'] == 'rejected' for e in report['conditions']), 1)
            self.assertTrue(all('metrics' not in e for e in report['conditions']))

    def test_report_accepts_paired_audited_samples_and_rejects_budget_drift(self):
        # Deterministic unit backend and explicitly fabricated allocator metadata
        # exercise reporting only; all artifacts live in a temporary directory.
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path, _, _ = self.prepare(directory)
            plan = harness.load_plan(path)
            config = plan['config']
            rows, _ = load_workload(path.parent / 'workloads/long')
            run = directory / 'run'
            run.mkdir()
            write_json(run / 'benchmark-run.json', {'plan_sha256': harness.digest(path)})
            refdir = run / 'references/long'
            refdir.mkdir(parents=True)
            write_json(refdir / 'summary.json', {'source_hashes': plan['source_hashes'], 'gpu_uuid': 'unit-fixture'})
            write_json(refdir.with_name('long.receipt.json'), {'exit_code': 0})
            selected = [c for c in plan['conditions'] if c['workload'] == 'long' and c['budget'] == 'moderate'
                        and c['policy'] in ('fifo', 'adaptive')]
            for cell in selected:
                root = run / 'conditions' / cell['id']
                root.mkdir(parents=True)
                args = {'policy': cell['policy'], 'prompt_order': 'state-first', 'cache_tokens': config['cache_tokens'],
                        'gpu_budget_gib': config['gpu_budget_gib'], 'history_budget_gib': 2,
                        'workspace_reserve_gib': config['workspace_reserve_gib'], 'max_wait_seconds': config['max_wait_seconds'],
                        'active_sessions': 16, 'trajectory_seeds': config['seeds'], 'warmup': 1, 'repeats': 5,
                        'slo_seconds': None, 'arrival_interval_seconds': 0., 'think_seconds': 0.}
                summaries, hashes = [], {}
                for i, seed in enumerate(config['seeds']):
                    clock = Clock()
                    backend = Backend(clock)
                    scheduler = Scheduler(backend, SchedulerConfig(cell['policy'], 20 * 1024**3, 2 * 1024**3), clock=clock)
                    result = replay(rows, scheduler, active_sessions=16, trajectory_seed=seed, sleep=clock.advance)
                    result['memory'] = {'status': 'measured', 'budget_satisfied': True, 'budget_bytes': 20 * 1024**3,
                                        'peak_allocated_bytes': 200, 'peak_reserved_bytes': 400}
                    name = f'replay-{i:03d}.json'
                    write_json(root / name, result)
                    hashes[name] = harness.digest(root / name)
                    summaries.append({k: result[k] for k in ('complete', 'metrics', 'memory')})
                write_json(root / 'summary.json', {'runs': summaries, 'replay_sha256': hashes})
                write_json(root / 'run.json', {'arguments': args, 'executor': backend.metadata(),
                           'timing_model_parameters': config['timing'], 'gpu_uuid': 'unit-fixture',
                           'source_hashes': plan['source_hashes'], 'workload_sha256': plan['workloads']['long']['requests_sha256']})
                write_json(root.with_name(root.name + '.receipt.json'), {'exit_code': 0})
            def fixture_verify(root, *args):
                shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
                reference = {r['id']: {'response': {'s': {'q': {'a': .7, 'b': .3}}}, 'decoded': {'s': {'q': 'a'}}} for r in rows}
                for replay_path in root.glob('replay-*.json'):
                    audit_replay(rows, harness.read(replay_path), shapes, reference, backend.validate)
                return {'status': 'accepted'}, rows, shapes
            args = SimpleNamespace(plan=path, run=run, checkpoint=directory / 'unused', out=directory / 'report')
            with patch.object(harness, 'verify_run', side_effect=fixture_verify):
                self.assertEqual(harness.report(args), 1)  # Other conditions are deliberately missing.
            accepted = [e for e in harness.read(args.out / 'metrics.json')['conditions'] if e['status'] == 'accepted']
            self.assertEqual(len(accepted), 2)
            self.assertTrue(all(len(e['paired_samples']) == 5 and e['vs_fifo']['median_paired_ratios']['throughput_ratio'] == 1.
                                for e in accepted))
            target = run / 'conditions' / selected[0]['id'] / 'run.json'
            meta = harness.read(target)
            meta['arguments']['history_budget_gib'] = .5
            write_json(target, meta)
            args.out = directory / 'drift-report'
            with patch.object(harness, 'verify_run', side_effect=fixture_verify):
                self.assertEqual(harness.report(args), 1)
            entries = harness.read(args.out / 'metrics.json')['conditions']
            rejected = next(e for e in entries if e['id'] == selected[0]['id'])
            self.assertEqual(rejected['status'], 'rejected')
            self.assertNotIn('metrics', rejected)

    def test_bounded_launch_and_resume_preserve_failed_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path, _, _ = self.prepare(directory)
            plan = harness.load_plan(path)
            calls = []
            def invoke_fixture(command, target):
                calls.append(command)
                target.mkdir(parents=True, exist_ok=False)
                is_reference = 'reference' in command
                if is_reference:
                    write_json(target / 'summary.json', {'source_hashes': plan['source_hashes'], 'gpu_uuid': 'unit-fixture'})
                else:
                    write_json(target / 'failure.json', {'error': 'unit fixture worker failure'})
                write_json(target.with_name(target.name + '.receipt.json'), {'exit_code': 0 if is_reference else 1})
                return 0 if is_reference else 1
            def args(resume, limit):
                return SimpleNamespace(plan=path, checkpoint=directory / 'unused', out=directory / 'run',
                                       report_out=directory / ('report-resume' if resume else 'report'),
                                       resume=resume, max_conditions=limit)
            with patch.object(harness, 'invoke', side_effect=invoke_fixture), \
                    patch.object(harness, 'verify_sources'), patch.object(harness, 'report', return_value=1):
                self.assertEqual(harness.run_matrix(args(False, 2)), 1)
                self.assertEqual(len(calls), 5)  # Three references, two failed policy workers.
                first = harness.read(directory / 'run/progress.json')['conditions']
                self.assertEqual(sum(c['status'] == 'pending' for c in first), 26)
                self.assertEqual(harness.run_matrix(args(True, 1)), 1)
                self.assertEqual(len(calls), 6)  # Only one unattempted worker; no overwritten failures/references.
                second = harness.read(directory / 'run/progress.json')['conditions']
                self.assertEqual(sum(c['status'] == 'pending' for c in second), 25)


if __name__ == '__main__':
    unittest.main()
