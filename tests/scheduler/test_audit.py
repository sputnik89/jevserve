"""Acceptance and tampering checks for serialized scheduling evidence."""
import copy
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scheduler import Scheduler, SchedulerConfig
from scheduler.audit import audit_replay
from scheduler.policy import POLICIES
from scheduler.replay import replay
from tests.scheduler.test_scheduler import Backend, Clock, row
from scheduler.cli.verify import saved_replays, verify_sources


class AuditTests(unittest.TestCase):
    def fixture(self, policy='fifo', budget=1024, slo=100, max_wait_seconds=30.):
        clock = Clock()
        clock.now = 1_000_000.
        backend = Backend(clock)
        scheduler = Scheduler(backend, SchedulerConfig(policy, 4096, budget, max_wait_seconds), clock=clock)
        rows = [row('a0', 'A'), row('a1', 'A', 1), row('b0', 'B'), row('b1', 'B', 1)]
        result = json.loads(json.dumps(replay(rows, scheduler, slo, sleep=clock.advance), allow_nan=False))
        shapes = {r['id']: backend.prepare({'id': r['id'], 'states': r['states']}) for r in rows}
        reference = {r['id']: {'response': {'s': {'q': {'a': .7, 'b': .3}}}, 'decoded': {'s': {'q': 'a'}}} for r in rows}
        return rows, result, shapes, reference, backend.validate

    def check(self, fixture):
        return audit_replay(*fixture)

    def test_all_policies_and_retention_budgets_round_trip(self):
        for policy in POLICIES:
            for budget in (0, 32, 1024):
                with self.subTest(policy=policy, budget=budget):
                    audited = self.check(self.fixture(policy, budget))
                    self.assertEqual(audited['status'], 'accepted')
                    self.assertEqual(audited['requests_audited'], 4)
                    self.assertEqual(audited['max_probability_error'], 0.)

    def test_no_deadline_replays_and_tampered_optional_fields(self):
        for policy in POLICIES:
            if policy != 'edf':
                self.assertEqual(self.check(self.fixture(policy, slo=None))['status'], 'accepted')
        for field in ('deadline', 'deadline_met', 'slack_seconds', 'goodput_rps',
                      'deadline_misses', 'slo_unsatisfied_requests', 'reason'):
            fixture = self.fixture('adaptive', slo=None)
            result = fixture[1]
            if field == 'slack_seconds':
                result['records'][0]['candidates'][0][field] = 0.
            elif field in ('goodput_rps', 'deadline_misses', 'slo_unsatisfied_requests'):
                result['metrics'][field] = 0.
            else:
                result['records'][0][field] = 'deadline-urgency' if field == 'reason' else 1.
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.check(fixture)

    def test_history_source_count_and_publication_tampering_rejected(self):
        for field, value in [('historical_source_request', 'b0'), ('historical_match_tokens', 0),
                             ('published_history_bytes', 999), ('resident_history_bytes', 999),
                             ('pending_history_bytes', -1)]:
            fixture = self.fixture()
            index = 2 if field.startswith('historical') else 0
            fixture[1]['records'][index][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): self.check(fixture)

    def test_policy_candidate_omission_and_estimate_tampering_rejected(self):
        for change in ('reason', 'missing', 'seconds', 'eviction', 'budget', 'feedback'):
            fixture = self.fixture()
            record = fixture[1]['records'][0]
            if change == 'reason': record['reason'] = 'maximum-wait'
            elif change == 'missing': record['candidates'].pop()
            elif change == 'seconds': record['candidates'][0]['seconds'] += 10
            elif change == 'eviction': record['candidates'][0]['evictions'] = ['B']
            elif change == 'budget': record['candidates'][0]['workspace_bytes'] = 999999
            else: fixture[1]['scheduler']['timing_model']['observations'] += 1
            with self.subTest(change=change), self.assertRaises(ValueError): self.check(fixture)

    def test_future_admission_deadline_and_timestamp_tampering_rejected(self):
        for change in ('early', 'deadline', 'overlap', 'small-time-error'):
            fixture = self.fixture()
            result = fixture[1]
            if change == 'early': result['admissions'][2]['preparation_started'] -= 10
            elif change == 'deadline': result['admissions'][0]['deadline'] += 1
            elif change == 'overlap': result['records'][1]['selection_started'] -= .1
            else: result['records'][2]['arrival'] -= .0001
            with self.subTest(change=change), self.assertRaises(ValueError): self.check(fixture)

    def test_reported_metrics_and_missing_requests_rejected(self):
        for field in ('goodput_rps', 'throughput_rps', 'latency_p95_seconds', 'queue_wait_max_seconds',
                      'deadline_misses', 'completed_requests', 'scheduling_overhead_seconds'):
            fixture = self.fixture()
            fixture[1]['metrics'][field] += 1
            with self.subTest(field=field), self.assertRaises(ValueError): self.check(fixture)
        fixture = self.fixture()
        fixture[1]['records'].pop()
        with self.assertRaises(ValueError): self.check(fixture)

    def test_reference_probability_drift_missing_candidates_and_nan_rejected(self):
        for change in ('drift', 'missing', 'nan'):
            fixture = self.fixture()
            scores = fixture[1]['records'][0]['response']['s']['q']
            if change == 'drift': scores.update(a=.6, b=.4)
            elif change == 'missing': del scores['b']
            else: scores['a'] = float('nan')
            with self.subTest(change=change), self.assertRaises(ValueError): self.check(fixture)

    def test_provenance_only_is_not_full_acceptance(self):
        rows, result, shapes, _, validate = self.fixture('cache-first', slo=None)
        for validator in (validate, None):
            with self.subTest(validate=validator is not None):
                audit = audit_replay(rows, result, shapes, validate=validator)
                self.assertEqual(audit['status'], 'provenance_only')
                self.assertEqual(audit['requests_audited'], len(rows))
                self.assertIsNone(audit['max_probability_error'])
                self.assertIsNone(audit['decoded_disagreements'])

    def test_provenance_audit_enforces_adaptive_maximum_wait(self):
        rows, result, shapes, _, _ = self.fixture('adaptive', slo=None, max_wait_seconds=1.)
        # Executing a0 takes one second. At the limit, b0 must precede the warm a1.
        second = result['records'][1]
        self.assertEqual((second['request_id'], second['reason']), ('b0', 'maximum-wait'))
        self.assertEqual(audit_replay(rows, result, shapes)['status'], 'provenance_only')

        second['reason'] = 'shortest-predicted-service'
        with self.assertRaisesRegex(ValueError, 'Dispatch violates recorded scheduling policy'):
            audit_replay(rows, result, shapes)

    def test_saved_bundle_hash_summary_and_allocator_budget_checks(self):
        for slo in (None, 100):
            _, result, _, _, _ = self.fixture(slo=slo)
            config = result['scheduler']['config']
            result['memory'] = {'status': 'measured', 'budget_satisfied': True, 'budget_bytes': 4096,
                                'peak_allocated_bytes': 200, 'peak_reserved_bytes': 256}
            args = {'repeats': 1, 'policy': config['policy'], 'gpu_budget_gib': 4096 / 1024**3,
                    'history_budget_gib': config['history_budget_bytes'] / 1024**3,
                    'max_wait_seconds': config['max_wait_seconds'],
                    'slo_seconds': slo, 'arrival_interval_seconds': 0., 'think_seconds': 0.}
            metadata = {'arguments': args, 'executor': result['scheduler']['execution'],
                        'timing_model_parameters': {k: result['scheduler']['timing_model'][k] for k in ('seconds_per_unit', 'fixed_seconds', 'alpha')}}
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / 'replay-000.json'
                def save(value):
                    path.write_text(json.dumps(value, allow_nan=False))
                    return {'runs': [{k: copy.deepcopy(value[k]) for k in ('complete', 'metrics', 'memory')}],
                            'replay_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
                summary = save(result)
                self.assertEqual(len(list(saved_replays(root, metadata, summary))), 1)
                path.write_text(path.read_text() + ' ')
                with self.assertRaisesRegex(ValueError, 'hash'): list(saved_replays(root, metadata, summary))
                summary = save(result)
                summary['runs'][0]['metrics']['throughput_rps'] += 1
                with self.assertRaisesRegex(ValueError, 'Summary'): list(saved_replays(root, metadata, summary))
                result['memory']['peak_reserved_bytes'] = 5000
                summary = save(result)
                with self.assertRaisesRegex(ValueError, 'allocator'): list(saved_replays(root, metadata, summary))

    def test_source_archive_contents_are_verified_without_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = b'fixed source fixture\n'
            with tarfile.open(root / 'source.tar.gz', 'w:gz') as archive:
                info = tarfile.TarInfo('study/source.py'); info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            metadata = {'source_archive_sha256': hashlib.sha256((root / 'source.tar.gz').read_bytes()).hexdigest(),
                        'source_hashes': {'study/source.py': hashlib.sha256(data).hexdigest()}}
            verify_sources(root, metadata)
            metadata['source_hashes']['study/source.py'] = 'incorrect'
            with self.assertRaisesRegex(ValueError, 'source hash'): verify_sources(root, metadata)


if __name__ == '__main__':
    unittest.main()
