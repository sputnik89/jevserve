import copy
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import tempfile
import unittest

from jevserve.jevsched import Scheduler, SchedulerConfig
from jevserve.jevsched.history import HistoryStore
from jevserve.jevsched.policy import TimingModel
from jevserve.jevsched.replay import replay
from jevserve.jevsched.types import Shape, History, ExecutionResult, common_prefix


def row(rid, trajectory='A', step=0, steps=2, length=8):
    return {'id': rid, 'family': 'fixture', 'gold': {'s': {'q': 'a'}},
            'metadata': {'episode_id': trajectory, 'step': step, 'episode_steps': steps},
            'states': [{'id': 's', 'text': 'context ' * length, 'questions': [
                {'id': 'q', 'kind': 'choice', 'instructions': 'Choose an action.',
                 'candidates': [{'id': 'a', 'text': 'Read'}, {'id': 'b', 'text': 'Run tests'}]}]}]}


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Backend:
    """Deterministic unit-test backend. Its timings are never performance evidence."""
    def __init__(self, clock):
        self.clock = clock
        self.prepared = []
        self.calls = []
        self.fail = set()
        self.invalid = set()
        self.on_execute = None

    def prepare(self, payload):
        assert set(payload) == {'id', 'states'}
        self.prepared.append(payload['id'])
        return Shape(tuple(range(len(payload['states'][0]['text'].split()))), (1, 2))

    def workspace_bytes(self, shape):
        return 100 + len(shape.prefix)

    def execute(self, payload, snapshot):
        self.calls.append(payload['id'])
        if self.on_execute:
            self.on_execute(payload, snapshot)
        self.clock.advance(1.)
        if payload['id'] in self.fail:
            raise RuntimeError('injected execution failure')
        prefix = tuple(range(len(payload['states'][0]['text'].split())))
        reuse = common_prefix(prefix, snapshot.tokens) if snapshot else 0
        response = {'s': {'q': {'a': .7, 'b': .3}}}
        if payload['id'] in self.invalid:
            response['s']['q']['a'] = float('nan')
        history = History(payload['id'], prefix, {'fake': True}, 4 * len(prefix))
        trace = {'request_id': payload['id'], 'historical_reused_tokens': reuse,
                 'historical_source_request': snapshot.request_id if reuse else None,
                 'strategy': 'within-and-cross-request-sharing', 'prefix_tokens': len(prefix),
                 'retained_tokens': len(prefix), 'candidate_paths': 2,
                 'path_tokens': 2 * len(prefix) + 3, 'within_request_tokens_avoided': len(prefix),
                 'computed_tokens': len(prefix) - reuse + 3}
        return ExecutionResult(response, history, trace)

    def validate(self, payload, response):
        import math
        if not all(math.isfinite(v) for v in response['s']['q'].values()):
            raise ValueError('Invalid response')
        return {'s': {'q': max(response['s']['q'], key=response['s']['q'].get)}}

    def clear(self):
        pass

    def metadata(self):
        return {'fixture': True, 'cache_tokens_per_trajectory': 8192}


class SchedulingTests(unittest.TestCase):
    def make(self, policy='adaptive', history=1024, memory=4096, wait=30.):
        clock = Clock()
        backend = Backend(clock)
        scheduler = Scheduler(backend, SchedulerConfig(policy, memory, history, wait),
                              TimingModel(seconds_per_unit=.1, fixed_seconds=0.), clock)
        return scheduler, backend, clock

    def admit(self, s, rid, tid, length=8, deadline=100., step=0, last=False):
        return s.submit(row(rid, tid, step, length=length), tid, step, last, deadline=deadline)

    def test_age_overrides_short_work_but_deadline_does_not(self):
        s, b, c = self.make(wait=5)
        self.admit(s, 'old-long', 'A', length=100)
        c.advance(6)
        self.admit(s, 'new-short', 'B', length=1, deadline=7)
        result = s.dispatch()
        self.assertEqual((result['request_id'], result['reason']), ('old-long', 'maximum-wait'))
        s.reset()
        self.admit(s, 'long-urgent', 'C', length=100, deadline=c() + 1)
        self.admit(s, 'short', 'D', length=1)
        result = s.dispatch()
        self.assertEqual((result['request_id'], result['reason']), ('short', 'shortest-predicted-service'))

    def test_baselines_select_different_requests_with_same_backend(self):
        for policy, expected in [('fifo', 'long'), ('sjf', 'short'), ('edf', 'short')]:
            s, _, _ = self.make(policy)
            self.admit(s, 'long', 'A', length=100, deadline=100)
            self.admit(s, 'short', 'B', length=1, deadline=90)
            self.assertEqual(s.dispatch()['request_id'], expected)

    def test_adaptive_replay_order_is_independent_of_optional_slo(self):
        orders = []
        for slo in (None, .01, 100.):
            s, _, c = self.make()
            rows = [row('long', 'A', steps=1, length=100), row('short', 'B', steps=1, length=1)]
            result = replay(rows, s, slo, sleep=c.advance)
            self.assertTrue(result['complete'])
            orders.append([r['request_id'] for r in result['records']])
            if slo is None:
                for key in ('deadline_misses', 'slo_unsatisfied_requests', 'goodput_rps'):
                    self.assertIsNone(result['metrics'][key])
                for record in result['records']:
                    self.assertIsNone(record['deadline'])
                    self.assertIsNone(record['deadline_met'])
                    self.assertTrue(all(o['slack_seconds'] is None for o in record['candidates']))
                json.dumps(result, allow_nan=False)
        self.assertEqual(orders, [['short', 'long']] * 3)

    def test_edf_requires_deadlines_and_optional_slo_must_be_valid(self):
        s, _, c = self.make('edf')
        with self.assertRaisesRegex(ValueError, 'EDF'):
            s.submit(row('a'), 'A', 0, True)
        with self.assertRaisesRegex(ValueError, 'EDF'):
            replay([row('a', steps=1)], s, sleep=c.advance)
        s, _, c = self.make()
        for slo in (0, -1, float('nan'), float('inf')):
            with self.subTest(slo=slo), self.assertRaises(ValueError):
                replay([row('a', steps=1)], s, slo, sleep=c.advance)

    def test_reuse_can_win_shortest_service_but_not_override_waiting(self):
        for age in (False, True):
            s, _, c = self.make(wait=5)
            s.submit(row('a0', 'A', length=100), 'A', 0, False)
            s.dispatch()
            s.timing.reset()
            s.submit(row('cold', 'B', steps=1, length=10), 'B', 0, True)
            if age:
                c.advance(5)
            s.submit(row('warm', 'A', step=1, length=100), 'A', 1, True)
            result = s.dispatch()
            offers = {o['request_id']: o for o in result['candidates']}
            self.assertEqual(offers['warm']['reuse'], 100)
            self.assertLess(offers['warm']['seconds'], offers['cold']['seconds'])
            self.assertEqual(result['request_id'], 'cold' if age else 'warm')
            self.assertEqual(result['reason'], 'maximum-wait' if age else 'shortest-predicted-service')

    def test_interleaving_uses_only_own_previous_successful_request(self):
        s, _, _ = self.make('fifo')
        self.admit(s, 'a0', 'A'); self.admit(s, 'b0', 'B')
        a0, b0 = s.dispatch(), s.dispatch()
        self.assertEqual([a0['historical_match_tokens'], b0['historical_match_tokens']], [0, 0])
        self.admit(s, 'a1', 'A', step=1, last=True)
        a1 = s.dispatch()
        self.assertEqual(a1['historical_source_request'], 'a0')
        self.assertEqual(a1['historical_match_tokens'], 8)
        self.assertIsNone(s.history.peek('A'))
        self.assertEqual(s.history.peek('B').request_id, 'b0')

    def test_eviction_recomputes_hit_and_scoring_does_not_change_lru(self):
        s, _, _ = self.make('fifo', history=32)
        self.admit(s, 'a0', 'A'); s.dispatch()
        self.admit(s, 'b0', 'B'); result = s.dispatch()
        self.assertEqual(result['publication_evictions'], ['A'])
        self.admit(s, 'a1', 'A', step=1)
        self.assertEqual(s.dispatch()['historical_match_tokens'], 0)
        store = HistoryStore(100)
        store.publish('A', History('a', (1,), {}, 30)); store.publish('B', History('b', (1,), {}, 30))
        self.assertEqual(store.preview('B', 60, 100), (('A',), 90))
        self.assertEqual(list(store.entries), ['A', 'B'])
        self.assertEqual(store.preview('A', 90, 100), (('B', 'A'), 90))

    def test_memory_pressure_can_evict_selected_history_before_dispatch(self):
        s, _, _ = self.make('fifo', history=100, memory=140)
        self.admit(s, 'a0', 'A', length=8); s.dispatch()
        self.admit(s, 'a1', 'A', length=20, step=1)
        result = s.dispatch()
        self.assertEqual(result['dispatch_evictions'], ['A'])
        self.assertEqual(result['historical_match_tokens'], 0)
        self.assertEqual(result['estimated_peak_bytes'], 120)

    def test_failure_and_invalid_response_clear_history_without_publication(self):
        for invalid in (False, True):
            s, b, _ = self.make('fifo')
            self.admit(s, 'a0', 'A'); s.dispatch()
            self.admit(s, 'b0', 'B'); s.dispatch()
            (b.invalid if invalid else b.fail).add('a1')
            self.admit(s, 'a1', 'A', step=1)
            self.assertEqual(s.dispatch()['status'], 'failed')
            self.assertEqual(s.history.nbytes, 0)
            self.assertEqual(s.completed['A'][1], 'a0')
            with self.assertRaises(ValueError): self.admit(s, 'a2', 'A', step=2)
            self.admit(s, 'b1', 'B', step=1)
            self.assertEqual(s.dispatch()['historical_match_tokens'], 0)

    def test_dependency_duplicate_future_arrival_and_reentrant_dispatch_rejected(self):
        s, b, c = self.make()
        with self.assertRaises(ValueError): self.admit(s, 'a1', 'A', step=1)
        self.admit(s, 'a0', 'A')
        with self.assertRaises(ValueError): self.admit(s, 'other', 'A')
        with self.assertRaises(ValueError): self.admit(s, 'a0', 'B')
        with self.assertRaises(ValueError): s.submit(row('future'), 'B', 0, False, arrival=c()+1, deadline=100)
        b.on_execute = lambda *_: self.assertRaises(RuntimeError, s.dispatch)
        self.assertEqual(s.dispatch()['status'], 'completed')

    def test_replay_releases_successors_only_after_success_and_resets_every_replay(self):
        s, b, c = self.make('fifo')
        rows = [row('a0', 'A'), row('a1', 'A', 1), row('b0', 'B'), row('b1', 'B', 1)]
        def inspect(payload, snapshot):
            if payload['id'] == 'a0': self.assertNotIn('a1', b.prepared)
        b.on_execute = inspect
        first = replay(rows, s, 100, think_seconds=2, sleep=c.advance)
        self.assertTrue(first['complete'])
        records = {r['request_id']: r for r in first['records']}
        self.assertEqual(records['a1']['arrival'], records['a0']['finish'] + 2)
        self.assertEqual(s.history.nbytes, 0)
        b.prepared.clear()
        second = replay(rows, s, 100, sleep=c.advance)
        self.assertEqual(second['records'][0]['historical_match_tokens'], 0)
        self.assertEqual(second['scheduler']['timing_model']['observations'], 4)

    def test_infeasibility_and_failure_cancel_only_dependent_successors(self):
        s, b, c = self.make('fifo', memory=120, history=0)
        b.fail.add('b0')
        rows = [row('a0', 'A', length=100), row('a1', 'A', 1), row('b0', 'B'), row('b1', 'B', 1)]
        result = replay(rows, s, 10, sleep=c.advance)
        self.assertFalse(result['complete'])
        self.assertEqual(result['metrics']['infeasible_requests'], 1)
        self.assertEqual(result['metrics']['failed_requests'], 1)
        self.assertEqual(result['metrics']['cancelled_requests'], 2)
        self.assertEqual(b.calls, ['b0'])

    def test_feedback_and_goodput_use_observed_complete_request_latency(self):
        s, _, c = self.make('fifo')
        rows = [row('a0', 'A', steps=1), row('b0', 'B', steps=1)]
        result = replay(rows, s, 1.5, sleep=c.advance)
        self.assertEqual(result['metrics']['throughput_rps'], 1.)
        self.assertEqual(result['metrics']['goodput_rps'], .5)
        self.assertEqual(result['metrics']['latency_p95_seconds'], 2.)
        self.assertEqual(result['metrics']['queue_wait_max_seconds'], 1.)
        self.assertEqual(result['metrics']['deadline_misses'], 1)
        self.assertNotEqual(s.timing.rate, s.timing.initial)
        # Saved traces must be plain finite JSON, including all candidate offers.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'replay.json'
            path.write_text(json.dumps(result, allow_nan=False))
            self.assertEqual(json.loads(path.read_text())['records'][1]['reason'], 'fifo')


if __name__ == '__main__':
    unittest.main()
