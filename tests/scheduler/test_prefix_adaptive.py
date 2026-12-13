"""Unit and deterministic-audit tests for the prefix-adaptive scheduler and AdaptiveBackend."""
import copy
import json
import unittest
from dataclasses import replace

from scheduler import Scheduler, SchedulerConfig
from scheduler.audit import audit_replay
from scheduler.backend import adaptive_workspace_bytes, pages_for
from scheduler.policy import ABLATIONS, TimingModel, select
from scheduler.replay import replay
from scheduler.types import Shape, History, ExecutionResult, common_prefix
from tests.scheduler.test_scheduler import Clock


def make_row(rid, trajectory='A', step=0, steps=2, prefix_len=64, candidates=4, suffix_len=4, boolean=False):
    if boolean:
        question = {'id': 'q', 'kind': 'boolean', 'instructions': 'Check flag.',
                    'candidates': [{'id': 'false', 'text': 'No'}, {'id': 'true', 'text': 'Yes'}]}
        gold = {'s': {'q': 'true'}}
    else:
        question = {'id': 'q', 'kind': 'choice', 'instructions': 'Pick one.',
                    'candidates': [{'id': f'c{i}', 'text': 'tok ' * suffix_len} for i in range(candidates)]}
        gold = {'s': {'q': 'c0'}}
    return {'id': rid, 'family': 'fixture', 'gold': gold,
            'metadata': {'episode_id': trajectory, 'step': step, 'episode_steps': steps,
                         'prefix_len': prefix_len, 'candidates': 1 if boolean else candidates,
                         'suffix_len': suffix_len, 'boolean': boolean},
            'states': [{'id': 's', 'text': f'{prefix_len}:{1 if boolean else candidates}:{suffix_len}',
                        'questions': [question]}]}


class MockAdaptiveBackend:
    """Deterministic multi-strategy fixture matching AdaptiveBackend's exact contract."""
    adaptive_plans = True
    strategy = 'adaptive-execution'
    page_size = 128
    kv_bytes_per_token = 16
    model_bytes = 1000
    workspace_reserve = 0
    microbatch = 1

    def __init__(self, clock):
        self.clock = clock
        self.pool_pages = 0
        self.executed_plans = []

    def prepare(self, payload):
        text = payload['states'][0]['text']
        p, k, w = map(int, text.split(':'))
        suffixes = tuple(w for _ in range(k))
        return Shape(tuple(range(1, p + 1)), suffixes)

    def pool_allocated_tokens(self):
        return self.pool_pages * self.page_size

    def workspace_bytes(self, shape, plan):
        return adaptive_workspace_bytes(shape, plan, self.page_size, self.pool_allocated_tokens(),
                                        self.model_bytes, self.kv_bytes_per_token, self.workspace_reserve)

    def execute(self, payload, snapshot, plan):
        shape = self.prepare(payload)
        p, k = len(shape.prefix), len(shape.suffix_lengths)
        width = max(shape.suffix_lengths)
        suffix_sum = sum(shape.suffix_lengths)
        self.executed_plans.append((payload['id'], plan.strategy, plan.cache_tokens))
        if plan.strategy in ('full-path-batching', 'full-path-microbatching'):
            self.clock.advance(0.024 if plan.strategy == 'full-path-batching' else 4.0)
            reuse = 0
            source = None
            avoided = 0
            computed = k * p + suffix_sum
            if plan.strategy == 'full-path-batching':
                padded = k * (p + width)
            else:
                mb = plan.microbatch
                padded = sum(len(shape.suffix_lengths[s:s + mb]) * (p + max(shape.suffix_lengths[s:s + mb]))
                             for s in range(0, k, mb))
            history = History(payload['id'], (), None, 0)
            retained = 0
        else:
            req_pages = pages_for(p, self.page_size) + sum(pages_for(n, self.page_size) for n in shape.suffix_lengths)
            self.pool_pages = max(self.pool_pages, req_pages)
            reuse = common_prefix(shape.prefix, snapshot.tokens) if snapshot else 0
            source = snapshot.request_id if reuse else None
            self.clock.advance(1.5 if reuse else 2.5)
            avoided = (k - 1) * p
            computed = p - reuse + suffix_sum
            padded = p - reuse + k * width
            if plan.strategy == 'within-and-cross-request-sharing':
                retained = min(p, plan.cache_tokens)
                tokens = shape.prefix[:retained]
                history = History(payload['id'], tokens, {'cached': True}, retained * self.kv_bytes_per_token)
            else:
                retained = 0
                history = History(payload['id'], (), None, 0)
        q = payload['states'][0]['questions'][0]
        cids = [c['id'] for c in q['candidates']]
        probs = {cid: (0.7 if i == 0 else 0.3 / max(1, len(cids) - 1)) for i, cid in enumerate(cids)}
        response = {'s': {'q': probs}}
        trace = {'request_id': payload['id'], 'strategy': plan.strategy,
                 'historical_source_request': source, 'prefix_tokens': p,
                 'candidate_paths': k, 'path_tokens': k * p + suffix_sum,
                 'historical_reused_tokens': reuse, 'computed_tokens': computed,
                 'padded_forward_tokens': padded, 'within_request_tokens_avoided': avoided,
                 'retained_tokens': retained}
        return ExecutionResult(response, history, trace)

    @staticmethod
    def validate(payload, response):
        probs = response['s']['q']
        return {'s': {'q': max(probs, key=probs.get)}}

    def clear(self):
        pass

    def metadata(self):
        return {'strategy': self.strategy, 'precision': 'fp32', 'prompt_order': 'state-first',
                'cache_tokens_per_trajectory': 8192, 'page_size': self.page_size,
                'model_bytes': self.model_bytes, 'workspace_reserve_bytes': self.workspace_reserve,
                'kv_bytes_per_token': self.kv_bytes_per_token, 'fallback_microbatch': self.microbatch}


class PrefixAdaptiveTests(unittest.TestCase):
    def make(self, memory=10_000_000, history=200_000, wait=30.):
        clock = Clock()
        clock.now = 1000.
        backend = MockAdaptiveBackend(clock)
        scheduler = Scheduler(backend, SchedulerConfig('prefix-adaptive', memory, history, wait),
                              TimingModel(), clock)
        return scheduler, backend, clock

    def test_execution_mode_selection_across_shapes_steps_and_budgets(self):
        # 1. Single-step Boolean (K=1, P=350) and short choice (K=4, P=70) -> full-path-batching
        s, _, _ = self.make()
        s.submit(make_row('bool0', 'B', steps=1, prefix_len=350, boolean=True), 'B', 0, True)
        s.submit(make_row('arc0', 'C', steps=1, prefix_len=70, candidates=4), 'C', 0, True)
        r_bool = s.dispatch()
        r_arc = s.dispatch()
        self.assertEqual(r_bool['plan']['strategy'], 'full-path-batching')
        self.assertEqual(r_arc['plan']['strategy'], 'full-path-batching')
        self.assertEqual(r_bool['published_history_bytes'], 0)

        # 2. Long multi-step (P=6000, K=3):
        #    - step 0 (not last, generous cache) -> combined-8192
        #    - step 1 (last=True, warm prefix in cache!) -> within-request-sharing (reuses 6000, clones 0!)
        s.submit(make_row('l0', 'L', step=0, steps=2, prefix_len=6000, candidates=3), 'L', 0, False)
        r_l0 = s.dispatch()
        self.assertEqual((r_l0['plan']['strategy'], r_l0['plan']['cache_tokens']),
                         ('within-and-cross-request-sharing', 8192))
        self.assertEqual(r_l0['published_history_tokens'], 6000)

        s.submit(make_row('l1', 'L', step=1, steps=2, prefix_len=6200, candidates=3), 'L', 1, True)
        r_l1 = s.dispatch()
        self.assertEqual(r_l1['plan']['strategy'], 'within-request-sharing')
        self.assertEqual(r_l1['historical_match_tokens'], 6000)
        self.assertEqual(r_l1['pending_history_bytes'], 0)
        self.assertEqual(s.history.nbytes, 0)

        # 3. Intermediate cache budget (fits 4096 * 16 = 65,536 B, cannot fit 6000 * 16 = 96,000 B) -> combined-4096
        s4k, _, _ = self.make(history=70_000)
        s4k.submit(make_row('m0', 'M', step=0, steps=2, prefix_len=6000, candidates=3), 'M', 0, False)
        r_m0 = s4k.dispatch()
        self.assertEqual((r_m0['plan']['strategy'], r_m0['plan']['cache_tokens']),
                         ('within-and-cross-request-sharing', 4096))
        self.assertEqual(r_m0['published_history_tokens'], 4096)

        # 4. Tight cache budget (cannot even hold 4096 * 16 = 65,536 B, e.g. 16,000 B) -> within-request-sharing
        stight, _, _ = self.make(history=16_000)
        stight.submit(make_row('t0', 'T', step=0, steps=2, prefix_len=6000, candidates=3), 'T', 0, False)
        r_t0 = stight.dispatch()
        self.assertEqual(r_t0['plan']['strategy'], 'within-request-sharing')
        self.assertEqual(r_t0['pending_history_bytes'], 0)

        # 5. Tight total GPU memory (paged sharing exceeds memory; microbatch(1) fits!)
        smicro, _, _ = self.make(memory=120_000, history=16_000)
        smicro.submit(make_row('u0', 'U', step=0, steps=1, prefix_len=6000, candidates=12), 'U', 0, True)
        r_u0 = smicro.dispatch()
        self.assertEqual(r_u0['plan']['strategy'], 'full-path-microbatching')
        self.assertEqual(r_u0['status'], 'completed')

    def test_queue_rules_finish_warm_chains_rescue_aged_short_and_protect_cache(self):
        s, _, c = self.make(history=110_000, wait=30.)
        s.submit(make_row('a0', 'A', step=0, steps=3, prefix_len=6000, candidates=3), 'A', 0, False)
        s.submit(make_row('b0', 'B', step=0, steps=3, prefix_len=6000, candidates=3), 'B', 0, False)
        s.submit(make_row('q0', 'Q', step=0, steps=1, prefix_len=80, boolean=True), 'Q', 0, True)

        first = s.dispatch()
        self.assertEqual((first['request_id'], first['reason']), ('a0', 'fifo'))

        c.advance(35.)
        s.submit(make_row('a1', 'A', step=1, steps=3, prefix_len=6100, candidates=3), 'A', 1, False)
        second = s.dispatch()
        self.assertEqual((second['request_id'], second['reason']), ('q0', 'fast-wait-guard'))
        self.assertEqual(s.history.peek('A').request_id, 'a0')

        third = s.dispatch()
        self.assertEqual((third['request_id'], third['reason']), ('a1', 'warm-cache-continuation'))
        self.assertEqual(third['historical_match_tokens'], 6000)
        self.assertEqual(third['publication_evictions'], [])

        s.submit(make_row('q2', 'Q2', step=0, steps=1, prefix_len=60, candidates=4), 'Q2', 0, True)
        fourth = s.dispatch()
        self.assertEqual((fourth['request_id'], fourth['reason']), ('q2', 'non-evicting-fifo'))
        self.assertEqual(s.history.peek('A').request_id, 'a1')

        c.advance(60.)
        s.submit(make_row('a2', 'A', step=2, steps=3, prefix_len=6200, candidates=3), 'A', 2, True)
        fifth = s.dispatch()
        self.assertEqual((fifth['request_id'], fifth['reason']), ('b0', 'maximum-wait'))

    def test_each_ablation_changes_the_winner_when_its_rule_decides(self):
        s, _, c = self.make()
        a = s.submit(make_row('a', 'A', steps=1), 'A', 0, True)
        b = s.submit(make_row('b', 'B', steps=1), 'B', 0, True)
        cold = replace(s._offer(a), evictions=('victim',))
        fast = s._offer(b)
        warm = replace(fast, reuse=20, plan=None, seconds=1.0)
        cases = [
            ('without-fast-wait', [replace(cold, reuse=20), fast], 25, 'b', 'a'),
            ('without-warm-continuation', [replace(cold, evictions=()), warm], 0, 'b', 'a'),
            ('without-eviction-avoidance', [cold, fast], 0, 'b', 'a'),
            ('without-emergency-wait', [cold, warm], 91, 'a', 'b'),
        ]
        self.assertEqual(set(ABLATIONS), {case[0] for case in cases})
        for variant, offers, age, full_id, variant_id in cases:
            with self.subTest(variant=variant):
                self.assertEqual(select(offers, c() + age, 'prefix-adaptive', 30)[0].request.id, full_id)
                self.assertEqual(select(offers, c() + age, variant, 30)[0].request.id, variant_id)

    def test_mixed_adaptive_replay_passes_offline_audit_and_rejects_plan_tampering(self):
        s, b, c = self.make(history=110_000, wait=30.)
        rows = [
            make_row('s0', 'S0', steps=1, prefix_len=80, boolean=True),
            make_row('a0', 'A', step=0, steps=3, prefix_len=6000, candidates=3),
            make_row('a1', 'A', step=1, steps=3, prefix_len=6100, candidates=3),
            make_row('a2', 'A', step=2, steps=3, prefix_len=6200, candidates=3),
            make_row('b0', 'B', step=0, steps=2, prefix_len=5500, candidates=3),
            make_row('b1', 'B', step=1, steps=2, prefix_len=5600, candidates=3),
            make_row('s1', 'S1', steps=1, prefix_len=70, candidates=4),
        ]
        result = json.loads(json.dumps(
            replay(rows, s, active_sessions=3, trajectory_seed=1, sleep=c.advance), allow_nan=False
        ))
        self.assertTrue(result['complete'])
        shapes = {r['id']: b.prepare({'id': r['id'], 'states': r['states']}) for r in rows}
        reference = {}
        for r in rows:
            q = r['states'][0]['questions'][0]
            cids = [cand['id'] for cand in q['candidates']]
            probs = {cid: (0.7 if i == 0 else 0.3 / max(1, len(cids) - 1)) for i, cid in enumerate(cids)}
            reference[r['id']] = {'response': {'s': {'q': probs}}, 'decoded': {'s': {'q': cids[0]}}}
        audited = audit_replay(rows, result, shapes, reference, b.validate)
        self.assertEqual(audited['status'], 'accepted')
        self.assertEqual(audited['decoded_disagreements'], 0)
        self.assertEqual(audited['max_probability_error'], 0.)

        for variant in ABLATIONS:
            with self.subTest(variant=variant):
                clock = Clock()
                backend = MockAdaptiveBackend(clock)
                variant_scheduler = Scheduler(backend, replace(s.config, policy=variant), clock=clock)
                saved = replay(rows, variant_scheduler, active_sessions=3, trajectory_seed=1, sleep=clock.advance)
                checked = audit_replay(rows, saved, shapes, reference, backend.validate)
                changed = checked['dispatches_changed_vs_full_policy']
                self.assertTrue(0 <= changed <= len(rows))
                self.assertEqual(checked['status'], 'accepted')

        for tamper in ('plan_strategy', 'pub_evictions', 'pool_tokens'):
            broken = copy.deepcopy(result)
            if tamper == 'plan_strategy':
                broken['records'][0]['plan']['strategy'] = 'within-request-sharing'
            elif tamper == 'pub_evictions':
                broken['records'][1]['candidates'][0]['publication_evictions'] = ['FAKE']
            else:
                broken['records'][-1]['pool_allocated_tokens'] += 128
            with self.subTest(tamper=tamper), self.assertRaises(ValueError):
                audit_replay(rows, broken, shapes, reference, b.validate)


if __name__ == '__main__':
    unittest.main()
