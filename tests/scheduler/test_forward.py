"""Actual CPU transformer forward checks; synthetic fixtures are not benchmarks."""
import copy
import json
from pathlib import Path
import unittest
import tempfile
from unittest.mock import patch

from scheduler import Scheduler, SchedulerConfig
from backend.paths import checkpoint_dir
from backend.execution import DecisionExecution
from scheduler.backend import AdaptiveBackend, FixedBackend
from scheduler.replay import replay
from tests.scheduler.test_scheduler import row


def boolean_row(rid, trajectory='A', step=0, length=20):
    payload = row(rid, trajectory, step, length=length)
    payload['gold']['s']['q'] = 'true'
    payload['states'][0]['questions'] = [
        {'id': 'q', 'kind': 'boolean', 'instructions': 'Is a test file present?',
         'candidates': [{'id': 'false', 'text': 'No'}, {'id': 'true', 'text': 'Yes'}]}]
    return payload


class ForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from backend.workloads.public import tokenizer_tools
        cls.tokenizer, cls.upstream, _ = tokenizer_tools(checkpoint_dir())

    def setUp(self):
        import torch
        from transformers import Qwen3Config, Qwen3Model
        from types import SimpleNamespace
        torch.manual_seed(12)
        cfg = Qwen3Config(vocab_size=len(self.tokenizer), hidden_size=32, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, max_position_embeddings=8192, use_cache=False)
        cfg._attn_implementation = 'sdpa'
        model = self.upstream.load_decision_model_class()(Qwen3Model(cfg), 'attention').eval()
        with torch.no_grad(): model.set_output.weight.normal_(std=.02)
        self.predictor = SimpleNamespace(model=model, tokenizer=self.tokenizer, limit=8192,
                                         device=torch.device('cpu'), precision='fp32')

    def make(self, order='state-first', budget=1024**2):
        backend = FixedBackend(self.predictor, self.upstream, order, 8192, workspace_reserve_bytes=0)
        scheduler = Scheduler(backend, SchedulerConfig('fifo', 2 * 1024**3, budget))
        return backend, scheduler

    def equivalent(self, payload, response):
        from backend.contract import model_input, validate_response
        from backend.model.ordering import predict_ordered
        expected = predict_ordered(self.predictor, self.upstream, [model_input(payload)],
                                   self.order, 1)[payload['id']]
        self.assertEqual(validate_response(payload, response), validate_response(payload, expected))
        for cid, value in expected['s']['q'].items():
            self.assertLessEqual(abs(response['s']['q'][cid] - value), 1e-5)

    def test_boolean_native_head_single_path_and_immutable_same_trajectory_reuse(self):
        import torch
        for self.order in ('state-first',):
            backend, scheduler = self.make(self.order)
            a0, b0 = boolean_row('a0'), boolean_row('b0', 'B')
            scheduler.submit(a0, 'A', 0, False)
            scheduler.submit(b0, 'B', 0, False)
            first = scheduler.dispatch()
            frozen = scheduler.history.peek('A')
            tensors = [(layer.keys.clone(), layer.values.clone()) for layer in frozen.value['cache'].layers]
            second = scheduler.dispatch()
            self.assertEqual(second['historical_match_tokens'], 0)
            a1 = boolean_row('a1', step=1)
            request = scheduler.submit(a1, 'A', 1, True)
            self.assertEqual(request.shape.features()['candidate_count'], 1)
            calls = []
            handle = self.predictor.model.backbone.register_forward_pre_hook(
                lambda m, a, k: calls.append(tuple(k['input_ids'].shape)), with_kwargs=True)
            try:
                third = scheduler.dispatch()
            finally:
                handle.remove()
            self.assertEqual(calls, [(1, request.shape.suffix_lengths[0])])
            self.assertEqual(third['historical_source_request'], 'a0')
            self.assertEqual(third['historical_match_tokens'], len(request.shape.prefix))
            for layer, (keys, values) in zip(frozen.value['cache'].layers, tensors):
                self.assertTrue(torch.equal(layer.keys, keys))
                self.assertTrue(torch.equal(layer.values, values))
            for payload, result in [(a0, first), (b0, second), (a1, third)]:
                self.assertEqual(result['status'], 'completed')
                self.assertEqual(set(result['response']['s']['q']), {'false', 'true'})
                self.assertEqual(result['execution']['candidate_paths'], 1)
                self.assertEqual(result['execution']['within_request_tokens_avoided'], 0)
                self.equivalent(payload, result['response'])
            self.assertIsNone(scheduler.history.peek('A'))
            self.assertIsNone(backend.engine.history)
            self.assertEqual(backend.engine.pool.allocator.occupied, 0)
            scheduler.reset()
            scheduler.submit(a0, 'A', 0, False)
            self.assertEqual(scheduler.dispatch()['historical_match_tokens'], 0)
            scheduler.reset()

    def test_mixed_question_replays_audit_with_and_without_retained_history(self):
        from backend.contract import model_input, validate_response
        from backend.model.ordering import predict_ordered, prepare_ordered_examples
        from backend.model.nanojev import pack_requests
        from scheduler.audit import audit_replay
        from scheduler.types import Shape
        # Each trajectory changes question kind, exercising both native heads
        # and partial prefix matches across kind transitions.
        rows = [boolean_row('a0'), row('a1', 'A', 1, length=20),
                row('b0', 'B', length=20), boolean_row('b1', 'B', 1)]
        for self.order in ('state-first',):
            reference, shapes = {}, {}
            for payload in rows:
                clean = model_input(payload)
                response = predict_ordered(self.predictor, self.upstream, [clean], self.order, 1)[payload['id']]
                reference[payload['id']] = {'response': response, 'decoded': validate_response(payload, response)}
                # Reconstruct shapes independently, as the offline verifier does.
                packed, _ = pack_requests([clean])
                ex, = prepare_ordered_examples(packed, self.tokenizer, self.predictor.limit, self.upstream, self.order)
                tails = [self.tokenizer.encode(f'Candidate:\n{text}\nDecision:', add_special_tokens=False)
                         + [self.tokenizer.eos_token_id] for text in ex['candidate_texts']]
                shapes[payload['id']] = Shape(tuple(ex['leaf_tokens'][0][:-len(tails[0])]), tuple(map(len, tails)))
            for budget in (0, 1024**2):
                for policy in ('fifo', 'adaptive'):
                    backend, _ = self.make(self.order, budget)
                    scheduler = Scheduler(backend, SchedulerConfig(policy, 2 * 1024**3, budget))
                    result = replay(rows, scheduler)
                    saved = json.loads(json.dumps(result, allow_nan=False))
                    audited = audit_replay(rows, saved, shapes, reference, validate_response)
                    self.assertEqual(audited['status'], 'accepted')
                    self.assertLessEqual(audited['max_probability_error'], 1e-5)
                    if budget == 0:
                        self.assertTrue(all(r['historical_match_tokens'] == 0 for r in saved['records']))
                    elif self.order == 'state-first':
                        self.assertTrue(all(r['historical_match_tokens'] > 0 for r in saved['records'] if r['step'] == 1))
                    self.assertEqual(scheduler.history.nbytes, 0)
                    self.assertIsNone(backend.engine.history)
                    damaged = copy.deepcopy(saved)
                    record = next(r for r in damaged['records'] if r['request_id'] == 'a0')
                    record['execution']['candidate_paths'] = 2
                    with self.assertRaisesRegex(ValueError, 'shape mismatch'):
                        audit_replay(rows, damaged, shapes, reference, validate_response)

    def test_boolean_validation_failure_cleans_history_and_cancels_successor(self):
        self.order = 'state-first'
        backend, scheduler = self.make()
        rows = [boolean_row('a0'), boolean_row('a1', step=1),
                row('b0', 'B', length=20), row('b1', 'B', 1, length=20)]
        validate = backend.validate
        def reject_boolean(payload, response):
            if payload['id'] == 'a0':
                self.assertIsNone(scheduler.history.peek('A'))
                raise ValueError('injected Boolean validation rejection')
            return validate(payload, response)
        with patch.object(backend, 'validate', side_effect=reject_boolean):
            result = replay(rows, scheduler)
        self.assertFalse(result['complete'])
        self.assertEqual(result['records'][0]['status'], 'failed')
        self.assertEqual([r['request_id'] for r in result['cancelled']], ['a1'])
        self.assertTrue(all(r['status'] == 'completed' for r in result['records'][1:]))
        self.assertEqual(scheduler.history.nbytes, 0)
        self.assertIsNone(backend.engine.history)
        self.assertEqual(backend.engine.pool.allocator.occupied, 0)

    def test_bounded_mixed_sessions_replenish_and_preserve_native_outputs(self):
        from backend.contract import model_input, validate_response
        from backend.model.ordering import predict_ordered
        from scheduler.audit import audit_replay
        self.order = 'state-first'
        rows = [boolean_row('a0'), boolean_row('a1', step=1), row('b0', 'B'), row('b1', 'B', 1),
                boolean_row('c0', 'C'), row('c1', 'C', 1)]
        reference = {}
        for payload in rows:
            response = predict_ordered(self.predictor, self.upstream, [model_input(payload)], self.order, 1)[payload['id']]
            reference[payload['id']] = {'response': response, 'decoded': validate_response(payload, response)}
        for policy in ('fifo', 'adaptive'):
            backend, _ = self.make()
            scheduler = Scheduler(backend, SchedulerConfig(policy, 2 * 1024**3, 1024**2))
            result = replay(rows, scheduler, active_sessions=2, trajectory_seed=3)
            shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
            audited = audit_replay(rows, json.loads(json.dumps(result)), shapes, reference, validate_response)
            self.assertEqual(audited['status'], 'accepted')
            self.assertEqual(audited['decoded_disagreements'], 0)
            self.assertEqual(scheduler.history.nbytes, 0)

    def test_interleaved_identical_prefixes_never_cross_trajectory_boundary(self):
        import torch
        for self.order in ('state-first',):
            backend, scheduler = self.make(self.order)
            a0, b0 = row('a0', 'A', length=40), row('b0', 'B', length=40)
            for payload, tid in [(a0, 'A'), (b0, 'B')]:
                scheduler.submit(payload, tid, 0, False, deadline=scheduler.clock()+100)
            first = scheduler.dispatch()
            frozen = scheduler.history.peek('A')
            tensors = [(l.keys.clone(), l.values.clone()) for l in frozen.value['cache'].layers]
            second = scheduler.dispatch()
            self.assertEqual(second['historical_match_tokens'], 0)
            a1 = row('a1', 'A', step=1, length=40)
            a1['states'][0]['questions'][0]['candidates'][1]['text'] = 'A completely different private suffix'
            scheduler.submit(a1, 'A', 1, True, deadline=scheduler.clock()+100)
            calls = []
            handle = self.predictor.model.backbone.register_forward_pre_hook(
                lambda m,a,k: calls.append(tuple(k['input_ids'].shape)), with_kwargs=True)
            third = scheduler.dispatch()
            handle.remove()
            self.assertEqual(third['historical_source_request'], 'a0')
            self.assertEqual(len(calls), 1)  # reused entire trunk; only private suffix forward
            for layer, (key, value) in zip(frozen.value['cache'].layers, tensors):
                self.assertTrue(torch.equal(layer.keys, key)); self.assertTrue(torch.equal(layer.values, value))
            for payload, result in [(a0, first), (b0, second), (a1, third)]:
                self.assertEqual(result['status'], 'completed')
                self.equivalent(payload, result['response'])
            self.assertIsNone(scheduler.history.peek('A'))
            self.assertIsNone(backend.engine.history)
            self.assertEqual(backend.engine.pool.allocator.occupied, 0)
            scheduler.reset()

    def test_validation_failure_never_publishes_and_clears_all_history(self):
        self.order = 'state-first'
        backend, scheduler = self.make()
        for tid in ('A', 'B'):
            scheduler.submit(row(tid+'0', tid, length=40), tid, 0, False, deadline=scheduler.clock()+100)
            scheduler.dispatch()
        old = scheduler.history.peek('A')
        scheduler.submit(row('A1', 'A', 1, length=40), 'A', 1, False, deadline=scheduler.clock()+100)
        def reject(*args):
            self.assertIs(scheduler.history.peek('A'), old)
            raise ValueError('injected validation rejection')
        with patch.object(backend, 'validate', side_effect=reject):
            result = scheduler.dispatch()
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(scheduler.history.nbytes, 0)
        self.assertIsNone(backend.engine.history)
        self.assertEqual(backend.engine.pool.allocator.occupied, 0)
        self.assertEqual(self.predictor.model.backbone.config._attn_implementation, 'sdpa')

    def test_evicted_history_is_recomputed_and_replay_reset_is_cold(self):
        self.order = 'state-first'
        backend, scheduler = self.make(budget=0)
        rows = [row('a0', 'A', length=20), row('a1', 'A', 1, length=20),
                row('b0', 'B', length=20), row('b1', 'B', 1, length=20)]
        for _ in range(2):
            result = replay(rows, scheduler, 100)
            self.assertTrue(result['complete'])
            self.assertTrue(all(r['historical_match_tokens'] == 0 for r in result['records']))
            for r in result['records']:
                self.equivalent(next(x for x in rows if x['id'] == r['request_id']), r['response'])

    def test_saved_forward_replay_passes_independent_audit_and_detects_tampering(self):
        from scheduler.audit import audit_replay
        from backend.contract import model_input, validate_response
        self.order = 'state-first'
        backend, scheduler = self.make()
        rows = [row('a0', 'A', length=20), row('a1', 'A', 1, length=20),
                row('b0', 'B', length=20), row('b1', 'B', 1, length=20)]
        result = replay(rows, scheduler)
        self.assertIsNone(result['metrics']['goodput_rps'])
        shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
        independent = DecisionExecution(self.predictor, self.upstream, 'full-path-batching', self.order)
        reference = {}
        for r in rows:
            response = independent.predict([model_input(r)])[r['id']]
            reference[r['id']] = {'response': response, 'decoded': validate_response(r, response)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'replay.json'
            path.write_text(json.dumps(result, allow_nan=False))
            saved = json.loads(path.read_text())
            audited = audit_replay(rows, saved, shapes, reference, validate_response)
            self.assertEqual(audited['status'], 'accepted')
            self.assertLessEqual(audited['max_probability_error'], 1e-5)
            saved['records'][2]['execution']['historical_source_request'] = 'b0'
            with self.assertRaisesRegex(ValueError, 'history source'):
                audit_replay(rows, saved, shapes, reference, validate_response)

    def test_adaptive_backend_and_prefix_adaptive_policy_preserve_equivalence_and_audit(self):
        from scheduler.audit import audit_replay
        from backend.contract import model_input, validate_response
        self.order = 'state-first'
        backend = AdaptiveBackend(self.predictor, self.upstream, self.order, workspace_reserve_bytes=0)
        scheduler = Scheduler(backend, SchedulerConfig('prefix-adaptive', 2 * 1024**3, 1024**2))
        s_bool = boolean_row('short_bool', 'SB', step=0, length=10)
        s_bool['metadata']['episode_steps'] = 1
        s_choice = row('short_choice', 'SC', step=0, length=12)
        s_choice['metadata']['episode_steps'] = 1
        l_a0 = row('long_a0', 'LA', step=0, length=600)
        l_a1 = row('long_a1', 'LA', step=1, length=610)
        rows = [s_bool, s_choice, l_a0, l_a1]
        warmup = replay(rows, scheduler, active_sessions=3, trajectory_seed=0)
        self.assertTrue(warmup['complete'])
        self.assertTrue(any(r['pool_allocated_tokens'] > 0 for r in warmup['records']))
        result = replay(rows, scheduler, active_sessions=3, trajectory_seed=0)
        self.assertEqual(result['records'][0]['pool_allocated_tokens'], 0)
        self.assertTrue(result['complete'])
        by_id = {r['request_id']: r for r in result['records']}
        self.assertEqual(by_id['short_bool']['plan']['strategy'], 'full-path-batching')
        self.assertEqual(by_id['short_choice']['plan']['strategy'], 'full-path-batching')
        self.assertEqual(by_id['long_a0']['plan']['strategy'], 'within-and-cross-request-sharing')
        self.assertEqual(by_id['long_a1']['plan']['strategy'], 'within-request-sharing')
        self.assertGreater(by_id['long_a1']['historical_match_tokens'], 0)
        self.assertEqual(by_id['long_a1']['pending_history_bytes'], 0)
        shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
        independent = DecisionExecution(self.predictor, self.upstream, 'full-path-batching', self.order)
        reference = {}
        for r in rows:
            response = independent.predict([model_input(r)])[r['id']]
            reference[r['id']] = {'response': response, 'decoded': validate_response(r, response)}
        saved = json.loads(json.dumps(result, allow_nan=False))
        audited = audit_replay(rows, saved, shapes, reference, validate_response)
        self.assertEqual(audited['status'], 'accepted')
        self.assertEqual(audited['decoded_disagreements'], 0)
        self.assertLessEqual(audited['max_probability_error'], 1e-5)


if __name__ == '__main__':
    unittest.main()
