#!/usr/bin/env python3
"""Full-checkpoint CUDA scheduler correctness checks, not performance evidence."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from jevbench.contract import digest, model_input, validate_response, write_json
from jevbench.memory import CudaMonitor
from jevbench.ordering import predict_ordered
from jevbench.workloads import freeze, load_workload
from jevserve.jevsched import Scheduler, SchedulerConfig
from jevserve.jevsched.audit import audit_replay
from jevserve.jevsched.backend import FixedBackend, legacy
from jevserve.jevsched.replay import replay


def fixtures():
    rows = []
    for tid, kinds in [('choice', ['choice'] * 3), ('boolean', ['boolean'] * 3),
                       ('mixed', ['boolean', 'choice', 'boolean'])]:
        for step, kind in enumerate(kinds):
            candidates = ([{'id': 'false', 'text': 'No'}, {'id': 'true', 'text': 'Yes'}]
                          if kind == 'boolean' else
                          [{'id': 'a', 'text': 'Read a file'}, {'id': 'b', 'text': 'Run the existing tests'},
                           {'id': 'c', 'text': 'Finish' if step == 0 else 'Inspect the relevant changes'}])
            rows.append({'id': f'{tid}-{step}', 'family': 'cuda-correctness-fixture',
                         'metadata': {'episode_id': tid, 'step': step, 'episode_steps': 3},
                         'states': [{'id': 's', 'text': 'Files and tools are available in the repository. ' * 64
                                     + ('A file changed.' if step == 2 else ''),
                                     'questions': [{'id': 'q', 'kind': kind,
                                                    'instructions': 'Are files available?' if kind == 'boolean' else 'Choose an action.',
                                                    'candidates': candidates}]}]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--workload', type=Path, required=True, help='Frozen real-data correctness smoke sample')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    monitor = CudaMonitor(budget_bytes=20 * 1024**3)
    backend = None
    checks = []
    try:
        backend = FixedBackend.load(args.checkpoint)
        if backend.predictor.device.type != 'cuda':
            raise RuntimeError('CUDA validation cannot use CPU execution')
        write_json(args.out / 'identity.json', {'hardware': monitor.metadata(),
                   'gpu_uuid': str(monitor.properties.uuid), 'executor': backend.metadata(),
                   'performance_evidence': False})
        synthetic = fixtures()
        freeze(synthetic, args.out / 'fixtures', {'kind': 'synthetic correctness fixtures; not a performance workload'})
        real, manifest = load_workload(args.workload)
        write_json(args.out / 'workload-manifest.json', manifest)

        for label, rows, orders in [('fixtures', synthetic, ('state-first', 'question-first')),
                                    ('real-smoke', real, ('state-first',))]:
            for order in orders:
                backend.engine.order = order
                backend.clear()
                reference = {}
                independent = legacy.DecisionExecution(backend.predictor, backend.upstream,
                                                       'full-path-microbatching', order, microbatch=1)
                for row in rows:
                    payload = model_input(row)
                    if label == 'fixtures':
                        response = predict_ordered(backend.predictor, backend.upstream, [payload], order, 1)[row['id']]
                    else:
                        response = independent.predict([payload])[row['id']]
                    reference[row['id']] = {'response': response, 'decoded': validate_response(row, response)}
                reference_path = args.out / f'{label}-{order}-reference.json'
                write_json(reference_path, reference)
                shapes = {r['id']: backend.prepare(model_input(r)) for r in rows}
                one_history = max(len(s.prefix) for s in shapes.values()) * backend.kv_bytes_per_token
                if label == 'fixtures':
                    cases = [(policy, mode, cap, budget)
                             for policy in ('fifo', 'cache-first', 'sjf', 'adaptive')
                             for mode, cap, budget in [('no-history', 8192, 0),
                                                       ('one-history', 8192, one_history),
                                                       ('retained', 8192, 4 * 1024**3)]]
                    cases.append(('adaptive', 'partial-retention', 128, 4 * 1024**3))
                else:
                    cases = [('fifo', 'retained', 8192, 4 * 1024**3),
                             ('adaptive', 'retained', 8192, 4 * 1024**3),
                             ('adaptive', 'no-history', 8192, 0)]
                for policy, mode, cap, budget in cases:
                    name = f'{label}-{order}-{policy}-{mode}'
                    backend.engine.cache_tokens = cap
                    scheduler = Scheduler(backend, SchedulerConfig(policy, 20 * 1024**3, budget))
                    monitor.start()
                    result = replay(rows, scheduler)
                    result['memory'] = monitor.read()
                    path = args.out / f'{name}.json'
                    write_json(path, result)
                    saved = json.loads(path.read_text())
                    audited = audit_replay(rows, saved, shapes, reference, validate_response)
                    if not saved['memory']['budget_satisfied']:
                        raise ValueError('Allocator memory budget exceeded')
                    records = saved['records']
                    if mode == 'no-history' and any(r['historical_match_tokens'] for r in records):
                        raise ValueError('Evicted history was reused')
                    if mode in ('retained', 'partial-retention') and not any(r['historical_match_tokens'] for r in records):
                        raise ValueError('Expected historical reuse was not exercised')
                    if label == 'fixtures' and mode == 'one-history' and policy == 'fifo':
                        if not any(r['publication_evictions'] or r['dispatch_evictions'] for r in records):
                            raise ValueError('Expected LRU eviction was not exercised')
                    if backend.engine.history is not None or backend.engine.pool.allocator.occupied or scheduler.history.nbytes:
                        raise ValueError('History or paged allocations leaked after replay')
                    checks.append({'name': name, 'audit': audited, 'replay_sha256': digest(path),
                                   'reference_sha256': digest(reference_path), 'memory': saved['memory']})
                    print(f'PASS {name}: {len(records)} requests; max error {audited["max_probability_error"]:.3g}', flush=True)

        # A complete Boolean forward must not publish history if final validation fails.
        backend.engine.order = 'state-first'
        backend.engine.cache_tokens = 8192
        scheduler = Scheduler(backend, SchedulerConfig('fifo', 20 * 1024**3, 4 * 1024**3))
        validate = backend.validate
        def reject(payload, response):
            if payload['id'] == 'boolean-1':
                raise ValueError('injected Boolean validation rejection')
            return validate(payload, response)
        with patch.object(backend, 'validate', side_effect=reject):
            failed = replay(synthetic, scheduler)
        write_json(args.out / 'injected-failure.json', failed)
        if (failed['complete'] or failed['metrics']['failed_requests'] != 1 or
                [r['request_id'] for r in failed['cancelled']] != ['boolean-2'] or
                backend.engine.history is not None or backend.engine.pool.allocator.occupied or scheduler.history.nbytes):
            raise ValueError('Failure cleanup/cancellation check failed')
        maximum = max(c['audit']['max_probability_error'] for c in checks)
        write_json(args.out / 'validation.json', {'passed': True, 'performance_evidence': False,
                   'checks': checks, 'max_probability_error': maximum, 'injected_failure_cleanup': 'passed',
                   'injected_failure_sha256': digest(args.out / 'injected-failure.json'),
                   'reference_method': {'fixtures': 'independent original model full paths',
                                        'real-smoke': 'independent full-path microbatching, size 1'},
                   'workload_sha256': manifest['requests_sha256']})
        print(f'CUDA scheduler validation passed: {len(checks)} audited replays; max error {maximum:.9g}', flush=True)
    except Exception as exc:
        write_json(args.out / 'failure.json', {'error': f'{type(exc).__name__}: {exc}', 'completed_checks': checks})
        raise
    finally:
        if backend:
            backend.clear()
        monitor.close()


if __name__ == '__main__':
    main()
