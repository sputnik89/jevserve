"""Verify all §5 replays and regenerate metrics without previously published results."""
import argparse
from pathlib import Path
from statistics import median

from backend.contract import digest, read_json, write_json
from backend.model.nanojev import bundle_hash, release_lock
from benchmarks.common.inputs import LONG, SCHEDULING
from benchmarks.scheduling.benchmark import check_condition
from benchmarks.scheduling.matrix import aggregate, paper_conditions, replay_metrics
from scheduler.audit import require
from scheduler.cli.verify import verify_run
from scheduler.policy import ABLATIONS


def check_campaign(root, inputs):
    identity = read_json(root / 'identity.json')
    preflight = read_json(root / 'preflight/validation.json')
    hardware = read_json(root / 'preflight/identity.json')
    require(preflight['passed'] and preflight['workload_sha256'] == identity['smoke'] == LONG['development'],
            'Missing or mismatched development preflight')
    require(hardware['gpu_uuid'] == identity['gpu'], 'Preflight used a different GPU')
    require(identity['workloads'] == SCHEDULING, 'Campaign workloads differ from paper')
    require(identity['model'] == {f['path']: f['sha256'] for f in release_lock()['files']},
            'Campaign used a different checkpoint')
    config = read_json(Path(__file__).parent / 'configs/benchmark.json')
    require(digest(inputs / 'timing.json') == identity['timing'] and
            read_json(inputs / 'timing.json') == config['timing'], 'Timing profile changed')
    config['history_budgets_gib'] = {f'{g}gib': g for g in (0, 0.5, 2, 4)}
    plan = dict(config=config, prompt_order='state-first', source_hashes=identity['source'],
                workloads={k: {'requests_sha256': v} for k, v in SCHEDULING.items()})
    found = {p.parent.relative_to(root / 'conditions').as_posix()
             for p in (root / 'conditions').rglob('run.json')}
    require(found == set(paper_conditions()), f'Unexpected or missing conditions: {found ^ set(paper_conditions())}')
    return identity, plan


def summarize(root, inputs, checkpoint):
    identity, plan = check_campaign(root, inputs)
    results = {}
    packages = None
    for name in paper_conditions():
        workload, backend, policy, budget = name.split('/')
        run = root / 'conditions' / name
        reference = root / 'references' / workload
        meta = read_json(run / 'run.json')
        cell = dict(workload=workload, policy=policy, budget=budget)
        check_condition(plan, cell, meta, read_json(reference / 'summary.json'), identity['gpu'])
        require(meta['arguments']['backend'] == backend, 'Wrong backend for ' + name)
        require(meta['timing_profile_sha256'] == identity['timing'], 'Timing file differs')
        model = meta['executor']['model']
        require(model['checkpoint_sha256'] == identity['model']['best.safetensors'] and
                model['tokenizer_sha256'] == bundle_hash(identity['model'], 'tokenizer/'),
                'Model hashes differ from the campaign')
        require(model['precision'] == dict(parameter_storage='float32', compute='fp32', tf32=False),
                'Expected IEEE FP32')
        if packages is None:
            packages = meta['packages']
        require(meta['packages'] == packages, 'Worker packages differ')
        audit, rows, shapes = verify_run(run, inputs / 'workloads' / workload, checkpoint, reference)
        require(audit == read_json(root / 'audits' / (name + '.json')), 'Saved audit mismatch: ' + name)
        checks = list(audit['replays'].values())
        metrics = [replay_metrics(rows, read_json(run / file), shapes) for file in audit['replays']]
        results[name] = {
            'rps': median(m['throughput_rps'] for m in metrics),
            'p95': median(m['overall']['latency_seconds']['p95'] for m in metrics),
            'audited': sum(a['requests_audited'] for a in checks),
            'max_error': max(a['max_probability_error'] for a in checks),
            'disagreements': sum(a['decoded_disagreements'] for a in checks),
            'changed_dispatches': (sum(a['dispatches_changed_vs_full_policy'] for a in checks)
                                   if policy in ABLATIONS else None),
            'summary_sha256': audit['summary_sha256'],
            'peak_allocated_bytes': max(m['peak_allocated_bytes'] for m in metrics),
            'median': aggregate(metrics),
        }
        print('Verified', name, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('campaign', 'inputs', 'checkpoint', 'out'):
        parser.add_argument('--' + flag, type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'Use a new output file')
    results = summarize(args.campaign, args.inputs, args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, results)
    print(f"Verified {len(results)} conditions, {sum(m['audited'] for m in results.values())} requests")


if __name__ == '__main__':
    main()
