#!/usr/bin/env python3
"""Run one fixed- or adaptive-backend scheduling policy in a fresh CUDA process."""
import argparse
import json
import math
import importlib.metadata
from pathlib import Path
import tarfile

from backend.contract import digest, write_json
from backend.utils.memory import CudaMonitor
from backend.workloads.io import load_workload
from scheduler import Scheduler, SchedulerConfig
from scheduler.policy import ABLATIONS, POLICIES, TimingModel
from scheduler.replay import replay
from scheduler.provenance import REPO, source_paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workload', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--policy', choices=POLICIES, default='adaptive')
    p.add_argument('--backend', choices=['fixed', 'adaptive'], default=None,
                   help='Execution backend (defaults to adaptive for prefix-adaptive, fixed otherwise)')
    p.add_argument('--prompt-order', choices=['state-first'], default='state-first')
    p.add_argument('--cache-tokens', type=int, default=8192)
    p.add_argument('--gpu-budget-gib', type=float, required=True)
    p.add_argument('--history-budget-gib', type=float, required=True)
    p.add_argument('--workspace-reserve-gib', type=float, default=2.)
    p.add_argument('--slo-seconds', type=float, help='Optional latency target for reporting; required for EDF')
    p.add_argument('--max-wait-seconds', type=float, default=30.)
    p.add_argument('--arrival-interval-seconds', type=float, default=0.)
    p.add_argument('--think-seconds', type=float, default=0.)
    p.add_argument('--active-sessions', type=int, help='Bound active trajectories and replenish on completion')
    p.add_argument('--trajectory-seeds', type=int, nargs='+', help='One paired admission-order seed per measured replay')
    p.add_argument('--timing-profile', type=Path, help='JSON with TimingModel coefficients; calibrate on development only')
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--repeats', type=int, default=5)
    a = p.parse_args()
    if a.warmup < 0 or a.repeats < 1:
        p.error('Require nonnegative warm-up and positive repeats')
    if a.active_sessions is not None and a.active_sessions < 1:
        p.error('--active-sessions must be positive')
    if a.trajectory_seeds is not None and len(a.trajectory_seeds) != a.repeats:
        p.error('Supply one trajectory seed per measured replay')
    uses_planner = a.policy == 'prefix-adaptive' or a.policy in ABLATIONS
    backend_kind = a.backend or ('adaptive' if uses_planner else 'fixed')
    config = SchedulerConfig(a.policy, int(a.gpu_budget_gib * 1024**3), int(a.history_budget_gib * 1024**3),
                             a.max_wait_seconds)
    if a.policy == 'edf' and a.slo_seconds is None:
        p.error('EDF requires --slo-seconds')
    if a.slo_seconds is not None and (not math.isfinite(a.slo_seconds) or a.slo_seconds <= 0):
        p.error('--slo-seconds must be finite and positive')
    profile = json.loads(a.timing_profile.read_text()) if a.timing_profile else {}
    timing = TimingModel(**profile)
    rows, manifest = load_workload(a.workload)
    a.out.mkdir(parents=True, exist_ok=False)
    source_files = source_paths(REPO)
    with tarfile.open(a.out / 'source.tar.gz', 'w:gz') as archive:
        for path in source_files:
            archive.add(path, arcname=str(path.relative_to(REPO)))
    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    if a.backend is None:
        args_dict.pop('backend', None)
    metadata = {'study': 'adaptive-scheduling', 'arguments': args_dict,
                'workload_sha256': manifest['requests_sha256'],
                'source_hashes': {str(f.relative_to(REPO)): digest(f) for f in source_files},
                'source_archive_sha256': digest(a.out / 'source.tar.gz'),
                'timing_model_parameters': {'seconds_per_unit': timing.initial, 'fixed_seconds': timing.fixed, 'alpha': timing.alpha},
                'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions() if d.metadata.get('Name')},
                'timing_profile_sha256': digest(a.timing_profile) if a.timing_profile else None,
                'timing_prior_status': 'user-supplied' if profile else 'uncalibrated-default',
                'performance_validation': 'requires independent same-order reference audit'}
    write_json(a.out / 'run.json', metadata)
    monitor = None
    scheduler = None
    try:
        monitor = CudaMonitor(budget_bytes=config.memory_budget_bytes)
        from scheduler.backend import AdaptiveBackend, FixedBackend
        reserve_bytes = int(a.workspace_reserve_gib * 1024**3)
        if backend_kind == 'adaptive':
            backend = AdaptiveBackend.load(a.checkpoint, prompt_order=a.prompt_order,
                                           workspace_reserve_bytes=reserve_bytes)
        else:
            backend = FixedBackend.load(a.checkpoint, prompt_order=a.prompt_order, cache_tokens=a.cache_tokens,
                                        workspace_reserve_bytes=reserve_bytes)
        scheduler = Scheduler(backend, config, timing)
        metadata.update(hardware=monitor.metadata(), executor=backend.metadata(),
                        gpu_uuid=str(monitor.properties.uuid))
        write_json(a.out / 'run.json', metadata)
        seeds = a.trajectory_seeds or [None] * a.repeats
        def run_one(seed):
            return replay(rows, scheduler, a.slo_seconds, a.arrival_interval_seconds, a.think_seconds,
                          active_sessions=a.active_sessions, trajectory_seed=seed)
        for _ in range(a.warmup):
            result = run_one(seeds[0])
            if not result['complete']:
                write_json(a.out / 'warmup-failure.json', result)
                raise RuntimeError('Warm-up did not complete; see saved evidence')
        summaries = []
        for i in range(a.repeats):
            monitor.start()
            result = run_one(seeds[i])
            result['memory'] = monitor.read()
            write_json(a.out / f'replay-{i:03d}.json', result)
            summaries.append({'complete': result['complete'], 'metrics': result['metrics'], 'memory': result['memory']})
            print(f'Replay {i + 1}/{a.repeats}: {result["metrics"]["completed_requests"]}/{len(rows)} completed', flush=True)
        write_json(a.out / 'summary.json', {'runs': summaries, 'replay_sha256': {
            f'replay-{i:03d}.json': digest(a.out / f'replay-{i:03d}.json') for i in range(a.repeats)}})
        return 0 if all(r['complete'] for r in summaries) else 1
    except Exception as exc:
        if scheduler:
            write_json(a.out / 'partial-records.json', {'records': scheduler.records, 'admissions': scheduler.admissions})
        write_json(a.out / 'failure.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise
    finally:
        if scheduler:
            scheduler.backend.clear()
            scheduler.history.clear()
        if monitor:
            monitor.close()


if __name__ == '__main__':
    raise SystemExit(main())
