"""Closed-loop real-trajectory replay with controlled, declared arrival times."""
from collections import OrderedDict
import heapq
import math
import random
import time


def replay(rows, scheduler, slo_seconds=None, arrival_interval=0., think_seconds=0., sleep=time.sleep,
           active_sessions=None, trajectory_seed=None):
    if active_sessions is not None and (type(active_sessions) is not int or active_sessions < 1):
        raise ValueError('Active session limit must be a positive integer')
    if trajectory_seed is not None and type(trajectory_seed) is not int:
        raise ValueError('Trajectory seed must be an integer')
    for value in (arrival_interval, think_seconds):
        if not math.isfinite(value) or value < 0:
            raise ValueError('Replay timing must be finite and nonnegative')
    if slo_seconds is not None and (not math.isfinite(slo_seconds) or slo_seconds <= 0):
        raise ValueError('Optional SLO must be finite and positive')
    if scheduler.config.policy == 'edf' and slo_seconds is None:
        raise ValueError('EDF requires an explicit SLO')
    # Raw future rows stay in the driver; features are extracted only at release.
    trajectories = OrderedDict()
    ids = set()
    for row in rows:
        tid, step = row['metadata']['episode_id'], row['metadata']['step']
        chain = trajectories.setdefault(tid, [])
        if type(step) is not int or step != len(chain) or row['id'] in ids:
            raise ValueError('Require unique request IDs and chronological complete trajectories')
        chain.append(row)
        ids.add(row['id'])
    for chain in trajectories.values():
        if any(r['metadata'].get('episode_steps', len(chain)) != len(chain) for r in chain):
            raise ValueError('Truncated trajectory')
    if not trajectories:
        raise ValueError('Empty replay')
    scheduler.reset()
    started = scheduler.clock()
    order = list(trajectories)
    if trajectory_seed is not None:
        random.Random(trajectory_seed).shuffle(order)
    initial_count = min(active_sessions or len(order), len(order))
    waiting = iter(order[initial_count:])
    events = [(started + i * arrival_interval, i, tid, 0) for i, tid in enumerate(order[:initial_count])]
    heapq.heapify(events)
    sequence = len(events)
    cancelled = []
    try:
        while events or scheduler.ready:
            # Admission and feature extraction consume real wall time. Arrivals
            # during GPU execution retain their scheduled timestamps on admission.
            while events and events[0][0] <= scheduler.clock():
                arrival, _, tid, step = heapq.heappop(events)
                chain = trajectories[tid]
                scheduler.submit(chain[step], tid, step, step == len(chain) - 1,
                                 arrival=arrival, deadline=arrival + slo_seconds if slo_seconds is not None else None)
            if not scheduler.ready:
                sleep(max(0., events[0][0] - scheduler.clock()))
                continue
            outcome = scheduler.dispatch()
            tid, step = outcome['trajectory'], outcome['step']
            chain = trajectories[tid]
            if outcome['status'] == 'completed' and step + 1 < len(chain):
                heapq.heappush(events, (outcome['finish'] + think_seconds, sequence, tid, step + 1))
                sequence += 1
            elif outcome['status'] != 'completed':
                cancelled.extend({'request_id': r['id'], 'trajectory': tid, 'status': 'cancelled',
                                  'reason': 'predecessor-failed'} for r in chain[step + 1:])
            if outcome['status'] != 'completed' or step == len(chain) - 1:
                replacement = next(waiting, None)
                if replacement is not None:
                    heapq.heappush(events, (outcome['finish'] + arrival_interval, sequence, replacement, 0))
                    sequence += 1
    finally:
        scheduler.backend.clear()
        scheduler.history.clear()
    elapsed = scheduler.clock() - started
    records = scheduler.records
    completed = [r for r in records if r['status'] == 'completed']
    metrics = {'elapsed_seconds': elapsed, 'offered_requests': len(rows), 'attempted_requests': len(records),
               'completed_requests': len(completed), 'failed_requests': sum(r['status'] == 'failed' for r in records),
               'infeasible_requests': sum(r['status'] == 'infeasible' for r in records),
               'cancelled_requests': len(cancelled),
               'deadline_misses': sum(not r['deadline_met'] for r in completed) if slo_seconds is not None else None,
               'slo_unsatisfied_requests': len(rows) - sum(r['deadline_met'] for r in completed) if slo_seconds is not None else None,
               'throughput_rps': len(completed) / elapsed if elapsed else 0.,
               'goodput_rps': ((sum(r['deadline_met'] for r in completed) / elapsed if elapsed else 0.)
                               if slo_seconds is not None else None),
               'scheduling_overhead_seconds': sum(r.get('scheduling_overhead_seconds', 0.) for r in records)}
    for name, field in [('latency', 'end_to_end_seconds'), ('queue_wait', 'queue_wait_seconds')]:
        values = sorted(r[field] for r in completed)
        for percentile in (50, 95, 99):
            metrics[f'{name}_p{percentile}_seconds'] = values[max(0, math.ceil(len(values) * percentile / 100) - 1)] if values else None
        metrics[f'{name}_max_seconds'] = max(values) if values else None
    return {'complete': len(completed) == len(rows), 'started': started, 'elapsed_seconds': elapsed,
            'metrics': metrics, 'records': records, 'admissions': scheduler.admissions,
            'cancelled': cancelled, 'scheduler': scheduler.metadata(),
            'arrival_model': {'kind': 'controlled_closed_loop_real_payloads', 'slo_seconds': slo_seconds,
                              'trajectory_arrival_interval_seconds': arrival_interval,
                              'successor_think_seconds': think_seconds,
                              'active_sessions': active_sessions,
                              'trajectory_seed': trajectory_seed,
                              'trajectory_order': order,
                              'admission': 'single-threaded; future requests invisible until release',
                              'boundary': 'Controlled arrivals, not measured production arrival timestamps'}}
