"""Workload preparation and reporting for policy comparison and cache pressure."""
import copy
import math
import random
import statistics

from scheduler.types import common_prefix

BENCHMARK_POLICIES = ('fifo', 'cache-first', 'sjf', 'adaptive')


def validate_config(config):
    expected = {'active_sessions', 'seeds', 'warmup', 'gpu_budget_gib', 'history_budgets_gib',
                'cache_tokens', 'workspace_reserve_gib', 'max_wait_seconds', 'timing', 'condition_order_seed'}
    if set(config) != expected:
        raise ValueError('Unexpected or missing benchmark configuration keys')
    for key in ('active_sessions', 'cache_tokens'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError('Require positive ' + key)
    if config['active_sessions'] != 16:
        raise ValueError('This benchmark fixes 16 active sessions; no concurrency sweep')
    if type(config['warmup']) is not int or config['warmup'] < 1:
        raise ValueError('Require at least one complete warm-up replay')
    if (len(config['seeds']) != 5 or any(type(s) is not int for s in config['seeds'])
            or len(set(config['seeds'])) != 5 or type(config['condition_order_seed']) is not int):
        raise ValueError('Require five distinct paired seeds and an integer condition-order seed')
    for key in ('gpu_budget_gib', 'workspace_reserve_gib', 'max_wait_seconds'):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Require finite positive ' + key)
    budgets = config['history_budgets_gib']
    if set(budgets) != {'tight', 'moderate', 'generous'}:
        raise ValueError('Require tight, moderate, and generous history budgets')
    values = [budgets[k] for k in ('tight', 'moderate', 'generous')]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError('Invalid history budget')
    if not 0 < values[0] < values[1] < values[2] <= config['gpu_budget_gib']:
        raise ValueError('History budgets must increase and fit the fixed total GPU budget')
    from scheduler.policy import TimingModel
    TimingModel(**config['timing'])


def paper_conditions():
    """The 29 distinct Section 5 conditions in campaign order."""
    from scheduler.policy import ABLATIONS
    systems = ['fixed/fifo', 'fixed/sjf', 'fixed/cache-first', 'adaptive/prefix-adaptive']
    for workload in ('short', 'long', 'mixed'):
        for system in systems:
            yield f'{workload}/{system}/2gib'
    yield 'mixed/adaptive/fifo/2gib'
    for policy in ABLATIONS:
        yield f'mixed/adaptive/{policy}/2gib'
    for budget in ('0', '0.5', '4'):
        for system in systems:
            yield f'mixed/{system}/{budget}gib'


def cells(config):
    validate_config(config)
    result = []
    for workload in ('short', 'long', 'mixed'):
        for budget in (('moderate',) if workload == 'short' else ('tight', 'moderate', 'generous')):
            for policy in BENCHMARK_POLICIES:
                experiments = ['policy-comparison'] if budget == 'moderate' else []
                if workload != 'short':
                    experiments.append('cache-pressure')
                result.append({'id': f'{workload}/{budget}/{policy}', 'workload': workload,
                               'budget': budget, 'policy': policy, 'experiments': experiments})
    random.Random(config['condition_order_seed']).shuffle(result)
    return result


def workload_rows(short, long):
    """Preserve payloads and real chains; public questions are independent sessions."""
    short, long = copy.deepcopy(short), copy.deepcopy(long)
    ids = [r['id'] for r in short + long]
    if len(ids) != len(set(ids)):
        raise ValueError('Short and long request IDs must be disjoint')
    for row in short:
        row.setdefault('metadata', {}).update(episode_id='public:' + row['id'], step=0, episode_steps=1,
                                             scheduler_cohort='short')
    for row in long:
        row['metadata']['scheduler_cohort'] = 'long'
    short_tids = {r['metadata']['episode_id'] for r in short}
    if short_tids & {r['metadata']['episode_id'] for r in long}:
        raise ValueError('Session identities collide across workloads')
    for row in short + long:
        if len(row['states']) != 1 or len(row['states'][0]['questions']) != 1:
            raise ValueError('One state and one question per scheduling request')
    chains = {}
    for row in long:
        chain = chains.setdefault(row['metadata']['episode_id'], [])
        if type(row['metadata']['step']) is not int or row['metadata']['step'] != len(chain):
            raise ValueError('Real trajectories must preserve chronological complete steps')
        chain.append(row)
    if any(row['metadata']['episode_steps'] != len(chain) for chain in chains.values() for row in chain):
        raise ValueError('Truncated real trajectory')
    return {'short': short, 'long': long, 'mixed': short + long}


def percentiles(values):
    values = sorted(values)
    if not values:
        return {'p50': None, 'p95': None, 'max': None}
    return {'p50': values[math.ceil(len(values) * .5) - 1],
            'p95': values[math.ceil(len(values) * .95) - 1], 'max': values[-1]}


def describe(rows, records):
    ids = {r['id'] for r in rows}
    selected = [r for r in records if r['request_id'] in ids]
    by_id = {r['request_id']: r for r in selected}
    labeled = [r for r in rows if r.get('gold') is not None]
    chains = {}
    for record in selected:
        chains.setdefault(record['trajectory'], []).append(record)
    completion = [max(r['finish'] for r in chain) - min(r['arrival'] for r in chain) for chain in chains.values()]
    return {'requests': len(selected), 'labeled_requests': len(labeled),
            'accuracy': sum(by_id[r['id']]['decoded'] == r['gold'] for r in labeled) / len(labeled) if labeled else None,
            'latency_seconds': percentiles(r['end_to_end_seconds'] for r in selected),
            'queue_wait_seconds': percentiles(r['queue_wait_seconds'] for r in selected),
            'trajectory_completion_seconds': percentiles(completion)}


def replay_metrics(rows, result, shapes):
    """Summarize accepted traces; no pooling of per-replay latency quantiles."""
    if not result['complete'] or result['cancelled'] or any(r['status'] != 'completed' for r in result['records']):
        raise ValueError('Incomplete runs cannot produce accepted performance metrics')
    records = result['records']
    cap = result['scheduler']['execution']['cache_tokens_per_trajectory']
    previous, potential = {}, 0
    for row in rows:
        tid = row['metadata']['episode_id']
        prefix = shapes[row['id']].prefix
        if tid in previous:
            potential += common_prefix(prefix, previous[tid][:cap])
        previous[tid] = prefix
    reused = sum(r['historical_match_tokens'] for r in records)
    if reused > potential:
        raise ValueError('Reuse exceeds the previous-request prefix opportunity')
    summary = {'throughput_rps': result['metrics']['throughput_rps'], 'makespan_seconds': result['elapsed_seconds'],
               'overall': describe(rows, records), 'by_cohort': {}, 'by_source': {},
               'historical_tokens_reused': reused, 'potential_historical_tokens': potential,
               'historical_tokens_lost': potential - reused,
               'historical_reuse_fraction': reused / potential if potential else None,
               'computed_tokens': sum(r['execution']['computed_tokens'] for r in records),
               'evictions': sum(len(r['dispatch_evictions']) + len(r['publication_evictions']) for r in records),
               'dispatch_overhead_seconds': sum(r['scheduling_overhead_seconds'] for r in records),
               'waiting_protection_dispatches': sum(r['reason'] == 'maximum-wait' for r in records),
               'peak_allocated_bytes': result['memory']['peak_allocated_bytes'],
               'peak_reserved_bytes': result['memory']['peak_reserved_bytes']}
    for cohort in sorted({r['metadata']['scheduler_cohort'] for r in rows}):
        summary['by_cohort'][cohort] = describe([r for r in rows if r['metadata']['scheduler_cohort'] == cohort], records)
    for family in sorted({r['family'] for r in rows}):
        summary['by_source'][family] = describe([r for r in rows if r['family'] == family], records)
    summary['by_phase'] = {phase: percentiles(r['end_to_end_seconds'] for r in records if (r['step'] == 0) == cold)
                           for phase, cold in [('cold', True), ('followup', False)]}
    return summary


def aggregate(values):
    if isinstance(values[0], dict):
        return {key: (max(v[key] for v in values) if key == 'max' and values[0][key] is not None
                      else aggregate([v[key] for v in values])) for key in values[0]}
    if all(v is None for v in values):
        return None
    if any(v is None for v in values):
        raise ValueError('Inconsistent metric availability across paired replays')
    return statistics.median(values)
