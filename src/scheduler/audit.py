"""Offline replay audit against exact inputs and optional independent outputs."""
import math
import random
from .backend import adaptive_workspace_bytes, pages_for
from .history import HistoryStore
from .policy import ABLATIONS, TimingModel, choose_plan, select
from .scheduler import SchedulerConfig
from .types import History, Request, Offer, common_prefix


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(math.isfinite(actual) and math.isfinite(expected) and
            math.isclose(actual, expected, rel_tol=0., abs_tol=1e-8), message)


def optional_close(actual, expected, message):
    if expected is None:
        require(actual is None, message)
    else:
        require(actual is not None, message)
        close(actual, expected, message)


def audit_replay(rows, result, shapes, reference=None, validate=None):
    require(result['complete'] and not result['cancelled'], 'Incomplete replay is not accepted')
    inputs = {row['id']: row for row in rows}
    records = result['records']
    require(len(records) == len(inputs) and {r['request_id'] for r in records} == set(inputs), 'Request coverage mismatch')
    config = result['scheduler']['config']
    SchedulerConfig(**config)
    exec_meta = result['scheduler']['execution']
    adaptive_exec = exec_meta.get('strategy') == 'adaptive-execution'
    is_ablation = config['policy'] in ABLATIONS
    changed_winners = 0
    cap = exec_meta['cache_tokens_per_trajectory']
    require(type(cap) is int and cap > 0, 'Invalid fixed retention limit')
    if adaptive_exec:
        kv_unit = exec_meta.get('kv_bytes_per_token')
        page_size = exec_meta.get('page_size')
        model_bytes = exec_meta.get('model_bytes')
        workspace_reserve = exec_meta.get('workspace_reserve_bytes')
        fallback_microbatch = exec_meta.get('fallback_microbatch', 1)
        require(all(type(v) is int and v > 0 for v in (kv_unit, page_size, fallback_microbatch)),
                'Invalid adaptive backend token/page configuration')
        require(all(type(v) is int and v >= 0 for v in (model_bytes, workspace_reserve)),
                'Invalid adaptive backend memory configuration')
    model = result['scheduler']['timing_model']
    timing = TimingModel(model['seconds_per_unit'], model['fixed_seconds'], model['alpha'])
    arrivals = result['arrival_model']
    require(arrivals['kind'] == 'controlled_closed_loop_real_payloads', 'Unknown arrival model')
    slo = arrivals['slo_seconds']
    require(slo is None or (math.isfinite(slo) and slo > 0), 'Invalid SLO')
    require(config['policy'] != 'edf' or slo is not None, 'EDF requires an explicit SLO')
    require(all(math.isfinite(arrivals[k]) and arrivals[k] >= 0 for k in
                ('successor_think_seconds', 'trajectory_arrival_interval_seconds')), 'Invalid arrival timing')
    chains = {}
    for row in rows:
        chain = chains.setdefault(row['metadata']['episode_id'], [])
        require(row['metadata']['step'] == len(chain), 'Invalid input trajectory steps')
        chain.append(row)
    require(all(r['metadata']['episode_steps'] == len(chain) for chain in chains.values() for r in chain),
            'Truncated input trajectory')
    by_id = {r['request_id']: r for r in records}
    admissions = result['admissions']
    require(len(admissions) == len(inputs) and {a['request_id'] for a in admissions} == set(inputs), 'Admission coverage mismatch')
    requests = {}
    order = list(chains)
    seed = arrivals.get('trajectory_seed')
    require(seed is None or type(seed) is int, 'Invalid trajectory seed')
    if seed is not None:
        random.Random(seed).shuffle(order)
    if 'trajectory_order' in arrivals:
        require(arrivals['trajectory_order'] == order, 'Trajectory order differs from seed')
    limit = arrivals.get('active_sessions')
    require(limit is None or (type(limit) is int and limit > 0), 'Invalid active session limit')
    initial = min(limit or len(order), len(order))
    events = [(result['started'] + i * arrivals['trajectory_arrival_interval_seconds'], i, chains[tid][0]['id'])
              for i, tid in enumerate(order[:initial])]
    waiting = iter(order[initial:])
    event_sequence = initial
    for executed in records:
        chain = chains[executed['trajectory']]
        step = executed['step']
        if step + 1 < len(chain):
            release = executed['finish'] + arrivals['successor_think_seconds']
            events.append((release, event_sequence, chain[step + 1]['id']))
            event_sequence += 1
        else:
            replacement = next(waiting, None)
            if replacement is not None:
                release = executed['finish'] + arrivals['trajectory_arrival_interval_seconds']
                events.append((release, event_sequence, chains[replacement][0]['id']))
                event_sequence += 1
    expected_releases = {rid: release for release, _, rid in events}
    require([rid for _, _, rid in sorted(events)] == [a['request_id'] for a in admissions],
            'Admission order violates trajectory release/replenishment rules')
    for sequence, admission in enumerate(admissions):
        rid = admission['request_id']
        row = inputs[rid]
        tid, step = row['metadata']['episode_id'], row['metadata']['step']
        require(admission['sequence'] == sequence and admission['trajectory'] == tid and admission['step'] == step,
                'Admission identity mismatch')
        expected_arrival = expected_releases[rid]
        close(admission['arrival'], expected_arrival, 'Request released at wrong time')
        optional_close(admission['deadline'], expected_arrival + slo if slo is not None else None, 'Deadline differs from SLO')
        require(admission['arrival'] <= admission['preparation_started'] <= admission['admitted_at'], 'Future request prepared early')
        require(admission['admitted_at'] <= by_id[rid]['selection_started'], 'Dispatch before admission')
        if sequence:
            require(admissions[sequence - 1]['admitted_at'] <= admission['preparation_started'], 'Admissions overlap')
        for executed in records:
            require(admission['admitted_at'] <= executed['dispatch'] or
                    admission['preparation_started'] >= executed['finish'], 'Admission overlaps synchronous execution')
        requests[rid] = Request(row, tid, step, step == len(chains[tid]) - 1,
                                admission['arrival'], admission['deadline'], sequence, shapes[rid])
    store = HistoryStore(config['history_budget_bytes'])
    completed = {}
    finished_ids = set()
    maximum_error, disagreements = 0., 0
    last_finish = result['started']
    expected_pool_tokens = 0
    for record in records:
        rid, tid, step = record['request_id'], record['trajectory'], record['step']
        row, shape = inputs[rid], shapes[rid]
        require(record['status'] == 'completed', 'Failed request is not accepted')
        require(tid == row['metadata']['episode_id'] and step == row['metadata']['step'], 'Trajectory identity mismatch')
        previous = completed.get(tid)
        require(step == (previous[0] + 1 if previous else 0), 'Predecessor did not complete first')
        require(last_finish <= record['selection_started'] <= record['selection_time'] <= record['dispatch'] <= record['finish'], 'Execution overlap or invalid timestamps')
        require(record['arrival'] <= record['selection_started'], 'Scheduled a future request')
        close(record['arrival'], requests[rid].arrival, 'Dispatch arrival differs from admission')
        optional_close(record['deadline'], requests[rid].deadline, 'Dispatch deadline differs from admission')
        require(record['sequence'] == requests[rid].sequence, 'Dispatch admission sequence differs')
        if previous:
            expected = previous[2] + result['arrival_model']['successor_think_seconds']
            close(record['arrival'], expected, 'Dependent request released before predecessor/think time')
        ready_ids = {a['request_id'] for a in admissions if a['admitted_at'] <= record['selection_started']} - finished_ids
        offers = record['candidates']
        require(not record['infeasible_ready_ids'], 'Completed replay contains an infeasible ready request')
        require(len(offers) == len(ready_ids) and {o['request_id'] for o in offers} == ready_ids,
                'Ready queue omitted or invented a candidate')
        if adaptive_exec:
            require(record.get('pool_allocated_tokens') == expected_pool_tokens,
                    'Paged pool high-water mark differs from execution history')
            workspace_fn = lambda sh, pl, pt=expected_pool_tokens: adaptive_workspace_bytes(
                sh, pl, page_size, pt, model_bytes, kv_unit, workspace_reserve)
        reconstructed = []
        for offer in offers:
            candidate = requests[offer['request_id']]
            if adaptive_exec:
                planned = choose_plan(candidate.shape, candidate.trajectory, candidate.last, store,
                                      workspace_fn, kv_unit, config['memory_budget_bytes'],
                                      config['history_budget_bytes'], fallback_microbatch)
                require(planned is not None, 'Selected infeasible candidate')
                plan, workspace, victims, peak, match, ret_tokens, ret_bytes, pub_victims = planned
                require(offer.get('plan') == plan.as_dict(), 'Candidate execution plan differs from policy')
                require(offer['workspace_bytes'] == workspace, 'Candidate workspace estimate differs')
                require(list(victims) == offer['evictions'] and peak == offer['peak_bytes'], 'Dispatch LRU/peak estimate differs')
                require(offer['reuse'] == match, 'Candidate history estimate differs')
                require(offer.get('retained_tokens') == ret_tokens and offer.get('retained_bytes') == ret_bytes,
                        'Candidate retention estimate differs')
                require(offer.get('publication_evictions') == list(pub_victims),
                        'Candidate publication-eviction preview differs')
                predicted = timing.predict(candidate.shape, match, plan.strategy)
                close(offer['seconds'], predicted, 'Timing estimate differs from causal feedback')
                optional_close(offer['slack_seconds'], candidate.deadline - record['selection_time'] - predicted
                               if candidate.deadline is not None else None, 'Candidate slack differs')
                reconstructed.append(Offer(candidate, predicted, match, peak, victims, workspace,
                                           plan, ret_tokens, ret_bytes, pub_victims))
            else:
                workspace = offer['workspace_bytes']
                require(type(workspace) is int and workspace >= 0, 'Invalid workspace estimate')
                preview = store.preview(candidate.trajectory, workspace, config['memory_budget_bytes'])
                require(preview is not None, 'Selected infeasible candidate')
                victims, peak = preview
                require(list(victims) == offer['evictions'] and peak == offer['peak_bytes'], 'Dispatch LRU/peak estimate differs')
                history = None if candidate.trajectory in victims else store.peek(candidate.trajectory)
                match = common_prefix(candidate.shape.prefix, history.tokens) if history else 0
                require(offer['reuse'] == match, 'Candidate history estimate differs')
                predicted = timing.predict(candidate.shape, match)
                close(offer['seconds'], predicted, 'Timing estimate differs from causal feedback')
                optional_close(offer['slack_seconds'], candidate.deadline - record['selection_time'] - predicted
                               if candidate.deadline is not None else None, 'Candidate slack differs')
                ret_tokens, ret_bytes, pub_victims = 0, 0, ()
                fixed_kv_unit = exec_meta.get('kv_bytes_per_token')
                if not candidate.last and type(fixed_kv_unit) is int and fixed_kv_unit > 0:
                    cand_tokens = min(len(candidate.shape.prefix), cap)
                    cand_bytes = cand_tokens * fixed_kv_unit
                    pv, will_retain = store.preview_publish(candidate.trajectory, cand_bytes)
                    if will_retain:
                        ret_tokens, ret_bytes, pub_victims = cand_tokens, cand_bytes, pv
                reconstructed.append(Offer(candidate, predicted, match, peak, victims, workspace,
                                           None, ret_tokens, ret_bytes, pub_victims))
        chosen, reason = select(reconstructed, record['selection_time'], config['policy'],
                                config['max_wait_seconds'])
        if is_ablation:
            full, _ = select(reconstructed, record['selection_time'], 'prefix-adaptive', config['max_wait_seconds'])
            changed_winners += full.request.id != chosen.request.id
        require(chosen.request.id == rid and reason == record['reason'], 'Dispatch violates recorded scheduling policy')
        require(chosen.peak_bytes == record['estimated_peak_bytes'] and
                chosen.workspace_bytes == record['estimated_workspace_bytes'] and
                list(chosen.evictions) == record['dispatch_evictions'], 'Selected offer differs from executed dispatch')
        if adaptive_exec:
            require(record.get('plan') == chosen.plan.as_dict() and
                    record.get('planned_retained_tokens') == chosen.retained_tokens and
                    record.get('planned_retained_bytes') == chosen.retained_bytes and
                    record.get('planned_publication_evictions') == list(chosen.publication_evictions),
                    'Selected adaptive plan metadata differs from offer')
        close(record['estimated_service_seconds'], chosen.seconds, 'Selected service estimate differs')
        for victim in record['dispatch_evictions']:
            require(victim in store.entries, 'Evicted nonexistent history')
        store.evict(record['dispatch_evictions'])
        cached = store.peek(tid)
        prefix, k, suffix = len(shape.prefix), len(shape.suffix_lengths), sum(shape.suffix_lengths)
        trace = record['execution']
        require(record['features'] == shape.features(), 'Input shape differs from saved features')
        require(trace['request_id'] == rid, 'Execution trace request ID mismatch')
        require(trace['prefix_tokens'] == prefix and trace['candidate_paths'] == k, 'Candidate/trunk shape mismatch')
        require(trace['path_tokens'] == k * prefix + suffix, 'Path token mismatch')
        require(not cached or previous[1] == cached.request_id, 'History is not from previous successful request')
        is_last = step == row['metadata']['episode_steps'] - 1
        if adaptive_exec:
            chosen_strategy = chosen.plan.strategy
            require(trace['strategy'] == chosen_strategy, 'Execution strategy differs from selected plan')
            if chosen_strategy in ('full-path-batching', 'full-path-microbatching'):
                reuse = 0
                source = None
                require(record['historical_match_tokens'] == trace['historical_reused_tokens'] == 0,
                        'Independent execution unexpectedly reused history')
                require(record['historical_source_request'] is None and trace['historical_source_request'] is None,
                        'Independent execution recorded a history source')
                require(trace['within_request_tokens_avoided'] == 0,
                        'Independent execution reported within-request sharing')
                require(trace['computed_tokens'] == k * prefix + suffix, 'Computed token mismatch')
                if 'padded_forward_tokens' in trace:
                    if chosen_strategy == 'full-path-batching':
                        expected_padded = k * (prefix + max(shape.suffix_lengths))
                    else:
                        mb = chosen.plan.microbatch
                        expected_padded = sum(
                            len(shape.suffix_lengths[s:s + mb]) * (prefix + max(shape.suffix_lengths[s:s + mb]))
                            for s in range(0, k, mb)
                        )
                    require(trace['padded_forward_tokens'] == expected_padded, 'Padded token mismatch')
                expected_pending_tokens = 0
                require(trace['retained_tokens'] == 0 and record['pending_history_bytes'] == 0,
                        'Independent execution produced retained history')
            else:
                req_pages = pages_for(prefix, page_size) + sum(pages_for(n, page_size) for n in shape.suffix_lengths)
                expected_pool_tokens = max(expected_pool_tokens, req_pages * page_size)
                reuse = common_prefix(shape.prefix, cached.tokens) if cached else 0
                source = cached.request_id if reuse else None
                require(record['historical_match_tokens'] == trace['historical_reused_tokens'] == reuse,
                        'Historical token match differs from exact inputs')
                require(record['historical_source_request'] == trace['historical_source_request'] == source,
                        'Cross-trajectory or stale history source')
                require(trace['within_request_tokens_avoided'] == (k - 1) * prefix, 'Candidate suffix sharing detected')
                require(trace['computed_tokens'] == prefix - reuse + suffix, 'Computed token mismatch')
                if 'padded_forward_tokens' in trace:
                    require(trace['padded_forward_tokens'] == prefix - reuse + k * max(shape.suffix_lengths),
                            'Padded token mismatch')
                plan_cap = chosen.plan.cache_tokens if chosen_strategy == 'within-and-cross-request-sharing' else 0
                expected_pending_tokens = min(plan_cap, prefix) if plan_cap else 0
                require(trace['retained_tokens'] == expected_pending_tokens, 'Backend retention changed')
                size = record['pending_history_bytes']
                require(type(size) is int and size == expected_pending_tokens * kv_unit,
                        'Physical history size mismatch')
            size = record['pending_history_bytes']
            if is_last or expected_pending_tokens == 0:
                store.evict([tid])
                evictions, retained = [], False
            else:
                evictions, retained = store.publish(tid, History(rid, shape.prefix[:expected_pending_tokens], None, size))
            require(evictions == list(chosen.publication_evictions),
                    'Publication eviction preview differs from actual LRU eviction')
            require(record['publication_evictions'] == evictions and record['retained'] == retained,
                    'Fixed LRU publication differs')
            require(record['resident_history_bytes'] == store.nbytes, 'Retained memory accounting differs')
            require(record['published_history_bytes'] == (size if retained else 0), 'Publication byte count differs')
            require(record['published_history_tokens'] == (expected_pending_tokens if retained else 0),
                    'Publication token count differs')
        else:
            reuse = common_prefix(shape.prefix, cached.tokens) if cached else 0
            source = cached.request_id if reuse else None
            require(trace['strategy'] == 'within-and-cross-request-sharing', 'Execution strategy changed')
            require(record['historical_match_tokens'] == trace['historical_reused_tokens'] == reuse,
                    'Historical token match differs from exact inputs')
            require(record['historical_source_request'] == trace['historical_source_request'] == source,
                    'Cross-trajectory or stale history source')
            require(trace['within_request_tokens_avoided'] == (k - 1) * prefix, 'Candidate suffix sharing detected')
            require(trace['computed_tokens'] == prefix - reuse + suffix, 'Computed token mismatch')
            if 'padded_forward_tokens' in trace:
                require(trace['padded_forward_tokens'] == prefix - reuse + k * max(shape.suffix_lengths),
                        'Padded token mismatch')
            require(trace['retained_tokens'] == min(cap, prefix), 'Backend retention changed')
            size = record['pending_history_bytes']
            require(type(size) is int and size >= 0, 'Invalid pending history size')
            fixed_kv_unit = exec_meta.get('kv_bytes_per_token')
            if fixed_kv_unit is not None:
                require(size == min(cap, prefix) * fixed_kv_unit, 'Physical history size mismatch')
            if is_last:
                store.evict([tid])
                evictions, retained = [], False
            else:
                evictions, retained = store.publish(tid, History(rid, shape.prefix[:cap], None, size))
            require(record['publication_evictions'] == evictions and record['retained'] == retained,
                    'Fixed LRU publication differs')
            require(record['resident_history_bytes'] == store.nbytes, 'Retained memory accounting differs')
            require(record['published_history_bytes'] == (record['pending_history_bytes'] if retained else 0),
                    'Publication byte count differs')
            require(record['published_history_tokens'] == (min(cap, prefix) if retained else 0),
                    'Publication token count differs')
        for field, value in [('queue_wait_seconds', record['dispatch'] - record['arrival']),
                             ('service_seconds', record['finish'] - record['dispatch']),
                             ('end_to_end_seconds', record['finish'] - record['arrival']),
                             ('scheduling_overhead_seconds', record['dispatch'] - record['selection_started'])]:
            close(record[field], value, 'Latency accounting differs')
        require(record['deadline_met'] is (record['finish'] <= record['deadline'] if slo is not None else None), 'Deadline result differs')
        if validate:
            require(validate(row, record['response']) == record['decoded'], 'Decoded response mismatch')
        if reference is not None:
            target = reference[rid]
            disagreements += record['decoded'] != target['decoded']
            require(record['response'].keys() == target['response'].keys(), 'Reference state mismatch')
            for sid, questions in target['response'].items():
                require(record['response'][sid].keys() == questions.keys(), 'Reference question mismatch')
                for qid, probabilities in questions.items():
                    actual = record['response'][sid][qid]
                    require(actual.keys() == probabilities.keys(), 'Reference candidate mismatch')
                    for cid, value in probabilities.items():
                        require(math.isfinite(actual[cid]) and math.isfinite(value), 'Nonfinite probability')
                        maximum_error = max(maximum_error, abs(actual[cid] - value))
        completed[tid] = (step, rid, record['finish'])
        finished_ids.add(rid)
        timing.observe(shape, reuse, record['service_seconds'],
                       chosen.plan.strategy if adaptive_exec else None)
        last_finish = record['finish']
    require(store.nbytes == 0, 'Finished trajectories leaked history')
    elapsed = result['elapsed_seconds']
    require(elapsed > 0 and result['started'] + elapsed >= last_finish, 'Invalid replay duration')
    require(timing.metadata() == model, 'Final timing feedback differs')
    metrics = result['metrics']
    close(metrics['elapsed_seconds'], elapsed, 'Replay duration mismatch')
    close(metrics['throughput_rps'], len(records) / elapsed, 'Throughput mismatch')
    on_time = sum(r['deadline_met'] for r in records) if slo is not None else None
    optional_close(metrics['goodput_rps'], on_time / elapsed if slo is not None else None, 'Goodput mismatch')
    for key, expected in {'offered_requests': len(rows), 'attempted_requests': len(records),
                          'completed_requests': len(records), 'failed_requests': 0, 'infeasible_requests': 0,
                          'cancelled_requests': 0, 'deadline_misses': len(rows) - on_time if slo is not None else None,
                          'slo_unsatisfied_requests': len(rows) - on_time if slo is not None else None}.items():
        require(metrics[key] == expected, 'Request/ deadline count mismatch: ' + key)
    close(metrics['scheduling_overhead_seconds'], sum(r['scheduling_overhead_seconds'] for r in records), 'Scheduling overhead mismatch')
    for name, field in [('latency', 'end_to_end_seconds'), ('queue_wait', 'queue_wait_seconds')]:
        values = sorted(r[field] for r in records)
        for percentile in (50, 95, 99):
            expected = values[max(0, math.ceil(len(values) * percentile / 100) - 1)]
            close(metrics[f'{name}_p{percentile}_seconds'], expected, 'Latency percentile mismatch')
        close(metrics[f'{name}_max_seconds'], max(values), 'Maximum latency mismatch')
    require(maximum_error <= 1e-5 and disagreements == 0, 'Independent-reference equivalence failed')
    ablation_counts = {'dispatches_changed_vs_full_policy': changed_winners} if is_ablation else {}
    return {**ablation_counts, 'status': 'accepted' if reference is not None else 'provenance_only',
            'requests_audited': len(records), 'max_probability_error': maximum_error if reference is not None else None,
            'decoded_disagreements': disagreements if reference is not None else None}
