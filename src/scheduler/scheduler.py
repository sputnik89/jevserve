"""Synchronous, non-preemptive scheduler with explicit dependency boundaries."""
import copy
from dataclasses import dataclass, asdict
import math
import time

from .history import HistoryStore
from .policy import TimingModel, POLICIES, choose_plan, select
from .types import Request, Offer, common_prefix


@dataclass(frozen=True)
class SchedulerConfig:
    policy: str = 'adaptive'
    memory_budget_bytes: int = 20 * 1024**3
    history_budget_bytes: int = 4 * 1024**3
    max_wait_seconds: float = 30.

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError('Unknown scheduling policy')
        if type(self.memory_budget_bytes) is not int or self.memory_budget_bytes <= 0:
            raise ValueError('Require a positive memory budget')
        if type(self.history_budget_bytes) is not int or not 0 <= self.history_budget_bytes <= self.memory_budget_bytes:
            raise ValueError('History budget must fit the total memory budget')
        if not math.isfinite(self.max_wait_seconds) or self.max_wait_seconds <= 0:
            raise ValueError('Maximum wait must be finite and positive')


class Scheduler:
    def __init__(self, backend, config=None, timing=None, clock=time.monotonic):
        self.backend = backend
        self.config = config or SchedulerConfig()
        self.timing = timing or TimingModel()
        self.clock = clock
        self.history = HistoryStore(self.config.history_budget_bytes)
        self.busy = False
        self.reset()

    @property
    def _adaptive_backend(self):
        return bool(getattr(self.backend, 'adaptive_plans', False))

    def reset(self):
        if self.busy:
            raise RuntimeError('Cannot reset a running request')
        self.backend.clear()
        self.history.clear()
        self.timing.reset()
        self.ready = {}
        self.seen = set()
        self.completed = {}
        self.closed = set()
        self.records = []
        self.admissions = []
        self.sequence = 0

    def submit(self, payload, trajectory, step, last, arrival=None, deadline=None):
        now = self.clock()
        arrival = now if arrival is None else arrival
        if not isinstance(trajectory, str) or not trajectory or type(step) is not int or type(last) is not bool:
            raise ValueError('Invalid trajectory descriptor')
        if not math.isfinite(arrival) or arrival > now:
            raise ValueError('Only arrived requests may enter the ready queue')
        if deadline is not None and (not math.isfinite(deadline) or deadline <= arrival):
            raise ValueError('An optional deadline must be finite and after arrival')
        if self.config.policy == 'edf' and deadline is None:
            raise ValueError('EDF requires deadlines')
        if self.busy:
            raise RuntimeError('This synchronous dispatcher admits requests between executions')
        if trajectory in self.closed or any(r.trajectory == trajectory for r in self.ready.values()):
            raise ValueError('Trajectory is closed or already has a ready request')
        previous = self.completed.get(trajectory)
        if step != (previous[0] + 1 if previous else 0):
            raise ValueError('Predecessor must complete successfully before admission')
        if payload['id'] in self.seen:
            raise ValueError('Duplicate request ID')
        # Gold and source labels never become scheduler inputs.
        clean = copy.deepcopy({'id': payload['id'], 'states': payload['states']})
        shape = self.backend.prepare(clean)
        request = Request(clean, trajectory, step, last, arrival, deadline, self.sequence, shape)
        self.ready[request.id] = request
        self.seen.add(request.id)
        self.admissions.append({'request_id': request.id, 'trajectory': trajectory, 'step': step,
                                'sequence': self.sequence, 'arrival': arrival, 'deadline': deadline,
                                'preparation_started': now, 'admitted_at': self.clock()})
        self.sequence += 1
        return request

    def _offer(self, request):
        existing = self.history.peek(request.trajectory)
        if existing and existing.request_id != self.completed[request.trajectory][1]:
            raise ValueError('History is not from the previous successful request of this trajectory')
        if self._adaptive_backend:
            planned = choose_plan(
                request.shape, request.trajectory, request.last, self.history,
                self.backend.workspace_bytes, self.backend.kv_bytes_per_token,
                self.config.memory_budget_bytes, self.config.history_budget_bytes,
                getattr(self.backend, 'microbatch', 1)
            )
            if planned is None:
                return None
            plan, workspace, victims, peak, reuse, ret_tokens, ret_bytes, pub_victims = planned
            predicted = self.timing.predict(request.shape, reuse, plan.strategy)
            return Offer(request, predicted, reuse, peak, victims, workspace,
                         plan, ret_tokens, ret_bytes, pub_victims)
        workspace = self.backend.workspace_bytes(request.shape)
        if type(workspace) is not int or workspace < 0:
            raise ValueError('Backend returned an invalid workspace estimate')
        preview = self.history.preview(request.trajectory, workspace, self.config.memory_budget_bytes)
        if preview is None:
            return None
        victims, peak = preview
        cached = None if request.trajectory in victims else existing
        reuse = common_prefix(request.shape.prefix, cached.tokens) if cached else 0
        ret_tokens, ret_bytes, pub_victims = 0, 0, ()
        meta = self.backend.metadata()
        kv_unit = meta.get('kv_bytes_per_token')
        cap = meta.get('cache_tokens_per_trajectory', 0)
        if not request.last and type(kv_unit) is int and kv_unit > 0 and type(cap) is int and cap > 0:
            cand_tokens = min(len(request.shape.prefix), cap)
            cand_bytes = cand_tokens * kv_unit
            pv, will_retain = self.history.preview_publish(request.trajectory, cand_bytes)
            if will_retain:
                ret_tokens, ret_bytes, pub_victims = cand_tokens, cand_bytes, pv
        return Offer(request, self.timing.predict(request.shape, reuse), reuse, peak, victims, workspace,
                     None, ret_tokens, ret_bytes, pub_victims)

    def dispatch(self):
        if self.busy:
            raise RuntimeError('Concurrent/reentrant dispatch is unsupported')
        if not self.ready:
            return None
        started = self.clock()
        adaptive_exec = self._adaptive_backend
        pool_tokens = self.backend.pool_allocated_tokens() if adaptive_exec else None
        offers = [o for r in self.ready.values() if (o := self._offer(r)) is not None]
        now = self.clock()
        if not offers:
            request = min(self.ready.values(), key=lambda r: (r.arrival, r.sequence))
            self.ready.pop(request.id)
            self.closed.add(request.trajectory)
            self.history.evict([request.trajectory])
            result = {'request_id': request.id, 'trajectory': request.trajectory, 'step': request.step,
                      'status': 'infeasible', 'reason': 'workspace-exceeds-memory-budget',
                      'arrival': request.arrival, 'finish': now, 'deadline': request.deadline,
                      'end_to_end_seconds': now - request.arrival}
            self.records.append(result)
            return result
        chosen, reason = select(offers, now, self.config.policy,
                                self.config.max_wait_seconds)
        offered_ids = {o.request.id for o in offers}
        request = chosen.request
        self.ready.pop(request.id)
        self.history.evict(chosen.evictions)
        snapshot = self.history.peek(request.trajectory)
        dispatched = self.clock()
        candidates = []
        for o in offers:
            entry = {'request_id': o.request.id, 'seconds': o.seconds, 'reuse': o.reuse,
                     'peak_bytes': o.peak_bytes, 'evictions': list(o.evictions),
                     'workspace_bytes': o.workspace_bytes,
                     'slack_seconds': (o.request.deadline - now - o.seconds
                                       if o.request.deadline is not None else None)}
            if adaptive_exec:
                entry.update(plan=o.plan.as_dict(), retained_tokens=o.retained_tokens,
                             retained_bytes=o.retained_bytes,
                             publication_evictions=list(o.publication_evictions))
            candidates.append(entry)
        record = {'request_id': request.id, 'trajectory': request.trajectory, 'step': request.step,
                  'arrival': request.arrival, 'deadline': request.deadline, 'dispatch': dispatched,
                  'selection_started': started, 'selection_time': now, 'sequence': request.sequence,
                  'queue_wait_seconds': dispatched - request.arrival,
                  'scheduling_overhead_seconds': dispatched - started, 'reason': reason,
                  'features': request.shape.features(), 'estimated_service_seconds': chosen.seconds,
                  'estimated_peak_bytes': chosen.peak_bytes, 'historical_match_tokens': chosen.reuse,
                  'estimated_workspace_bytes': chosen.workspace_bytes,
                  'historical_source_request': snapshot.request_id if chosen.reuse else None,
                  'dispatch_evictions': list(chosen.evictions),
                  'candidates': candidates,
                  'infeasible_ready_ids': [rid for rid in self.ready if rid not in offered_ids]}
        if adaptive_exec:
            record.update(plan=chosen.plan.as_dict(), pool_allocated_tokens=pool_tokens,
                          planned_retained_tokens=chosen.retained_tokens,
                          planned_retained_bytes=chosen.retained_bytes,
                          planned_publication_evictions=list(chosen.publication_evictions))
        self.busy = True
        try:
            if adaptive_exec:
                output = self.backend.execute(request.payload, snapshot if chosen.reuse else None, chosen.plan)
            else:
                output = self.backend.execute(request.payload, snapshot)
            decoded = self.backend.validate(request.payload, output.response)
            trace = output.trace
            if (trace['historical_reused_tokens'] != chosen.reuse or
                    trace['historical_source_request'] != record['historical_source_request']):
                raise ValueError('Actual forward history differs from dispatch provenance')
            if output.history.request_id != request.id:
                raise ValueError('Backend attempted to publish the wrong request')
            if adaptive_exec and chosen.plan.cache_tokens == 0:
                if output.history.tokens or output.history.nbytes != 0:
                    raise ValueError('Non-retaining plan unexpectedly produced retained history')
            elif tuple(request.shape.prefix[:len(output.history.tokens)]) != output.history.tokens:
                raise ValueError('Published KV does not describe the request common prefix')
            if request.last or not output.history.tokens:
                self.history.evict([request.trajectory])
                evictions, retained = [], False
                if request.last:
                    self.closed.add(request.trajectory)
            else:
                evictions, retained = self.history.publish(request.trajectory, output.history)
            self.completed[request.trajectory] = (request.step, request.id)
            record.update(status='completed', response=output.response, decoded=decoded,
                          execution=trace, publication_evictions=evictions, retained=retained,
                          pending_history_bytes=output.history.nbytes,
                          published_history_bytes=output.history.nbytes if retained else 0,
                          published_history_tokens=len(output.history.tokens) if retained else 0)
        except BaseException as exc:
            self.backend.clear()
            self.history.clear()
            self.closed.add(request.trajectory)
            if not isinstance(exc, Exception):
                raise
            record.update(status='failed', error=f'{type(exc).__name__}: {exc}',
                          all_history_cleared=True)
        finally:
            self.busy = False
        finished = self.clock()
        record.update(finish=finished, service_seconds=finished - dispatched,
                      end_to_end_seconds=finished - request.arrival,
                      deadline_met=(record['status'] == 'completed' and finished <= request.deadline
                                    if request.deadline is not None else None),
                      resident_history_bytes=self.history.nbytes)
        if record['status'] == 'completed':
            strategy = chosen.plan.strategy if adaptive_exec else None
            self.timing.observe(request.shape, chosen.reuse, record['service_seconds'], strategy)
        self.records.append(record)
        return record

    def metadata(self):
        return {'config': asdict(self.config), 'timing_model': self.timing.metadata(),
                'execution': self.backend.metadata(), 'eviction_policy': 'LRU; selected history evicted last',
                'sharing_scope': 'within_request_and_previous_completed_request_of_same_trajectory'}
