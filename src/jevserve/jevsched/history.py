"""Fixed LRU retention; scoring is read-only and never changes recency."""
from collections import OrderedDict


class HistoryStore:
    def __init__(self, budget_bytes):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError('History budget must be a nonnegative integer')
        self.budget = budget_bytes
        self.entries = OrderedDict()

    @property
    def nbytes(self):
        return sum(h.nbytes for h in self.entries.values())

    def peek(self, trajectory):
        return self.entries.get(trajectory)

    def preview(self, trajectory, workspace_bytes, total_budget):
        """Protect selected history if possible; evict its entry last if needed.

        workspace_bytes includes model, pool, new KV and transient workspace, but
        excludes ALL old retained history. No allocations or mutations occur here.
        """
        if workspace_bytes > total_budget:
            return None
        resident, victims = self.nbytes, []
        order = [t for t in self.entries if t != trajectory]
        if trajectory in self.entries:
            order.append(trajectory)
        for t in order:
            if workspace_bytes + resident <= total_budget:
                break
            resident -= self.entries[t].nbytes
            victims.append(t)
        return tuple(victims), workspace_bytes + resident

    def evict(self, trajectories):
        for trajectory in trajectories:
            self.entries.pop(trajectory, None)

    def publish(self, trajectory, history):
        if type(history.nbytes) is not int or history.nbytes < 0 or not history.tokens or not history.request_id:
            raise ValueError('Invalid history entry')
        self.evict([trajectory])
        if history.nbytes > self.budget:
            return [], False
        victims = []
        while self.nbytes + history.nbytes > self.budget:
            victim, _ = self.entries.popitem(last=False)
            victims.append(victim)
        self.entries[trajectory] = history
        return victims, True

    def clear(self):
        self.entries.clear()
