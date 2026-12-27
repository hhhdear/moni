"""断连后的本地机动搜索，正常服务时仍调用 A6。"""

from collections import deque

import numpy as np

from .lookahead import Planner
from .qos import forecast, service
from .radio import links, quality
from .world import safe_mask


def reconnect(w):
    """全艇失联时搜索单架飞机的直线机动。冻结当前海况和艇位，沿途校验动作。"""
    c = w.c
    h = min(c["planner"]["horizon"], c["slots"] - w.slot)
    if h <= 0 or w.outage or w.net.coverage > 0:
        return []
    u, a = np.nonzero(w.mask[:, 1:])
    if not len(u):
        return []
    u, a = np.repeat(u, h), np.repeat(a + 1, h)
    steps = np.tile(np.arange(1, h + 1), len(u) // h)
    pos = w.x[u] + steps[:, None] * w.moves[a]
    step_cost = c["dt"] * (c["hover_w"] + c["duty"] * c["tx_uav"])
    move_cost = np.linalg.norm(w.moves[a], axis=1) * c["joule_per_m"]
    keep = ((pos >= c["lower"]) & (pos <= c["upper"])).all(1)
    keep &= w.margin[u] > steps * (step_cost + move_cost)
    if not keep.any():
        return []
    u, a, steps, pos, move_cost = (v[keep] for v in (u, a, steps, pos, move_cost))
    i = np.arange(len(u))
    x = np.broadcast_to(w.x, (len(i), *w.x.shape)).copy()
    x[i, u] = pos
    margin = w.margin - steps[:, None] * step_cost
    margin[i, u] -= steps * move_cost
    alive = margin > 0
    edges = links(x, w.boats, w.wave, c)
    cov = quality(edges, alive, c)[0]
    if not cov.any():
        return []
    # 先最大化可恢复的覆盖，再最小化恢复步数，同等条件下比较共享吞吐。
    for level in sorted(set(cov[cov > 0]), reverse=True):
        for n in np.unique(steps[cov == level]):
            ids = np.flatnonzero((cov == level) & (steps == n))
            _, shared, _ = forecast(
                tuple(e[ids] for e in edges),
                alive[ids],
                margin[ids] / step_cost,
                c,
                balance_demand=w.demand,
            )
            met, fill = service(shared, w.demand)
            for j in ids[np.lexsort((move_cost[ids], -fill, -met))]:
                loc = w.x.copy()
                cmd = np.zeros(w.n, dtype=int)
                cmd[u[j]] = a[j]
                for _ in range(int(n)):
                    if not safe_mask(loc, w.moves, c)[u[j], a[j]]:
                        break
                    loc[u[j]] += w.moves[a[j]]
                else:
                    return [cmd.copy() for _ in range(int(n))]
    return []


class ReconnectA6:
    def __init__(self, agent):
        self.base = Planner.for_executor(agent, "A6")
        self.pending = deque()
        self.last = None
        self.retry = 0

    def act(self, w):
        state = (w.wave, tuple(w.alive), w.outage)
        if self.last != state or w.net.coverage > 0:
            self.pending.clear()
            self.retry = w.slot
        self.last = state
        if (
            w.net.coverage == 0
            and not w.outage
            and not self.pending
            and w.slot >= self.retry
        ):
            self.pending.extend(reconnect(w))
            self.retry = w.slot + w.c["planner"]["window"]
            if self.pending:
                self.base = Planner.for_executor(self.base.agent, "A6")
        if self.pending:
            a = self.pending.popleft()
            if w.mask[np.arange(w.n), a].all():
                return a, {"reconnect": True}
            self.pending.clear()
        return self.base.act(w)
