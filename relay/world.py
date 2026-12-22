"""环境的时隙接口。服务按时隙初计算，移动在下一时隙生效。"""

from collections import deque

import numpy as np

from .qos import allocate, bonus, qos_planning, service
from .radio import links, network, quality


def actions(c):
    z = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [1, 1, 0],
            [1, -1, 0],
            [-1, 1, 0],
            [-1, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        float,
    )
    z[5:9] /= np.sqrt(2)
    return z * np.array([c["horizontal_mps"]] * 2 + [c["vertical_mps"]]) * c["dt"]


def safe_mask(x, moves, c):
    q = x[:, None] + moves
    mask = ((q >= c["lower"]) & (q <= c["upper"])).all(-1)
    d = x[:, None] - x
    dist = np.linalg.norm(d, axis=-1)
    np.fill_diagonal(dist, np.inf)
    if (dist < c["safe"] - 1e-7).any():
        raise ValueError("UAV 初始间距不足")
    # 双方各用一半裕量，保证直线同步运动全程的投影距离。
    proj = (d / dist[..., None]) @ moves.T
    return mask & (proj >= ((c["safe"] - dist) / 2 - 1e-7)[..., None]).all(1)


class World:
    def __init__(self, c, trace, *, online_kind=None, balance=False):
        self.balance = balance
        self.online_kind = online_kind
        self.qos_planning = qos_planning(c, online_kind)
        self.c = dict(c, ship_loss_db=trace.ship_loss_db)
        self.trace = trace
        self.demand = trace.demand_bps
        self.x = np.array(c["uav"], float)
        self.n = len(self.x)
        self.moves = actions(c)
        self.energy = trace.energy.copy()
        self.history = deque(maxlen=c["risk"]["window"])
        self.slot = 1
        distance = np.linalg.norm(self.x[:, None] - c["ships"], axis=-1).min(1)
        self.roles = np.empty(self.n, int)
        for i, g in enumerate(np.array_split(np.argsort(-distance, kind="stable"), 3)):
            self.roles[g] = 2 - i
        self.refresh()

    def refresh(self):
        i = self.slot - 1
        self.wave, self.boats, self.outage = (
            self.trace.wave[i],
            self.trace.boats[i],
            self.trace.outage[i],
        )
        c = self.c
        self.alive = (self.energy > c["critical"]) & ~self.trace.failed[i]
        self.margin = np.maximum(self.energy - c["critical"], 0) * self.alive
        avg = (
            np.mean(self.history, 0)
            if self.history
            else (c["hover_w"] + c["tx_uav"] * c["duty"]) * c["dt"]
        )
        self.life = self.margin / np.maximum(avg, 1e-9)
        self.net = network(
            self.x,
            self.boats,
            self.wave,
            c,
            self.alive,
            self.life,
            balance_demand=self.demand if self.balance else 0,
        )
        net = self.net
        self.shared = allocate(net.ship, net.air, net.owner, net.parent, net.rates, c)
        self.met, self.fill = service(self.shared, self.demand)
        self.urgency = np.exp(-self.life / c["risk"]["warn"]) * self.alive
        self.risk = self.net.impact * self.urgency
        base = c["dt"] * (c["hover_w"] + c["tx_uav"] * c["duty"] * (self.net.hops > 0))
        self.cost = base[:, None] + np.linalg.norm(self.moves, axis=-1) * c["joule_per_m"]
        self.mask = safe_mask(self.x, self.moves, c)
        if not self.mask[:, 0].all():
            raise ValueError("UAV 超出空域")
        self.mask[:, 1:] &= self.alive[:, None] & (self.cost[:, 1:] <= self.energy[:, None])
        if self.slot == c["slots"]:
            self.mask[:, 1:] = False

    def observation(self, baseline=False):
        c = self.c

        def norm(x):
            return (x - c["lower"]) / (np.array(c["upper"]) - c["lower"])

        def db(x):
            return np.log10(1 + x) / 5

        net = self.net
        shared = [
            norm(self.x),
            norm(self.boats),
            norm(np.array(c["ships"])),
            db(net.ship),
            db(net.air),
            net.rates / c["learning"]["ref_bps"],
            net.hops > 0,
        ]
        if not baseline:
            shared += [
                self.energy / c["capacity"],
                self.life / c["slots"],
                net.hops / self.n,
                net.impact,
                self.risk,
                [self.wave, self.slot / c["slots"]],
            ]
        summary = np.concatenate([np.ravel(v) for v in shared])
        if self.outage:
            summary[:] = 0
        local = [
            norm(self.x),
            db(net.ship),
            db(net.air),
            np.eye(3)[self.roles],
            np.full((self.n, 1), float(self.outage)),
        ]
        if not baseline:
            local.append((self.energy / c["capacity"])[:, None])
        return np.hstack([np.tile(summary, (self.n, 1)), *local]).astype("float32")

    def potential(self, baseline=False):
        l = self.c["learning"]
        contrib = np.stack([self.net.direct, self.net.relay], 1) / len(self.boats) / l["ref_bps"]
        weights = np.array(l["role"])[self.roles]
        value = (contrib * weights).sum(1)
        if baseline:
            return value
        return (
            value * self.margin / (self.c["capacity"] - self.c["critical"])
            - l["risk_weight"] * self.risk
        )

    def trials(self):
        """只预测当前海况和艇位置下的单机动作，不能查看未来轨迹。"""
        i, a = np.nonzero(self.mask)
        x = np.broadcast_to(self.x, (len(i), *self.x.shape)).copy()
        x[np.arange(len(i)), i] += self.moves[a]
        edges = links(x, self.boats, self.wave, self.c)
        live = np.tile(self.alive & (self.margin > self.cost[:, 0]), (len(i), 1))
        live[np.arange(len(i)), i] = self.margin[i] > self.cost[i, a]
        return i, a, edges, live

    def greedy(self):
        i, a, edges, alive = self.trials()
        cover, rate, eta = quality(edges, alive, self.c)
        k1, k2, k3 = self.c["weights"]
        scores = np.full(self.mask.shape, -np.inf)
        scores[i, a] = (
            cover + k1 * rate + k2 * eta - k3 * self.cost[i, a] / self.c["capacity"] / self.n
        )
        return scores.argmax(1)

    def labels(self, baseline=False):
        """单独生成连接恢复与备份监督，-1 表示不监督。"""
        c = self.c
        out = np.full((self.n, 2), -1)
        best = self.net.ship.max(1)
        lost = (self.roles == 0) & self.alive & (best < 10 ** (c["threshold_db"] / 10))
        backup = not baseline and self.risk.max() >= c["risk"]["critical"]
        if not (lost.any() or backup):
            return out
        if baseline:
            toward = np.asarray(c["ships"])[self.net.ship.argmax(1)] - self.x
            unit = self.moves / np.maximum(1, np.linalg.norm(self.moves, axis=1, keepdims=True))
            out[lost, 0] = np.where(self.mask, toward @ unit.T, -np.inf).argmax(1)[lost]
            return out
        i, a, edges, alive = self.trials()
        improvement = edges[0][np.arange(len(i)), i].max(-1)
        if backup:
            failed = self.risk.argmax()
            current = quality(edges, alive, c)[0]
            alive[:, failed] = False
            post = quality(edges, alive, c)[0]
        for u in np.flatnonzero(self.alive):
            group = np.flatnonzero(i == u)
            if lost[u]:
                idx = group[improvement[group].argmax()]
                if improvement[idx] > best[u]:
                    out[u, 0] = a[idx]
            elif backup and u != failed:
                valid = group[current[group] >= current[group[0]]]
                idx = max(valid, key=lambda j: (post[j], -self.cost[u, a[j]]))
                if post[idx] > post[group[0]]:
                    out[u, 1] = a[idx]
        return out

    def step(self, choice):
        if not self.mask[np.arange(self.n), choice].all():
            raise ValueError("非法移动")
        c = self.c
        used = np.minimum(self.energy, self.cost[np.arange(self.n), choice])
        reward = self.net.reward(c) - c["weights"][2] * used.mean() / c["capacity"]
        row = {
            "slot": self.slot,
            "wave_m": self.wave,
            "coverage": self.net.coverage,
            "eta": self.net.eta,
            "mbps": self.net.rates.mean() / 1e6,
            "demand_mbps": self.demand / 1e6,
            "ship_loss_db": self.trace.ship_loss_db,
            "shared_bps": self.shared,
            "shared_mbps": self.shared.mean() / 1e6,
            "qos_met": self.met,
            "qos_fill": self.fill,
            "qos_score": reward + bonus(self.met, self.fill, self.demand),
            "bottleneck_mbps": self.net.bottleneck.mean() / 1e6,
            "worst": self.net.removed[self.alive].min() if self.alive.any() else 0.0,
            "peak_risk": self.risk.max(),
            "urgency": self.urgency,
            "cost_j": used.sum(),
            "active_cost_j": used[self.alive].sum(),
            "objective": reward,
            "uav": self.x,
            "usv": self.boats,
            "energy_j": self.energy,
            "used_j": used,
            "hops": self.net.hops,
            "owner": self.net.owner,
            "parent": self.net.parent,
            "rates_bps": self.net.rates,
            "removed": self.net.removed,
            "risk": self.risk,
            "remaining_slots": self.life,
            "alive": self.alive,
            "actions": choice,
            "legal_actions": self.mask.sum(axis=1),
            "outage": self.outage,
        }
        self.x = self.x + self.moves[choice]
        self.energy = self.energy - used
        self.history.append(used)
        self.slot += 1
        if self.slot <= c["slots"]:
            self.refresh()
        return row
