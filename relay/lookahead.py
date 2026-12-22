"""冻结 CFPPO 的执行期束搜索。预测仅使用决策时的艇位、海况与可用机。"""

from copy import copy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from .cfppo import guided_distribution
from .handover import backup
from .qos import candidates
from .routing import diagnostics


def frozen_world(w):
    """复制可变历史，切断未来轨迹。World.step 仍负责真实电量、失效和安全约束。"""
    u = copy(w)
    u.history = w.history.copy()

    def repeat(x):
        return np.broadcast_to(x, (w.c["slots"], *np.shape(x)))

    u.trace = SimpleNamespace(
        boats=repeat(w.boats),
        wave=repeat(w.wave),
        failed=repeat(~w.alive),
        outage=repeat(w.outage),
        ship_loss_db=w.c["ship_loss_db"],
    )
    return u


@dataclass
class Choice:
    action: np.ndarray
    value: float
    prior: float
    exits: int
    coverage: float
    met: float


@torch.no_grad()
def choices(w, agent, weight):
    acts, (values, loss, hops) = candidates(w, detail=True)
    score = values.sum(1) - weight * loss
    if agent is None:
        prior = score
    else:
        delta = torch.as_tensor(values - values[0], dtype=torch.float32)
        prior = agent.actor(torch.asinh(1000 * delta)).flatten().numpy() - weight * loss
    exits = (hops == 1).sum(1)
    return [
        Choice(a, float(v), float(p), int(e), s[0], s[4] * 2 if w.demand else s[0])
        for a, v, p, e, s in zip(acts, score, prior, exits, values, strict=True)
    ]


@dataclass
class Path:
    world: object
    moves: tuple = ()
    value: float = 0
    prior: float = 0


def beam_search(w, agent, depth, width, weight, first):
    """累计未来服务分。每层保留原策略分支和可增加连舰出口的分支。"""
    gamma = w.c["learning"]["gamma"]
    beam = [Path(frozen_world(w))]
    count = 0
    for level in range(depth):
        children = []
        for node in beam:
            opts = first if not level else choices(node.world, agent, weight)
            count += len(opts)
            base = max(opts, key=lambda o: o.prior)
            for option in opts:
                value = node.value + gamma**level * option.value
                # 累积相对最优动作的 logit 差，原策略轨迹保持为零。
                prior = node.prior + option.prior - base.prior
                children.append((node, option, value, prior))
        best = max(children, key=lambda x: (x[2], x[3]))
        if level == depth - 1:
            node, option, value, _ = best
            return node.moves + (option.action,), count, value

        policy = max(children, key=lambda x: x[3])
        spare = max(children, key=lambda x: (x[1].coverage, x[1].exits, x[1].met, x[3], x[2]))
        # 对单一出口，为接近舰的候选保留垂直/水平试探分支。
        frontier = [best, policy, spare]
        direct = w.net.hops == 1
        if direct.sum() == 1 and w.demand and w.met < 1:
            dist = np.linalg.norm(w.x[:, None] - w.c["ships"], axis=-1).min(1)
            near = np.where(w.alive & ~direct, dist, np.inf).argmin()
            for a in (9, 10):
                probes = [r for r in children if r[1].action[near] == a]
                if probes:
                    frontier.append(max(probes, key=lambda x: (x[1].coverage, x[1].exits, x[2])))
        frontier.extend(sorted(children, key=lambda x: (x[3], x[2]), reverse=True))
        beam = []
        seen = set()
        for node, opt, val, prior in frontier:
            position = node.world.x + node.world.moves[opt.action]
            key = position.tobytes()
            if key in seen:
                continue
            seen.add(key)
            u = frozen_world(node.world)
            u.step(opt.action)
            beam.append(Path(u, node.moves + (opt.action,), val, prior))
            if len(beam) == width:
                break
    raise ValueError("前瞻步数必须为正")


class Planner:
    """每条轨迹独立。当前控制链路中断、海况切换、节点退出时取消未执行的路径。"""

    def __init__(self, agent, depth, width, weight, interval, *, proactive=False):
        self.proactive = proactive
        self.next_backup = 1
        self.moving_backup = False
        if min(depth, width, interval) < 1 or not np.isfinite(weight) or weight < 0:
            raise ValueError("前瞻步数、束宽和间隔必须为正，过载权重须非负有限")
        self.agent = agent
        self.depth, self.width, self.weight, self.interval = depth, width, weight, interval
        self.pending = []
        self.last = None
        self.retry = 1

    @classmethod
    def for_executor(cls, agent, executor):
        depth = 1 if executor in ("A3", "A6-H1") else 3
        return cls(agent, depth, 6, 0.5, 10, proactive=executor in ("A6", "A6-H1"))

    def act(self, w, guide=None, mix=0):
        diag = diagnostics(w.net, w.demand, w.c)
        diag.update(
            search_nodes=0,
            planned_steps=0,
            predicted_return=None,
            queued=False,
            backup_nodes=0,
            backup_move=False,
        )
        state = (w.wave, tuple(w.alive), w.outage)
        if state != self.last:
            self.pending.clear()
            self.retry = w.slot
            self.next_backup = w.slot
        self.last = state
        if w.outage or w.slot == w.c["slots"]:
            return np.zeros(w.n, int), diag
        if self.pending:
            a = self.pending.pop(0)
            if w.mask[np.arange(w.n), a].all():
                diag["queued"] = True
                diag["backup_move"] = self.moving_backup
                return a, diag
            self.pending.clear()
            self.retry = w.slot

        self.moving_backup = False
        if self.proactive and w.slot >= self.next_backup:
            moves, diag["backup_nodes"] = backup(w)
            if diag["backup_nodes"]:
                self.next_backup = w.slot + self.interval
            if moves:
                self.pending = moves[1:]
                self.moving_backup = True
                diag.update(backup_move=True, planned_steps=len(moves))
                return moves[0], diag

        first = choices(w, self.agent, self.weight)
        action = max(first, key=lambda o: o.prior).action
        depth = min(self.depth, w.c["slots"] - w.slot)
        if (
            depth > 1
            and w.slot >= self.retry
            and (w.met < 1 or w.risk.max() >= w.c["risk"]["critical"])
        ):
            seq, count, ret = beam_search(w, self.agent, depth, self.width, self.weight, first)
            diag.update(search_nodes=count, planned_steps=depth, predicted_return=ret)
            self.pending = list(seq[1:])
            self.retry = w.slot + self.interval
            action = seq[0]
        elif mix and guide is not None:
            # 只在未执行受约束的多步路径时接受指导。一次只移动一架机。
            base = torch.distributions.Categorical(
                logits=torch.tensor([o.prior for o in first], dtype=torch.float64)
            )
            actions = np.stack([o.action for o in first])
            guided = guided_distribution(base, actions, guide, mix)
            chosen = actions[int(guided.probs.argmax())]
            diag["guide_changed_top"] = not np.array_equal(chosen, action)
            action = chosen
        return action, diag
