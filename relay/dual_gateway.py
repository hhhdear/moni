"""S11 单舰、无外部干扰时的双出口候选生成。只使用当前观测，不指定机号或坐标。"""

from itertools import combinations

import numpy as np

from .plans import eligible
from .qos import forecast
from .radio import links, snr


def placements(w, i, span):
    """沿最接近指挥舰的水平离散方向向前或向后，同时枚举合法高度。"""
    c = w.c
    toward = np.asarray(c["ships"][0])[:2] - w.x[i, :2]
    step = w.moves[1 + np.argmax(w.moves[1:9, :2] @ toward)]
    vertical = w.moves[9]
    levels = int(np.ceil((c["upper"][2] - c["lower"][2]) / vertical[2]))
    h, z = np.mgrid[-span : span + 1, -levels : levels + 1].reshape(2, -1)
    positions = w.x[i] + h[:, None] * step + z[:, None] * vertical
    steps = abs(h) + abs(z)
    valid = ((positions >= c["lower"]) & (positions <= c["upper"])).all(1)
    valid &= steps <= c["planner"]["horizon"]
    return positions[valid], steps[valid]


def chains(w, span, keep):
    """以当前距舰顺序构建无环候选链。每个末端位置只保留一条最省步数的前缀。"""
    c = w.c
    limit = 10 ** (c["threshold_db"] / 10)
    ship = np.asarray(c["ships"][0])
    ids = sorted(
        np.flatnonzero(eligible(w)), key=lambda i: np.linalg.norm(w.x[i] - ship)
    )
    grid = {i: placements(w, i, span) for i in ids}
    sources = set(w.net.owner)
    states, terminals = {}, {}
    horizon = c["planner"]["horizon"]
    for i in ids:
        x, steps = grid[i]
        direct = snr(x, ship, w.wave, c) * 10 ** (-c["ship_loss_db"] / 10) >= limit
        paths = {}
        if direct.any():
            paths[(i,)] = (np.where(direct, steps, horizon + 1), None)
        for j, prefixes in states.items():
            if not prefixes:
                continue
            y = grid[j][0]
            usable = snr(x[:, None], y[None], w.wave, c) >= limit
            if not usable.any():
                continue
            for prefix, (cost, _) in prefixes.items():
                rank = np.argsort(cost, kind="stable")
                # 按前缀成本升序，逐行选首个可连位置。全 False 的行另设无穷成本。
                via = rank[np.argmax(usable[:, rank], axis=1)]
                total = np.where(
                    usable[np.arange(len(x)), via], cost[via] + steps, horizon + 1
                )
                if (total <= horizon).any():
                    paths[prefix + (i,)] = (total, via)
        states[i] = paths
        if i not in sources:
            continue
        for path, (total, _) in paths.items():
            best = np.argsort(total, kind="stable")[:keep]
            best = best[total[best] <= horizon]
            pos = np.empty((len(best), len(path), 3))
            indices = best
            for k in reversed(range(len(path))):
                u = path[k]
                pos[:, k] = grid[u][0][indices]
                if k:
                    indices = states[u][path[: k + 1]][1][indices]
            terminals[path] = total[best], pos
    return terminals


def paired_layouts(w, terminals, budget):
    """优先让不同链对都有机会进入全网评估。链本身只用于提议，不能指定实际路由。"""
    pairs = []
    for a, b in combinations(terminals, 2):
        if not set(a).isdisjoint(b):
            continue
        total = terminals[a][0][:, None] + terminals[b][0]
        for i, j in zip(*np.nonzero(total <= w.c["planner"]["horizon"]), strict=True):
            pairs.append((i + j, total[i, j], a, b, i, j))
    seen = set()
    for _, cost, a, b, i, j in sorted(pairs):
        x = w.x.copy()
        x[list(a)] = terminals[a][1][i]
        x[list(b)] = terminals[b][1][j]
        key = x.tobytes()
        if key in seen:
            continue
        seen.add(key)
        yield x, int(cost), a, b
        if len(seen) >= budget:
            break


def propose(w, *, span=15, keep=8, budget=1024, return_pool=False):
    """默认返回前三个目标集。return_pool 仅放宽输出数量，保持全网评估预算不变。"""
    if w.n > 8 or len(w.c["ships"]) != 1 or w.c.get("cochannel") or not w.balance:
        raise ValueError("仅支持至多 8 机、单舰、无干扰且启用负载均衡的模型")
    if not (0 <= span <= 60 and 1 <= keep <= 16 and 1 <= budget <= 16384):
        raise ValueError("span 需在 0–60，keep 在 1–16，budget 在 1–16384")
    stats = {"chains": 0, "evaluated": 0, "all_met_endpoints": 0}
    mask = eligible(w)
    if (
        w.outage
        or w.demand <= 0
        or mask.sum() < 2
        or np.unique(w.net.owner[w.net.owner >= 0]).size < 2
    ):
        return [], stats
    ends = chains(w, span, keep)
    pool = list(paired_layouts(w, ends, budget))
    stats.update(chains=len(ends), evaluated=len(pool))
    if not pool:
        return [], stats
    positions = np.stack([item[0] for item in pool])
    costs = np.array([item[1] for item in pool])
    shape = positions.shape[:2]
    rates, shared, _ = forecast(
        links(positions, w.boats, w.wave, w.c),
        np.broadcast_to(mask, shape),
        np.broadcast_to(w.life, shape),
        w.c,
        balance_demand=w.demand,
    )
    met = (shared >= w.demand).sum(1)
    fill = np.minimum(1, shared / w.demand).mean(1)
    coverage = (rates > 0).sum(1)
    stats["all_met_endpoints"] = int((met == len(w.boats)).sum())
    order = np.lexsort((costs, -fill, -met, -coverage))
    plans = []
    for j in order:
        if coverage[j] < (w.net.owner >= 0).sum() or met[j] == 0:
            continue
        x, cost, a, b = pool[j]
        plans.append(
            {
                "name": f"path_{len(plans) + 1}",
                "xyz": x[mask].tolist(),
                "proposal_chains": [[int(i) + 1 for i in chain] for chain in (a, b)],
                "estimated_moves": cost,
                "static_met_boats": int(met[j]),
            }
        )
        if not return_pool and len(plans) >= w.c["planner"]["candidates"]:
            break
    return plans, stats
