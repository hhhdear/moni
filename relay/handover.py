"""慢时标备份选址。只利用当前可测网络、移动约束和剩余寿命。"""

import numpy as np

from .radio import links, quality
from .world import safe_mask


def backup(w):
    """尝试为唯一且濒临退出的直连机建立第二个可独立工作的出口。"""
    c = w.c
    direct = np.flatnonzero(w.net.hops == 1)
    if len(direct) != 1 or w.outage:
        return [], 0
    critical = direct[0]
    if w.risk[critical] < c["risk"]["critical"]:
        return [], 0
    budget = min(int(w.life[critical]) - 1, c["planner"]["horizon"], c["slots"] - w.slot)
    if budget < 1:
        return [], 0
    # 每个候选沿最接近指挥舰的离散方向移动，枚举高度和水平步数。
    proposals = []
    for i in np.flatnonzero(w.alive & (w.net.hops != 1)):
        for ship in c["ships"]:
            to_ship = ship[:2] - w.x[i, :2]
            direction = int((w.moves[1:9, :2] @ to_ship).argmax()) + 1
            dz = w.moves[9, 2]
            for height in sorted(set([w.x[i, 2], *c["planner"]["heights"]])):
                climb = int(round((height - w.x[i, 2]) / dz))
                for steps in range(0, budget - abs(climb) + 1):
                    if steps == 0 and climb == 0:
                        continue
                    proposals.append((i, direction, steps, climb))
    if not proposals:
        return [], 0
    i, direction, steps, climb = np.array(proposals).T
    b = np.arange(len(i))
    x = np.broadcast_to(w.x, (len(i), *w.x.shape)).copy()
    x[b, i] += steps[:, None] * w.moves[direction] + climb[:, None] * w.moves[9]
    duration = steps + abs(climb)
    # 取满通信功耗保守估计各节点能量，同时移除原出口做连通性验证。
    used = duration[:, None] * c["dt"] * (c["hover_w"] + c["duty"] * c["tx_uav"])
    margin = w.margin - used
    margin[b, i] -= c["joule_per_m"] * (
        steps * np.linalg.norm(w.moves[1]) + abs(climb) * w.moves[9, 2]
    )
    alive = margin > 0
    alive[:, critical] = False
    edges = links(x, w.boats, w.wave, c)
    signal = edges[0][b, i].max(1)
    coverage, rate, _ = quality(edges, alive, c)
    good = alive[b, i] & (signal >= 10 ** (c["threshold_db"] / 10)) & (coverage >= w.net.coverage)
    order = np.lexsort((-rate, -signal, duration, -coverage))
    for k in order[good[order]]:
        u, d, steps, climb = proposals[k]
        # 优先短路径。成立的端点也必须存在合法的离散飞行路径。
        horizontal = [d] * steps
        vertical = [9 if climb > 0 else 10] * abs(climb)
        for seq in (horizontal + vertical, vertical + horizontal):
            pos = w.x.copy()
            actions = []
            for a in seq:
                if not safe_mask(pos, w.moves, c)[u, a]:
                    break
                command = np.zeros(w.n, int)
                command[u] = a
                actions.append(command)
                pos[u] += w.moves[a]
            else:
                return actions, len(proposals)
    return [], len(proposals)
