"""逐流均分同一有向回传链路的容量。支持批量试算当前状态下的候选动作。"""

import numpy as np

from .radio import links, reach, single_move_links
from .routing import balance_tree, capacities, edge_capacity, path_load, pressure

QOS_POLICIES = ("qippo", "cfppo")
CF_EXECUTORS = ("A3", "A4", "A6", "A6-H1")


def qos_planning(c, kind):
    """原版 MRLMN / Energy 保留 P2 选择器，统一实验可显式启用 QoS 高层。"""
    return kind in QOS_POLICIES or (kind in ("mrlmn", "energy") and c.get("qos_planning", False))


def fair_rates(owner, parent, access, capacity):
    """固定树上逐跳预留相同份额，未用容量不重分。-1 的艇无路径。"""
    b, n = parent.shape
    batch = np.arange(b)[:, None]
    node = owner.copy()
    on_path = np.zeros((*owner.shape, n), dtype=bool)
    for _ in range(n):
        active = (node >= 0) & (node < n)
        if not active.any():
            break
        i, j = np.nonzero(active)
        on_path[i, j, node[i, j]] = True
        node = np.where(active, parent[batch, node.clip(0, n - 1)], -1)
    load = on_path.sum(axis=1)
    share = capacity / load.clip(min=1)
    bottleneck = np.where(on_path, share[:, None], np.inf).min(-1)
    return np.where(owner >= 0, np.minimum(access, bottleneck), 0.0)


def allocate(ship, air, owner, parent, access, c):
    n = parent.shape[-1]
    # 连舰和机间链路使用同一编号规则，未连通的节点不承载流量。
    snr = np.concatenate((air, ship), axis=-1)
    selected = np.take_along_axis(snr, parent.clip(min=0)[..., None], axis=-1)[..., 0]
    capacity = c["bandwidth"] * np.log2(1 + selected)
    return fair_rates(
        owner.reshape(-1, owner.shape[-1]),
        parent.reshape(-1, n),
        access.reshape(-1, access.shape[-1]),
        capacity.reshape(-1, n),
    ).reshape(owner.shape)


def forecast(edges, alive, life, c, *, balance_demand=0, detail=False):
    """与 radio.network 一致的最少跳数及剩余寿命选路，维度为候选 × 节点。"""
    ship, air, access = edges
    limit = 10 ** (c["threshold_db"] / 10)
    hops = reach(ship, air, alive, limit)
    valid = (air >= limit) & (hops[:, :, None] == hops[:, None, :] + 1)
    relay = np.where(valid, life[:, None, :], -np.inf).argmax(-1)
    parent = np.where(hops == 1, hops.shape[-1] + ship.argmax(-1), relay)
    parent[hops == 0] = -1
    links = access * (hops[:, None, :] > 0)
    rates = links.max(-1)
    owner = np.where(rates > 0, links.argmax(-1), -1)
    if balance_demand or detail:
        cap = capacities(ship, air, c)
        parent = balance_tree(owner, parent, hops, air, cap, balance_demand, limit)
    shared = allocate(ship, air, owner, parent, rates, c)
    result = rates, shared, (hops > 0).mean(-1)
    if detail:
        penalty = np.zeros(len(parent))
        if balance_demand:
            _, load = path_load(owner, parent)
            penalty, _ = pressure(load, edge_capacity(cap, parent), balance_demand)
        return (*result, penalty, hops)
    return result


def service(shared, demand):
    """每艇等需求。无业务门限时只要求连通，不以零需求自动达标。"""
    if demand == 0:
        coverage = (shared > 0).mean(-1)
        return coverage, coverage
    return (shared >= demand).mean(-1), np.minimum(shared / demand, 1.0).mean(-1)


def bonus(met, fill, demand):
    return 0.5 * (met + fill) if demand else 0.0


def terms(rates, eta, used, met, fill, demand, c):
    """按列给出覆盖、接入、可用机、能耗、达标率和需求满足程度的贡献。"""
    k1, k2, k3 = c["weights"]
    weight = 0.5 if demand else 0.0
    return np.stack(
        (
            (rates > 0).mean(-1),
            k1 * rates.mean(-1),
            k2 * eta,
            -k3 * used.mean(-1) / c["capacity"],
            weight * met,
            weight * fill,
        ),
        axis=-1,
    )


def evaluate(w, actions, *, detail=False):
    """同一当前海况下的动作反事实。能源、寿命窗口及通信门限与环境一致。"""
    used = np.minimum(w.energy, w.cost[np.arange(w.n), actions])
    energy = w.energy - used
    alive = w.alive & (energy > w.c["critical"])
    window = list(w.history)
    if len(window) == w.history.maxlen:
        window = window[1:]
    avg = (used + sum(window)) / (len(window) + 1)
    life = np.maximum(energy - w.c["critical"], 0) * alive / np.maximum(avg, 1e-9)
    edges = (
        single_move_links(w, actions)
        if detail
        else links(w.x + w.moves[actions], w.boats, w.wave, w.c)
    )
    rates, shared, eta, *extra = forecast(
        edges, alive, life, w.c, balance_demand=w.demand if w.balance else 0, detail=detail
    )
    met, fill = service(shared, w.demand)
    values = terms(rates, eta, used, met, fill, w.demand, w.c)
    return (values, *extra) if detail else values


def candidates(w, *, detail=False):
    """全体悬停或任一存活机执行一个合法非零动作。首行总是共同参照。"""
    i, a = np.nonzero(w.mask[:, 1:] & (not w.outage))
    actions = np.zeros((len(i) + 1, w.n), dtype=int)
    actions[1 + np.arange(len(i)), i] = a + 1
    return actions, evaluate(w, actions, detail=detail)


def difference(w, action):
    # 只把第 i 架的实际动作替换成悬停，其余动作保持原样。
    joint = np.tile(action, (w.n + 1, 1))
    np.fill_diagonal(joint[1:], 0)
    value = evaluate(w, joint).sum(-1)
    return value[0] - value[1:]
