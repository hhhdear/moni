"""按艇流量均分回传容量。所有数组的首维是候选批次。"""

import numpy as np


def capacities(ship, air, c):
    return c["bandwidth"] * np.log2(1 + np.concatenate((air, ship), axis=-1))


def edge_capacity(cap, parent):
    return np.take_along_axis(cap, parent.clip(min=0)[..., None], axis=-1)[..., 0]


def path_load(owner, parent):
    """每架机的出边编号即本机编号。路径包括本机到舰的最后一跳。"""
    batch, n = parent.shape
    b = np.arange(batch)[:, None]
    node = np.broadcast_to(np.arange(n), parent.shape)
    paths = np.zeros((batch, n, n), bool)
    for _ in range(n):
        active = (node >= 0) & (node < n) & (parent >= 0)
        if not active.any():
            break
        i, j = np.nonzero(active)
        paths[i, j, node[i, j]] = True
        node = np.where(active, parent[b, node.clip(0, n - 1)], -1)
    sources = (owner[..., None] == np.arange(n)).sum(1)
    load = (sources[:, :, None] * paths).sum(1)
    return paths, load


def pressure(load, capacity, demand):
    """断链没有有效路由，单独在覆盖与达标率中计损。"""
    ratio = np.divide(
        load * demand, capacity, out=np.zeros_like(capacity, float), where=capacity > 0
    )
    return np.square(np.maximum(0, ratio - 1)).sum(-1), ratio


def balance_tree(owner, parent, hops, air, capacity, demand, limit):
    """只改最少跳 DAG 的父节点，每轮执行降低全树过载最多的一次子树迁移。"""
    if demand <= 0:
        return parent
    parent = parent.copy()
    n = parent.shape[1]
    allowed = (air >= limit) & (hops[:, :, None] > 1) & (hops[:, :, None] == hops[:, None, :] + 1)
    # 每批至多 n 轮，严格改进时才接受。并列时保留原寿命优先的路由。
    for _ in range(n):
        paths, load = path_load(owner, parent)
        cap = edge_capacity(capacity, parent)
        original, _ = pressure(load, cap, demand)
        b, i, j = np.nonzero(
            allowed
            & (parent[:, :, None] != np.arange(n))
            & (load[:, :, None] > 0)
            & (original[:, None, None] > 0)
        )
        if not b.size:
            break
        # i 的全部流量从原父节点下游移走，沿新父节点到舰的路径加回。
        moved = load[b, i, None]
        new_load = load[b] - moved * paths[b, parent[b, i]] + moved * paths[b, j]
        new_cap = cap[b]
        new_cap[np.arange(b.size), i] = capacity[b, i, j]
        after, _ = pressure(new_load, new_cap, demand)
        gain = original[b] - after
        best = np.zeros(len(original))
        np.maximum.at(best, b, gain)
        keep = np.flatnonzero((gain > 1e-12) & (gain == best[b]))
        if not keep.size:
            break
        win = keep[np.r_[True, np.diff(b[keep]) != 0]]
        parent[b[win], i[win]] = j[win]
    return parent


def diagnostics(net, demand, c):
    """实际承载的流数、链路负载率、平方过载损失、承载流量的连舰出口数。"""
    _, load = path_load(net.owner[None], net.parent[None])
    cap = edge_capacity(capacities(net.ship, net.air, c), net.parent)
    penalty, ratio = pressure(load[0], cap, demand)
    exits = ((load[0] > 0) & (net.parent >= len(net.parent))).sum()
    return dict(edge_flows=load[0], edge_load=ratio, overload=penalty, used_gateways=int(exits))
