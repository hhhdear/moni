"""双径信道和指向指挥舰的有向路由。批维用于单点故障与动作反事实。"""

from dataclasses import dataclass

import numpy as np

from .routing import balance_tree, capacities


def snr(p, q, wave, c, access=False, *, tx_w=None):
    """p 发射，q 接收。坐标数组的末维为 xyz，返回线性 SNR。"""
    d = np.linalg.norm(p - q, axis=-1)
    # 同机对角元素不参与建图
    d = np.where(d == 0, np.inf, d)
    z = p[..., 2] + q[..., 2]
    reflected = np.hypot(np.linalg.norm(p[..., :2] - q[..., :2], axis=-1), z)
    s = z / reflected
    k = 2 * np.pi * c["fc"] / 299792458
    root = np.sqrt(complex(*c["epsilon"]) - 1 + s * s)
    reflection = (s - root) / (s + root) * np.exp(-2 * (k * wave * s) ** 2)
    delta = 4 * p[..., 2] * q[..., 2] / (reflected + d)
    field = 1 / d + reflection * np.exp(-1j * k * delta) / reflected
    power = (
        (c["tx_usv" if access else "tx_uav"] if tx_w is None else tx_w)
        * c["gain_tx"]
        * c["gain_rx"]
        * abs(field / (2 * k)) ** 2
    )
    if access:
        angle = np.degrees(np.arcsin(np.clip((q[..., 2] - p[..., 2]) / d, -1, 1)))
        prob = 1 / (1 + c["a"] * np.exp(-c["b"] * angle))
        los, nlos = c["loss_db"]
        power *= prob * 10 ** (-los / 10) + (1 - prob) * 10 ** (-nlos / 10)
    return power / (c["bandwidth"] * 10 ** ((-174 + c["nf_db"] - 30) / 10))


def surface_inr(source, x, wave, c):
    """海面同频源在各接收机产生的干噪比。机间 SINR 因此具有方向性。"""
    p = np.asarray(source["xyz"], float)
    power = source["power_w"]
    uav = snr(p, x, wave, c, True, tx_w=power)
    ships = snr(p, np.asarray(c["ships"]), wave, c, tx_w=power)
    return uav, ships


def links(x, boats, wave, c):
    """返回 机→舰 SNR、机→机 SNR、艇→机合格接入速率。"""
    ship = snr(x[..., :, None, :], np.asarray(c["ships"]), wave, c)
    if c.get("ship_loss_db", 0):
        ship *= 10 ** (-c["ship_loss_db"] / 10)
    air = snr(x[..., :, None, :], x[..., None, :, :], wave, c)
    up = snr(boats[:, None, :], x[..., None, :, :], wave, c, True)
    if c.get("cochannel"):
        uav_inr, ship_inr = surface_inr(c["cochannel"], x, wave, c)
        ship /= 1 + ship_inr
        air /= 1 + uav_inr[..., None, :]
        up /= 1 + uav_inr[..., None, :]
    limit = 10 ** (c["threshold_db"] / 10)
    return ship, air, np.where(up >= limit, c["bandwidth"] * np.log2(1 + up), 0)


def reach(ship, air, alive, limit):
    # 从已连舰节点反向扩展，孤立环不会被判定为接入。
    hops = (alive & (ship.max(-1) >= limit)).astype(np.int32)
    adjacent = air >= limit
    for h in range(2, hops.shape[-1] + 1):
        added = alive & (hops == 0) & (adjacent & (hops[..., None, :] > 0)).any(-1)
        if not added.any():
            break
        hops[added] = h
    return hops


def quality(edges, alive, c):
    ship, air, access = edges
    h = reach(ship, air, alive, 10 ** (c["threshold_db"] / 10))
    rates = (access * (h[..., None, :] > 0)).max(-1)
    return (rates > 0).mean(-1), rates.mean(-1), (h > 0).mean(-1)


@dataclass
class Network:
    ship: np.ndarray
    air: np.ndarray
    hops: np.ndarray
    parent: np.ndarray
    owner: np.ndarray
    rates: np.ndarray
    bottleneck: np.ndarray
    direct: np.ndarray
    relay: np.ndarray
    removed: np.ndarray

    @property
    def coverage(self):
        return (self.rates > 0).mean()

    @property
    def eta(self):
        return (self.hops > 0).mean()

    @property
    def impact(self):
        return self.coverage - self.removed

    def reward(self, c):
        k1, k2, _ = c["weights"]
        return self.coverage + k1 * self.rates.mean() + k2 * self.eta


def network(x, boats, wave, c, alive, lifetime, *, balance_demand=0):
    ship, air, access = links(x, boats, wave, c)
    n = len(x)
    limit = 10 ** (c["threshold_db"] / 10)
    # 首行是真实拓扑，其余行各删除一架 UAV，并允许所有艇重新接入。
    live = np.vstack([alive, alive & ~np.eye(n, dtype=bool)])
    hops = reach(ship, air, live, limit)
    service = access * (hops[:, None, :] > 0)
    rates = service[0].max(-1)
    owner = np.where(rates > 0, service[0].argmax(-1), -1)
    removed = (service[1:].max(-1) > 0).mean(-1)
    h = hops[0]
    parent = np.full(n, -1)
    path_cap = np.zeros(n)
    for i in np.argsort(h):
        if not h[i]:
            continue
        if h[i] == 1:
            parent[i] = n + ship[i].argmax()
            path_cap[i] = c["bandwidth"] * np.log2(1 + ship[i].max())
        else:
            allowed = (h == h[i] - 1) & (air[i] >= limit)
            j = np.where(allowed, lifetime, -np.inf).argmax()
            parent[i] = j
            path_cap[i] = min(path_cap[j], c["bandwidth"] * np.log2(1 + air[i, j]))
    if balance_demand:
        cap = capacities(ship, air, c)
        parent = balance_tree(
            owner[None], parent[None], h[None], air[None], cap[None], balance_demand, limit
        )[0]
        for i in np.argsort(h):
            if h[i] > 1:
                path_cap[i] = min(path_cap[parent[i]], cap[i, parent[i]])
    direct = np.bincount(owner.clip(min=0), weights=rates, minlength=n)
    relay = np.zeros(n)
    for i in np.argsort(-h):
        if h[i] > 1:
            relay[parent[i]] += relay[i] + direct[i]
    bottle = np.minimum(rates, path_cap[owner])
    return Network(ship, air, h, parent, owner, rates, bottle, direct, relay, removed)


def single_move_links(w, actions):
    """只重算移动机相关的链路。机间的双径模型是对称的。"""
    b, i = np.nonzero(actions)
    if np.unique(b).size != b.size:
        raise ValueError("增量试算每时隙最多移动一架机")
    if w.c.get("cochannel"):
        # 移动改变收、发两种方向的干噪比，不能镜像同一行。
        return links(w.x + w.moves[actions], w.boats, w.wave, w.c)
    ship, air, access = [
        np.broadcast_to(v, (len(actions), *v.shape)).copy()
        for v in links(w.x, w.boats, w.wave, w.c)
    ]
    if not len(i):
        return ship, air, access
    pos = w.x[i] + w.moves[actions[b, i]]
    to_ship, _, to_boat = links(pos[:, None, :], w.boats, w.wave, w.c)
    ship[b, i] = to_ship[:, 0]
    access[b, :, i] = to_boat[:, :, 0]
    pair = snr(pos[:, None, :], w.x, w.wave, w.c)
    pair[np.arange(len(i)), i] = 0
    air[b, i] = pair
    air[b, :, i] = pair
    return ship, air, access
