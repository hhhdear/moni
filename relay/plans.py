"""教师候选、匈牙利分配、路径复核和软指导。坐标以 m 表示。"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .qos import allocate, service
from .radio import links, network, quality
from .world import safe_mask


@dataclass
class Plan:
    target: np.ndarray
    assigned: np.ndarray
    features: np.ndarray
    name: str


def eligible(w, baseline=False):
    if baseline:
        return w.alive.copy()
    return w.alive & (w.life > w.c["planner"]["horizon"])


def displacement(w, target):
    p = w.c["planner"]
    delta = target - w.x
    horizontal = np.linalg.norm(delta[:, :2], axis=1)
    near = horizontal <= p["tolerance"][0]
    delta[near, :2] = 0
    delta[np.abs(delta[:, 2]) <= p["tolerance"][1], 2] = 0
    return delta


def teacher(w, plan):
    """未分配的行保持全零，不能作为悬停监督。"""
    out = np.zeros_like(w.mask, dtype=float)
    if plan is None:
        return out
    d = displacement(w, plan.target)
    norm = np.linalg.norm(d, axis=1)
    cosine = (d @ w.moves.T) / np.maximum(norm[:, None] * np.linalg.norm(w.moves, axis=1), 1e-12)
    logits = np.where(w.mask, cosine / w.c["planner"]["distill_temp"], -np.inf)
    p = np.exp(logits - logits.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    p[norm == 0] = np.eye(len(w.moves))[0]
    active = w.alive & plan.assigned
    out[active] = p[active]
    return out


def check_path(w, target, assigned):
    """保守的离散可达性检查。每一步向目标作距离最小的安全移动。"""
    c = w.c
    p = c["planner"]
    x = w.x.copy()
    distance = np.zeros(w.n)
    for _ in range(p["horizon"]):
        d = target - x
        finish = (np.linalg.norm(d[:, :2], axis=1) <= p["tolerance"][0]) & (
            abs(d[:, 2]) <= p["tolerance"][1]
        )
        if finish.all():
            break
        mask = safe_mask(x, w.moves, c)
        gap = np.linalg.norm(d[:, None] - w.moves, axis=-1)
        a = np.where(mask, gap, np.inf).argmin(1)
        a[finish] = 0
        if w.online_kind == "cfppo":
            # 每步只能推进一架机。优先执行本步距离减少最多的合法移动。
            gains = np.linalg.norm(d, axis=1) - gap[np.arange(w.n), a]
            a[np.arange(w.n) != gains.argmax()] = 0
        if not a.any():
            break
        x += w.moves[a]
        distance += np.linalg.norm(w.moves[a], axis=1)
    if (np.linalg.norm((target - x)[:, :2], axis=1) > p["tolerance"][0]).any() or (
        abs((target - x)[:, 2]) > p["tolerance"][1]
    ).any():
        return None
    energy = c["joule_per_m"] * distance + p["horizon"] * w.cost[:, 0]
    if (energy[assigned] >= w.margin[assigned]).any():
        return None
    return x, energy


def verify(w, raw, baseline=False):
    """返回通过检查的计划。任何无效教师提案均不直接改写环境。"""
    c = w.c
    p = c["planner"]
    assigned = eligible(w, baseline)
    ids = np.flatnonzero(assigned)
    if not len(ids) or not isinstance(raw, dict):
        return None
    try:
        pts = np.array(raw["xyz"], dtype=float)
    except (ValueError, TypeError, KeyError, OverflowError):
        return None
    if pts.shape != (len(ids), 3) or not np.isfinite(pts).all():
        return None
    if ((pts < c["lower"]) | (pts > c["upper"])).any():
        return None
    trial = w.x.copy()
    trial[ids] = pts
    sep = cdist(trial, trial)
    np.fill_diagonal(sep, np.inf)
    if sep.min() < c["safe"]:
        return None
    # 移除预计不能持续到目标时刻的节点，得到目标位置的重要度。
    target_net = network(trial, w.boats, w.wave, c, assigned, w.life)
    d = cdist(w.x[ids], pts)
    steps = cdist(w.x[ids, :2], pts[:, :2]) / (c["horizontal_mps"] * c["dt"])
    steps += cdist(w.x[ids, 2:], pts[:, 2:]) / (c["vertical_mps"] * c["dt"])
    e = d * c["joule_per_m"] + w.cost[ids, 0, None] * p["horizon"]
    margin = w.margin[ids, None]
    m1, m2, m3 = p["cost"]
    cost = m1 * d / (p["horizon"] * c["dt"] * c["horizontal_mps"])
    cost += m2 * e / margin + m3 * target_net.impact[ids] * (
        1 - margin / (c["capacity"] - c["critical"])
    )
    if baseline:
        cost = d
    cost[(steps > p["horizon"]) | (e >= margin)] = np.inf
    try:
        _, order = linear_sum_assignment(cost)
    except ValueError:
        return None
    trial[ids] = pts[order]
    checked = check_path(w, trial, assigned)
    if checked is None:
        return None
    end, energy = checked
    net = network(
        end, w.boats, w.wave, c, assigned, w.life,
        balance_demand=w.demand if w.balance else 0,
    )
    # 要求相对同一批存活节点原地悬停的反事实，覆盖不降低。
    base = quality(links(w.x, w.boats, w.wave, c), assigned, c)[0]
    if not net.eta or net.coverage < base:
        return None
    features = np.array(
        [
            net.coverage,
            net.eta,
            net.rates.mean() / c["learning"]["ref_bps"],
            net.impact.max(),
            (energy[ids] / w.margin[ids]).max(),
            d[np.arange(len(ids)), order].mean() / (p["horizon"] * c["dt"] * c["horizontal_mps"]),
        ]
    )
    if w.qos_planning:
        shared = allocate(net.ship, net.air, net.owner, net.parent, net.rates, c)
        features = np.r_[features, service(shared, w.demand)]
    return Plan(trial, assigned, features, str(raw.get("name", "proposal"))[:80])


def current(w):
    features = [
        w.net.coverage,
        w.net.eta,
        w.net.rates.mean() / w.c["learning"]["ref_bps"],
        w.net.impact.max(),
        0.0,
        0.0,
    ]
    if w.qos_planning:
        features.extend([w.met, w.fill])
    name = w.online_kind.upper() if w.qos_planning else "IPPO"
    return Plan(w.x.copy(), np.zeros(w.n, bool), np.array(features), name)


def search(w, baseline=False):
    """明确标为启发式的对照组。枚举把一架可用飞机调到骨干附近的可行位置。"""
    ids = np.flatnonzero(eligible(w, baseline))
    if not len(ids):
        return []
    p = w.c["planner"]
    first = w.risk.argmax()
    # 给出当前位置和局部备份选址。仅用当前拓扑，不读取未来输入。
    out = [{"name": "hold", "xyz": w.x[ids].tolist()}]
    anchors = w.x[first] + w.moves[1:9] * p["grid"] / np.linalg.norm(w.moves[1])
    anchors = np.vstack(
        [anchors, w.x[first] + w.moves[1:9] * (10 * p["grid"]) / np.linalg.norm(w.moves[1])]
    )
    i, j = np.indices((len(ids), len(anchors))).reshape(2, -1)
    trials = np.tile(w.x, (len(i), 1, 1))
    trials[np.arange(len(i)), ids[i]] = anchors[j]
    valid = ((trials >= w.c["lower"]) & (trials <= w.c["upper"])).all((1, 2))
    valid &= ids[i] != first
    dist = np.linalg.norm(anchors[j] - w.x[ids[i]], axis=1)
    valid &= dist <= w.c["horizontal_mps"] * w.c["dt"] * p["horizon"]
    if valid.any():
        trial = trials[valid]
        live = np.tile(eligible(w, baseline), (len(trial), 1))
        live[:, first] = False
        cov, rate, eta = quality(links(trial, w.boats, w.wave, w.c), live, w.c)
        order = np.lexsort((dist[valid], -rate, -eta, -cov))
        for k in order:
            raw = {"name": "backup", "xyz": trial[k, ids].tolist()}
            if len(out) >= p["candidates"]:
                break
            if verify(w, raw, baseline) is not None:
                out.append(raw)
    return out[: p["candidates"]]
