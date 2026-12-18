"""远海多跳回传仿真。距离 m，时间 s，功率 W，能量 J，速率 bit/s。"""

import argparse
import cmath
import csv
import json
import math
from pathlib import Path
from statistics import fmean


def link(p, q, cfg, wave, access=False):
    d = math.dist(p, q)
    h = math.dist(p[:2], q[:2])
    reflected = math.hypot(h, p[2] + q[2])
    s = (p[2] + q[2]) / reflected
    root = cmath.sqrt(complex(*cfg["epsilon"]) - (1 - s * s))
    k = math.tau * cfg["fc"] / 299792458
    reflection = (s - root) / (s + root) * math.exp(-2 * (k * wave * s) ** 2)
    # 提取直射波公共相位，用平方差避免远距离路径差相消。
    delta = 4 * p[2] * q[2] / (reflected + d)
    field = 1 / d + reflection * cmath.exp(-1j * k * delta) / reflected
    power = cfg["tx_usv" if access else "tx_uav"]
    rx = power * cfg["gain_tx"] * cfg["gain_rx"] * abs(field / (2 * k)) ** 2
    if access:
        theta = math.degrees(math.atan2(q[2] - p[2], h))
        prob = 1 / (1 + cfg["a"] * math.exp(-cfg["b"] * theta))
        los, nlos = cfg["loss_db"]
        rx *= prob * 10 ** (-los / 10) + (1 - prob) * 10 ** (-nlos / 10)
    bw = cfg["bandwidth"]
    noise_w = bw * 10 ** ((-174 + cfg["nf_db"] - 30) / 10)
    snr = rx / noise_w
    return snr, bw * math.log2(1 + snr)


def network(x, energy, boats, wave, cfg):
    threshold = 10 ** (cfg["threshold_db"] / 10)
    pending = {i for i, e in enumerate(energy) if e > cfg["critical"]}
    # 多源广度优先遍历，记录至最近指挥舰的跳数。
    hops = [0] * len(x)
    frontier = cfg["ships"]
    depth = 0
    while frontier and pending:
        depth += 1
        reached = [
            i
            for i in sorted(pending)
            if any(link(x[i], q, cfg, wave)[0] >= threshold for q in frontier)
        ]
        for i in reached:
            hops[i] = depth
        pending.difference_update(reached)
        frontier = [x[i] for i in reached]
    rates = []
    for boat in boats:
        links = (link(boat, p, cfg, wave, True) for p, n in zip(x, hops) if n)
        rates.append(max((r for snr, r in links if snr >= threshold), default=0))
    return hops, rates


def evaluate(t, x, energy, cfg):
    boats = [
        (a + t * cfg["dt"] * vx, b + t * cfg["dt"] * vy, z)
        for (a, b, z), (vx, vy) in zip(cfg["usv"], cfg["velocity"], strict=True)
    ]
    wave = cfg["waves"][t % len(cfg["waves"])]
    hops, rates = network(x, energy, boats, wave, cfg)
    coverage = fmean(r > 0 for r in rates)
    eta = fmean(n > 0 for n in hops)
    k1, k2, _ = cfg["weights"]
    return coverage + k1 * fmean(rates) + k2 * eta, hops, rates, coverage, eta, wave


def transition(x, y, energy, hops, cfg):
    used = []
    for p, q, e, n in zip(x, y, energy, hops):
        cost = cfg["hover_w"] * cfg["dt"] + cfg["joule_per_m"] * math.dist(p, q)
        if n:
            cost += cfg["tx_uav"] * cfg["dt"] * cfg["duty"]
        used.append(min(e, cost))
    return [e - c for e, c in zip(energy, used)], used


def feasible(q, i, x, cfg):
    return all(a <= v <= b for a, v, b in zip(cfg["lower"], q, cfg["upper"])) and all(
        i == j or math.dist(p, q) >= cfg["safe"] for j, p in enumerate(x)
    )


def plan(t, x, energy, hops, cfg):
    """逐架搜索下一时隙位置，比较下一时隙收益与当前能耗。"""

    def score(y):
        remaining, used = transition(x, y, energy, hops, cfg)
        return (
            evaluate(t + 1, y, remaining, cfg)[0]
            - cfg["weights"][2] * fmean(used) / cfg["capacity"]
        )

    y = x.copy()
    best = score(y)
    for i, p in enumerate(x):
        if energy[i] <= cfg["critical"]:
            continue
        for axis in range(3):
            for sign in (-1, 1):
                q = list(p)
                q[axis] += sign * cfg["step"]
                if not feasible(q, i, y, cfg):
                    continue
                trial = y.copy()
                trial[i] = q
                value = score(trial)
                if value > best:
                    y, best = trial, value
    return y


def simulate(cfg, optimize=True):
    x = cfg["uav"]
    if not x or not all(feasible(p, i, x, cfg) for i, p in enumerate(x)):
        raise ValueError("初始空域或间距不合法")
    energy = [cfg["capacity"]] * len(x)
    for t in range(cfg["slots"]):
        reward, hops, rates, coverage, eta, wave = evaluate(t, x, energy, cfg)
        y = plan(t, x, energy, hops, cfg) if optimize and t + 1 < cfg["slots"] else x
        remaining, used = transition(x, y, energy, hops, cfg)
        yield dict(
            slot=t + 1,
            wave_m=wave,
            coverage=coverage,
            mean_bps=fmean(rates),
            eta=eta,
            mean_cost_j=fmean(used),
            objective=reward - cfg["weights"][2] * fmean(used) / cfg["capacity"],
            uav=x,
            hops=hops,
            usv_bps=rates,
            start_j=energy,
            end_j=remaining,
        )
        x, energy = y, remaining


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("scenario.json")
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("hover", "greedy"):
        rows = list(simulate(config, name == "greedy"))
        with (args.out / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(
            name,
            {
                key: round(fmean(r[key] for r in rows), 6)
                for key in ("coverage", "mean_bps", "eta", "mean_cost_j", "objective")
            },
        )
