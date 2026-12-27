"""独立的 S11 合成压力实验，不调用 LLM。每次只改变一种外部因素。"""

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from .__main__ import dump, load_model, make_policy, sha, write_csv
from .lookahead import Planner
from .passive import audit, critical_gain
from .radio import snr, surface_inr
from .recovery import ReconnectA6
from .routing import diagnostics
from .scenarios import Trace, config
from .world import World


def site(c):
    """在初始机群中位横截面的两侧中点放置海面节点，沿用艇天线高度。"""
    x = np.array(c["uav"], float)
    center = np.median(x[:, 0])
    y = x[np.abs(x[:, 0] - center) == np.min(np.abs(x[:, 0] - center)), 1]
    return [float(center), float((y.min() + y.max()) / 2), c["usv"][0][2]]


def reference(c):
    """未扰动 S11 首时隙，用与评估种子无关的均衡网络推导临界值。"""
    w = World(c, Trace(c, "S11", 0), balance=True)
    if not w.demand or w.met != 1:
        raise ValueError("临界标尺要求原 S11 参考布局在负载均衡后全部达标")
    net = w.net
    d = diagnostics(net, w.demand, w.c)
    active = d["edge_flows"] > 0
    tx = np.flatnonzero(active)
    rx = net.parent[active]
    main = np.column_stack((net.air, net.ship))[tx, rx]
    need = w.demand * d["edge_flows"][active]
    # 追加各艇的单独接入跳，接入不参与回传流量均分。
    up = snr(w.boats, w.x[net.owner], w.wave, w.c, True)
    main = np.r_[main, up]
    need = np.r_[need, np.full(len(up), w.demand)]
    xyz = site(c)
    uav, ships = surface_inr({"xyz": xyz, "power_w": 1.0}, w.x, w.wave, w.c)
    transfer = np.r_[np.r_[uav, ships][rx], uav[net.owner]]
    threshold = np.maximum(
        10 ** (c["threshold_db"] / 10), np.exp2(need / c["bandwidth"]) - 1
    )
    critical = (main / threshold - 1) / transfer
    j = int(critical.argmin())
    if not np.isfinite(critical[j]) or critical[j] <= 0:
        raise ValueError("没有正的临界干扰功率")
    return {
        "xyz": xyz,
        "critical_w": float(critical[j]),
        "demand_mbps": w.demand / 1e6,
        "critical_gain": critical_gain(w, xyz, tx, main, need),
        "onset": 1 + c["planner"]["period"],
    }


def simulate(c, trace, agent, ref, scale, method, clean=None):
    """前缀统一用 A6。开环组只重放无干扰动作，实际路由、电量、服务逐步重算。"""
    if method not in {"freeze", "A6", "restore", "replay"}:
        raise ValueError("未知控制方式")
    if method == "replay" and clean is None:
        raise ValueError("replay 需要无干扰动作")
    w = World(c, trace, balance=True)
    planner = Planner.for_executor(agent, "A6")
    rows = []
    for t in range(1, c["slots"] + 1):
        if scale and t == ref["onset"]:
            w.c["cochannel"] = {"xyz": ref["xyz"], "power_w": ref["critical_w"] * scale}
            w.refresh()
            planner = Planner.for_executor(agent, "A6")
        if method == "restore" and t == ref["onset"]:
            planner = ReconnectA6(agent)
        restore = False
        if t < ref["onset"]:
            a = clean[t - 1]["actions"] if clean is not None else planner.act(w)[0]
        elif method == "freeze" and t >= ref["onset"]:
            a = np.zeros(w.n, dtype=int)
        elif method == "replay":
            a = clean[t - 1]["actions"]
        elif method in ("A6", "restore"):
            a, info = planner.act(w)
            restore = info.get("reconnect", False)
        else:
            raise ValueError(method)
        rejected = not w.mask[np.arange(w.n), a].all() or (w.outage and a.any())
        if rejected:
            if method != "replay":
                raise RuntimeError("非法动作")
            a = np.zeros(w.n, dtype=int)
        if np.count_nonzero(a) > 1:
            raise RuntimeError("违反单机移动约束")
        d = diagnostics(w.net, w.demand, w.c)
        row = w.step(a)
        row.update(d, fallback=bool(rejected), reconnect=restore)
        rows.append(row)
    return rows


def summary(c, ref, rows):
    m = np.array([r["qos_met"] for r in rows])
    cov = np.array([r["coverage"] for r in rows])
    active = np.arange(len(rows)) >= ref["onset"] - 1
    return {
        "qos_met": m.mean(),
        "coverage": cov.mean(),
        "post_met": m[active].mean(),
        "post_coverage": cov[active].mean(),
        "shortfall_mbit": sum(
            np.maximum(0, ref["demand_mbps"] - r["shared_bps"] / 1e6).sum() * c["dt"]
            for r in rows
        ),
        "loss_boat_seconds": round((1 - cov).sum() * len(c["usv"]) * c["dt"]),
        "cost_kj": sum(r["cost_j"] for r in rows) / 1000,
        "reconnect_steps": sum(r["reconnect"] for r in rows),
        "fallbacks": sum(r["fallback"] for r in rows),
    }


def averages(records, passive):
    """按场景、强度、方法分组，按运行等权，另列独立环境轨迹数。"""
    groups = defaultdict(list)
    for r in records + passive:
        groups[
            r["scenario"],
            r.get("setting", "power_multiple" if r["scenario"] == "S12" else "clean"),
            r["scale"],
            r["method"],
        ].append(r)
    for (name, kind, scale, method), items in sorted(groups.items()):
        values = {
            "scenario": name,
            "setting": kind,
            "scale": scale,
            "method": method,
            "runs": len(items),
            "traces": len({i["trace"] for i in items}),
        }
        for k in (
            "post_met",
            "post_coverage",
            "post_secure_met",
            "post_secure_mbps",
            "qos_met",
            "coverage",
            "secure_met",
            "loss_boat_seconds",
            "shortfall_mbit",
            "cost_kj",
        ):
            if k in items[0]:
                values[k] = float(np.mean([float(i[k]) for i in items]))
        yield values


def run(args):
    torch.set_num_threads(1)
    c = config()
    ref = reference(c)
    for ts in args.train_seeds:
        path = args.models / f"models{ts}" / "cfppo" / "cfppo.pt"
        if not path.is_file():
            raise ValueError(
                f"未找到 {path}。--models 应指向 models{ts} 的上一级目录。"
            )
    if args.out.exists():
        raise ValueError("请指定新的输出目录")
    args.out.mkdir(parents=True)
    (args.out / "settings.json").write_text(
        dump(
            {"source": "synthetic", "args": vars(args), "reference": ref, "config": c}
        ),
        encoding="utf-8",
    )
    records = []
    passive = []
    for ts in args.train_seeds:
        path = args.models / f"models{ts}" / "cfppo" / "cfppo.pt"
        agent = make_policy(World(c, Trace(c, "S11", 0)), "cfppo")
        origin = load_model(path, agent, "cfppo")
        if origin["seed"] != ts or set(args.seeds).intersection(
            range(ts, ts + origin["episodes"])
        ):
            raise ValueError("训练种子错误或训练评估不分离")
        agent.action_mode = "argmax"
        for seed in args.seeds:
            trace = Trace(c, "S11", seed, True)
            meta = {
                "source": "synthetic",
                "train_seed": ts,
                "seed": seed,
                "trace": trace.fingerprint(),
                "low_sha": sha(path),
            }
            clean = simulate(c, trace, agent, ref, 0, "A6")
            for scale in [0.0, *args.scales]:
                scenario = "S12" if scale else "S11"
                for method in (
                    ["freeze", "replay", "A6", "restore"]
                    if scale
                    else ["freeze", "A6", "restore"]
                ):
                    rows = (
                        clean
                        if not scale and method == "A6"
                        else simulate(c, trace, agent, ref, scale, method, clean)
                    )
                    stats = summary(c, ref, rows)
                    record = dict(
                        **meta, scenario=scenario, method=method, scale=scale, **stats
                    )
                    print(
                        ts,
                        seed,
                        scenario,
                        scale,
                        method,
                        round(float(stats["qos_met"]) * 100, 2),
                        round(float(stats["coverage"]) * 100, 2),
                        flush=True,
                    )
                    records.append(record)
                    if not scale:
                        passive.extend(
                            dict(**meta, **a)
                            for a in audit(c, ref, rows, args.passive_scales, method)
                        )
                    if not args.summary_only:
                        folder = (
                            args.out / f"{ts}_{seed}" / f"{scenario}_{scale}_{method}"
                        )
                        folder.mkdir(parents=True)
                        write_csv(folder / "slots.csv", rows)
            write_csv(args.out / "summary.csv", records)
            write_csv(args.out / "passive.csv", passive)
    write_csv(args.out / "means.csv", list(averages(records, passive)))
    print(f"汇总文件 {args.out / 'means.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("results/s11_test"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("results") / datetime.now().strftime("resilience-%Y%m%d_%H%M%S"),
    )
    p.add_argument("--train-seeds", type=int, nargs="+", default=[11])
    p.add_argument("--seeds", type=int, nargs="+", default=[300])
    p.add_argument("--scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--passive-scales", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    if any(not np.isfinite(v) or v <= 0 for v in args.scales + args.passive_scales):
        p.error("倍率必须为有限正数")
    if any(
        len(v) != len(set(v))
        for v in [args.scales, args.passive_scales, args.train_seeds, args.seeds]
    ):
        p.error("倍率和种子各自不得重复")
    if min(*args.train_seeds, *args.seeds) < 0:
        p.error("种子不能为负")
    try:
        run(args)
    except ValueError as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
