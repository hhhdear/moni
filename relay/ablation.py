"""本地 A1–A5 配对实验，可加 A6 提前接替。所有策略复用同一外生轨迹，不加载教师或访问网络。"""

import argparse
import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from itertools import islice
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .__main__ import dump, load_model, make_policy, sha, write_csv
from .experiment import metrics
from .lookahead import Planner
from .routing import diagnostics
from .scenarios import NAMES, Trace, config
from .world import World

GROUPS = ("A1", "A2", "A3", "A4", "A5")
MEASURES = (
    "qos_met",
    "coverage",
    "qos_fill",
    "objective",
    "qos_score",
    "shared_mbps",
    "unmet_boat_seconds",
    "loss_boat_seconds",
    "shortfall_mbit",
    "cost_j",
    "overload",
    "used_gateways",
    "search_nodes",
    "searches",
    "backup_steps",
    "backup_nodes",
    "elapsed_s",
    "evaluated_met",
    "evaluated_coverage",
)


def variants(groups, horizons):
    for group in groups:
        for h in horizons if group not in ("A1", "A3") else [1]:
            yield group, h


def checkpoint(root, seed):
    path = root / f"models{seed}"
    if not path.is_dir():
        path = root
    flat = path / "cfppo.pt"
    return flat if flat.is_file() else path / "cfppo" / "cfppo.pt"


def read_prefix(path, start):
    if path is None:
        return []
    if start < 2:
        raise ValueError("回放起点必须在第 2 步或之后")
    with path.open(encoding="utf8", newline="") as f:
        rows = list(islice(csv.DictReader(f), start - 1))
    if len(rows) != start - 1:
        raise ValueError("历史日志不足以回放至指定起点")
    return rows


def prefix_action(w, r):
    if (
        int(r["slot"]) != w.slot
        or float(r["wave_m"]) != w.wave
        or not np.isclose(float(r["demand_mbps"]), w.demand / 1e6)
        or not np.isclose(float(r["ship_loss_db"]), w.c["ship_loss_db"])
        or not np.allclose(json.loads(r["usv"]), w.boats, rtol=0, atol=1e-6)
        or not np.allclose(json.loads(r["uav"]), w.x, rtol=0, atol=1e-6)
        or not np.allclose(json.loads(r["energy_j"]), w.energy, rtol=0, atol=1e-6)
        or not np.array_equal(json.loads(r["alive"]), w.alive)
        or not np.allclose(json.loads(r["shared_bps"]), w.shared)
    ):
        raise ValueError(f"第 {w.slot} 步回放不一致，请核对场景、配置和评估种子")
    a = np.array(json.loads(r["actions"]))
    if (
        a.shape != (w.n,)
        or a.dtype.kind not in "iu"
        or a.min() < 0
        or a.max() >= len(w.moves)
        or np.count_nonzero(a) > 1
        or (w.outage and a.any())
    ):
        raise ValueError("回放包含非法的联合动作")
    return a


def trial(c, trace, policy, group, h, width, interval, weight, prefix=()):
    balanced = group in ("A3", "A4", "A5", "A6")
    w = World(c, trace)
    planner = Planner(
        None if group == "A5" else policy,
        h,
        width,
        weight if balanced else 0,
        interval,
        proactive=group == "A6",
    )
    rows = []
    start = time.monotonic()
    for row in prefix:
        a = prefix_action(w, row)
        extra = diagnostics(w.net, w.demand, w.c)
        r = w.step(a)
        r.update(
            extra,
            replayed=True,
            search_nodes=0,
            planned_steps=0,
            predicted_return=None,
            queued=False,
        )
        r.update(backup_move=False, backup_nodes=0)
        rows.append(r)
    if balanced:
        w.balance = True
        w.refresh()
    while w.slot <= c["slots"]:
        if group == "A1":
            # 走原版 argmax 代码，不重排动作，不引入搜索。
            a = policy.act(w, np.zeros(w.mask.shape), 0)
            extra = diagnostics(w.net, w.demand, w.c)
            extra.update(
                backup_move=False,
                backup_nodes=0,
                search_nodes=0,
                planned_steps=0,
                predicted_return=None,
                queued=False,
            )
        else:
            a, extra = planner.act(w)
        if np.count_nonzero(a) > 1 or (w.outage and a.any()):
            raise RuntimeError("违反单机或控制链路约束")
        r = w.step(a)
        r.update(extra, replayed=False)
        rows.append(r)
    elapsed = time.monotonic() - start
    evaluated = rows[len(prefix) :]
    m = metrics(rows, [], c)
    m.update(
        overload=mean(float(r["overload"]) for r in rows),
        used_gateways=mean(r["used_gateways"] for r in rows),
        search_nodes=sum(r["search_nodes"] for r in rows),
        searches=sum(bool(r["search_nodes"]) for r in rows),
        backup_steps=sum(int(r["backup_move"]) for r in rows),
        backup_nodes=sum(r["backup_nodes"] for r in rows),
        evaluated_met=mean(float(r["qos_met"]) for r in evaluated),
        evaluated_coverage=mean(float(r["coverage"]) for r in evaluated),
        elapsed_s=elapsed,
    )
    return rows, m


def report(records, out):
    """A5 无学习参数，逐轨迹只评一次。其余策略按相同低层文件配对。"""
    by_group = defaultdict(list)
    traces = {}
    seen = set()
    for r in records:
        key = (r["group"], r["horizon"], r["seed"], r["train_seed"])
        if key in seen:
            raise ValueError("检测到重复的实验记录")
        seen.add(key)
        if traces.setdefault(r["seed"], r["trace"]) != r["trace"]:
            raise ValueError("评估种子对应不同的外生轨迹")
        by_group[r["group"], r["horizon"]].append(r)
    averages = []
    for (group, h), rows in by_group.items():
        averages.append(
            dict(
                group=group,
                horizon=h,
                runs=len(rows),
                **{m: mean(float(x[m]) for x in rows) for m in MEASURES},
            )
        )
    write_csv(out / "comparison.csv", averages)
    paired = []
    for (group, h), rows in by_group.items():
        references = {
            "A2": ["A1"],
            "A3": ["A1", "A5"],
            "A4": ["A1", "A2", "A3", "A5"],
            "A6": ["A1", "A3", "A4"],
        }.get(group, [])
        for ref in references:
            controls = by_group.get((ref, 1 if ref in ("A1", "A3") else h))
            if not controls:
                continue
            index = {(r["train_seed"], r["seed"]): r for r in controls}
            diffs = []
            for r in rows:
                b = index[None if ref == "A5" else r["train_seed"], r["seed"]]
                if r["trace"] != b["trace"] or (ref != "A5" and r["low_sha"] != b["low_sha"]):
                    raise ValueError("配对轨迹或训练权重不一致")
                diffs.append({k: float(r[k]) - float(b[k]) for k in MEASURES})
            paired.append(
                dict(
                    delta=f"{group}-{ref}",
                    horizon=h,
                    pairs=len(diffs),
                    traces=len({r["trace"] for r in rows}),
                    met_wins=sum(d["qos_met"] > 1e-12 for d in diffs),
                    met_losses=sum(d["qos_met"] < -1e-12 for d in diffs),
                    **{k: mean(d[k] for d in diffs) for k in MEASURES},
                )
            )
    if paired:
        write_csv(out / "paired.csv", paired)
    for a in averages:
        print(
            f"{a['group']} H={a['horizon']} 达标 {a['qos_met']:.2%}  覆盖 {a['coverage']:.2%}  P2 {a['objective']:.4f}"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", choices=NAMES, default="S11")
    p.add_argument(
        "--models", type=Path, help="已有模型目录，如 results/s11_test/models11 或其父目录"
    )
    p.add_argument("--train-seeds", type=int, nargs="+", default=[11])
    p.add_argument("--train", action="store_true", help="用原协议在输出目录训练 CFPPO，禁用教师")
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--groups", choices=(*GROUPS, "A6"), nargs="+", default=list(GROUPS))
    p.add_argument("--horizons", type=int, nargs="+", default=[3])
    p.add_argument("--width", type=int, default=6)
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--overload-weight", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=300)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--out", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--prefix", type=Path, help="历史 slots.csv，仅执行起点前的已记录动作")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()
    c = config(args.config)
    if min(args.repeats, args.episodes, args.width, args.interval, *args.horizons) < 1:
        p.error("回合数、前瞻深度、束宽、间隔和重复次数须为正")
    if args.overload_weight < 0 or not np.isfinite(args.overload_weight):
        p.error("过载权重须非负有限")
    for xs in (args.groups, args.train_seeds, args.horizons):
        if len(set(xs)) != len(xs):
            p.error("组别、种子和深度各自不能重复")
    if args.train and args.models:
        p.error("复用模型时不需要 --train")
    if (
        args.prefix
        and (args.repeats != 1 or not 1 < args.start <= c["slots"])
        or not args.prefix
        and args.start != 1
    ):
        p.error("回放一条轨迹时请同时指定 --prefix 和 --start，且 --repeats 为 1")
    learned = set(args.groups) != {"A5"}
    if learned and not args.train and not args.models:
        p.error("请指定 --models 或 --train")
    out = args.out or Path("results") / datetime.now().strftime("ablation-%Y%m%d_%H%M%S")
    if out.exists() and any(out.iterdir()):
        p.error("输出目录非空，省略 --out 可自动创建目录")
    torch.set_num_threads(1)
    seeds = range(args.seed, args.seed + args.repeats)
    trajectories = {s: Trace(c, args.scenario, s, True) for s in seeds}
    prefix = read_prefix(args.prefix, args.start)
    policies = {}
    if learned:
        for seed in args.train_seeds:
            if args.train:
                if set(seeds).intersection(range(seed, seed + args.episodes)):
                    p.error("请分离训练和评估种子")
                cmd = [
                    sys.executable,
                    "-m",
                    "relay",
                    "train",
                    "cfppo",
                    "--seed",
                    str(seed),
                    "--episodes",
                    str(args.episodes),
                    "--randomize",
                    "--scenarios",
                    "S1",
                    "S9",
                    "S10",
                    "S6",
                    "--provider",
                    "none",
                    "--out",
                    str(out / f"models{seed}" / "cfppo"),
                ]
                if args.config:
                    cmd.extend(["--config", str(args.config)])
                subprocess.run(cmd, check=True)
            path = checkpoint(args.models or out, seed)
            if not path.is_file():
                p.error(f"找不到 {path}，请核对 --models 或改用 --train")
            agent = make_policy(World(c, trajectories[args.seed]), "cfppo")
            origin = load_model(path, agent, "cfppo")
            if origin["seed"] != seed or set(seeds).intersection(
                range(seed, seed + origin["episodes"])
            ):
                p.error("训练种子与检查点不符或与评估种子重叠")
            agent.action_mode = "argmax"
            policies[seed] = (agent, sha(path), origin["episodes"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(
        dump(
            dict(
                args=vars(args),
                config=c,
                randomize=True,
                backend="none",
                prefix_sha=sha(args.prefix),
                torch=str(torch.__version__),
                numpy=np.__version__,
            )
        ),
        encoding="utf8",
    )
    records = []
    for seed, trace in trajectories.items():
        for group, h in variants(args.groups, args.horizons):
            for training, (agent, low_sha, episodes) in (
                policies if group != "A5" else {None: (None, None, None)}
            ).items():
                rows, m = trial(
                    c,
                    trace,
                    agent,
                    group,
                    h,
                    args.width,
                    args.interval,
                    args.overload_weight,
                    prefix,
                )
                run = f"{seed}/{group}-h{h}-s{training if training is not None else 'greedy'}"
                if not args.summary_only:
                    directory = out / run
                    directory.mkdir(parents=True)
                    write_csv(directory / "slots.csv", rows)
                records.append(
                    dict(
                        scenario=args.scenario,
                        seed=seed,
                        trace=trace.fingerprint(),
                        group=group,
                        horizon=h,
                        overload_weight=args.overload_weight if group not in ("A1", "A2") else 0,
                        train_seed=training,
                        train_episodes=episodes,
                        low_sha=low_sha,
                        start=args.start,
                        run=run,
                        **m,
                    )
                )
                write_csv(out / "summary.csv", records)
                print(f"{run} 达标 {m['qos_met']:.2%}  覆盖 {m['coverage']:.2%}", flush=True)
    report(records, out)
    print(f"输出目录 {out}")


if __name__ == "__main__":
    main()
