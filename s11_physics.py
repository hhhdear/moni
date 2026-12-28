"""S11 首次单出口过载的本地配对实验。全程离线，不读取参考部署或原始结果。"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from relay.dual_gateway import propose
from relay.lookahead import frozen_world
from s11_effort_audit import events, write_csv
from s11_effort_pilot import (
    Trace,
    World,
    checkpoint,
    collect,
    config,
    evaluate,
    load_model,
    make_policy,
    sha,
)


def screen(snapshot, plans, delay):
    """在当前艇位、海况和故障状态不变的假设下，先试飞。预测不保证实际安全。"""
    w, planner = snapshot
    frozen = (frozen_world(w), planner)
    projected = {"local": evaluate(frozen)[0]}
    for plan in plans:
        projected[plan["name"]] = evaluate(frozen, [plan], delay)[0]
    base = projected["local"]
    usable = []
    for plan in plans:
        m = projected[plan["name"]]
        if (
            m["lost_boat_s"] <= base["lost_boat_s"]
            and m["met_boat_s"] > base["met_boat_s"]
        ):
            usable.append(plan)

    def rank(plan):
        m = projected[plan["name"]]
        return m["met_boat_s"], -m["lost_boat_s"], -m["energy_kj"]

    return ([max(usable, key=rank)] if usable else []), projected


def trial(snapshot, seed, args, dest):
    w, _ = snapshot
    delay = w.c["planner"]["delay"]
    start = time.perf_counter()
    plans, stats = propose(w, span=args.span, keep=args.keep, budget=args.budget)
    elapsed = time.perf_counter() - start
    chosen, projected = screen(snapshot, plans, delay)
    total = time.perf_counter() - start
    # 以上选择全部完成后，才在真实外生轨迹上执行任一组。
    base, actions = evaluate(snapshot)
    rows, slots = [], []
    for label, options, seconds in (
        ("local", [], 0.0),
        ("physics", plans, elapsed),
        ("screened", chosen, total),
    ):
        result, acts = (
            evaluate(snapshot, options, delay) if options else (base, actions)
        )
        trace = events(label, snapshot, acts, actions, delay)
        dt = w.c["dt"]
        if (
            sum(r["met"] for r in trace) * dt != result["met_boat_s"]
            or sum(r["lost"] for r in trace) * dt != result["lost_boat_s"]
        ):
            raise RuntimeError("轨迹与汇总不一致")
        slots.extend(trace)
        first = next(
            (r["service_slot"] for r in trace if r["met"] == len(w.boats)), None
        )
        selected = next((p for p in options if p["name"] == result["selected"]), None)
        rows.append(
            {
                "seed": seed,
                "slot": w.slot,
                "branch": label,
                "delay_slots": delay if label != "local" else 0,
                "planning_s": round(seconds, 5),
                "within_delay": seconds <= dt * delay,
                "evaluated": stats["evaluated"] if label != "local" else 0,
                "offered": len(options),
                "endpoint_met": selected["static_met_boats"] if selected else None,
                "first_all_met_slot": first,
                "delta_met_boat_s": result["met_boat_s"] - base["met_boat_s"],
                "delta_lost_boat_s": result["lost_boat_s"] - base["lost_boat_s"],
                "delta_energy_kj": round(result["energy_kj"] - base["energy_kj"], 6),
                **result,
            }
        )
    dest.mkdir()
    write_csv(dest / "slots.csv", slots)
    (dest / "plans.json").write_text(
        json.dumps(
            {
                "slot": w.slot,
                "delay_slots": delay,
                "initial_xyz": w.x.tolist(),
                "stats": stats,
                "candidates": plans,
                "frozen_predictions": projected,
                "screened_choice": chosen[0]["name"] if chosen else "local",
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[300])
    parser.add_argument("--span", type=int, default=15)
    parser.add_argument("--keep", type=int, default=8)
    parser.add_argument(
        "--budget", type=int, default=1024, help="每次全网静态端点评估上限"
    )
    parser.add_argument("--out", type=Path, default=Path("results/s11_physics"))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(
        s < 0 or 11 <= s <= 18 for s in args.seeds
    ):
        parser.error("使用非负、互异的评估种子，并排除 11–18")
    torch.set_num_threads(1)
    c = config()
    model = checkpoint(args.models, 11)
    if not model.is_file():
        parser.error("用 --models 指定含 cfppo.pt 的原权重目录")
    agent = make_policy(World(c, Trace(c, "S11", 0)), "cfppo")
    origin = load_model(model, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        parser.error("需要训练种子 11、8 回合的 CFPPO")
    agent.action_mode = "argmax"
    root = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, exist_ok=False)
    settings = {
        "scenario": "S11",
        "executor": "A6-H1",
        "model_sha": sha(model),
        "seeds": args.seeds,
        "span": args.span,
        "keep": args.keep,
        "budget": args.budget,
        "configuration": c,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (root / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print("结果目录", root.resolve(), "API 请求 0 次", flush=True)
    with (root / "summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = None
        status = []
        for seed in args.seeds:
            try:
                snapshot = collect(c, agent, seed, ["overload"])["overload"]
            except SystemExit as exc:
                if "轨迹缺少指定状态" not in str(exc):
                    raise
                print(
                    f"{seed} 无满足条件的窗口，记录为 no_window，不计入配对均值。",
                    flush=True,
                )
                status.append({"seed": seed, "status": "no_window", "slot": None})
                continue
            rows = trial(snapshot, seed, args, root / str(seed))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            status.append({"seed": seed, "status": "paired", "slot": snapshot[0].slot})
            writer.writerows(rows)
            stream.flush()
            for r in rows:
                print(
                    f"{seed} {r['branch']:9s} 达标 {r['met_boat_s']} 艇秒 断连 {r['lost_boat_s']} 艇秒 "
                    f"双出口 {r['multi_exit_s']} 秒 规划 {r['planning_s']:.2f} 秒",
                    flush=True,
                )

    write_csv(root / "windows.csv", status)


if __name__ == "__main__":
    main()
