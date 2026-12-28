"""离线复核已保存的 S11 overload_low.json，不创建请求，不读取接口凭据。

Place next to s11_effort_pilot.py in the moni repository. Run without flags to
audit the newest saved low response. --demo uses only a targeted local control.
"""

import argparse
import csv
import hashlib
import json
import math
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import s11_effort_pilot as p
import torch

from relay.routing import capacities, edge_capacity


def require(value, message):
    if not value:
        raise SystemExit(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def example(w):
    # Retrospective control identified by endpoint search on seed 300 only.
    # No new observations are used during the execution of the stored targets.
    pts = w.x.copy()
    pts[2, 0] += 100
    pts[4] = [7200, -2000, 75]
    pts[5] = [12200, -2000, 60]
    pts[7, 0] -= 400
    same_xy = pts.copy()
    same_xy[[4, 5], 2] = 90
    return [
        {"name": "reference_90", "xyz": same_xy.tolist()},
        {"name": "reference_split", "xyz": pts.tolist()},
    ]


def events(label, snapshot, acts, base_acts, delay):
    u = deepcopy(snapshot[0])
    rows = []
    for k, (action, other) in enumerate(zip(acts, base_acts, strict=True)):
        require(k >= delay or action == other, "等待中提前改变了动作。")
        use = np.asarray(action)
        require(
            np.count_nonzero(use) <= 1 and not (u.outage and use.any()), "动作不合法。"
        )
        row = u.step(use)
        d = p.diagnostics(u.net, u.demand, u.c)
        direct = u.net.parent >= u.n
        loads = d["edge_flows"]
        cap = edge_capacity(capacities(u.net.ship, u.net.air, u.c), u.net.parent)
        flags = direct & (loads > 0)
        shared = cap[flags] / loads[flags] / 1e6
        rows.append(
            {
                "branch": label,
                "action_slot": u.slot - 1,
                "service_slot": u.slot,
                "action": json.dumps(action),
                "diff_vs_local": int(action != other),
                "moves": int(use.any()),
                "cost_j": float(row["cost_j"]),
                "direct": int(direct.sum()),
                "used_gateways": d["used_gateways"],
                "direct_ids": json.dumps(np.flatnonzero(direct).tolist()),
                "gateway_flows": json.dumps(loads[direct].tolist()),
                "gateway_capacity_mbps": json.dumps(
                    (cap[direct] / 1e6).round(5).tolist()
                ),
                "gateway_share_mbps": json.dumps(shared.round(5).tolist()),
                "demand_mbps": u.demand / 1e6,
                "met": int(np.count_nonzero(u.shared >= u.demand)),
                "lost": int(np.count_nonzero(u.net.owner < 0)),
                "fill": float(u.fill),
            }
        )
    return rows


def confirm(result, saved):
    for key in (
        "valid",
        "arrival",
        "selected",
        "changed_steps",
        "guide_opportunities",
        "met_boat_s",
        "lost_boat_s",
        "multi_exit_s",
        "energy_kj",
        "mean_fill",
    ):
        m = result[key]
        ok = (
            m == saved[key]
            if isinstance(m, str)
            else math.isclose(float(saved[key]), m, abs_tol=1e-7)
        )
        require(ok, f"原实验 {key} 和回放不一致，请检查运行目录、版本及权重。")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=Path("results/s11_test"))
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--run", type=Path, help="含 overload_low.json 的原结果目录")
    source.add_argument("--demo", action="store_true", help="只跑本地合成对照")
    ap.add_argument("--out", type=Path, default=Path("results/effort_audit"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    path = p.checkpoint(args.models, 11)
    require(path.is_file(), "找不到 CFPPO 权重，请用 --models 指定原模型目录。")
    c = p.config()
    seed = 300
    delay = 2
    logged = {}
    root = args.run
    trial = None
    if not args.demo:
        if root is None:
            folder = Path("results/effort_pilot")
            found = sorted(folder.glob("*/overload_low.json"))
            require(found, "没有找到历史 overload_low.json，请用 --run 指定实验目录。")
            root = found[-1].parent
        print("只读原实验", root)
        settings = read_json(root / "settings.json")
        trial = read_json(root / "overload_low.json")
        require(
            settings["mode"] == "live"
            and settings["scenario"] == "S11"
            and settings["executor"] == "A6-H1"
            and trial["effort"] == "low"
            and trial["status"] == "ok",
            "需要 S11 A6-H1 已成功返回的 low 记录。",
        )
        require(
            settings["low_sha"] == p.sha(path),
            "权重摘要不一致，请指定原实验使用的 --models 目录。",
        )
        require(
            settings["dt"] == c["dt"]
            and settings["mix"] == c["planner"]["mix"]
            and settings["window_slots"] == c["planner"]["horizon"],
            "时隙、窗口或混合系数不匹配。",
        )
        seed = settings["trace_seed"]
        delay = trial["delay_slots"]
        require(
            delay == math.ceil(trial["seconds"] / c["dt"])
            and 0 <= delay < c["planner"]["horizon"]
            and delay <= c["planner"]["timeout"],
            "延迟不一致或回复未在窗口内到达。",
        )
        with (root / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
            logged = {
                r["effort"]: r for r in csv.DictReader(f) if r["state"] == "overload"
            }
        require("low" in logged and "local" in logged, "缺少原始 local 或 low 行。")
    agent = p.make_policy(p.World(c, p.Trace(c, "S11", 0)), "cfppo")
    origin = p.load_model(path, agent, "cfppo")
    require(
        origin["seed"] == 11 and origin["episodes"] == 8,
        "需要种子 11、8 回合的原实验权重。",
    )
    agent.action_mode = "argmax"
    snap = p.collect(c, agent, seed, ["overload"])["overload"]
    start = snap[0]
    cases = [("local", [])]
    if trial is not None:
        body = p.payload(start, [], False, settings["model"])
        body["max_tokens"] = settings["max_tokens"]
        fingerprint = hashlib.sha256(
            json.dumps(body, sort_keys=True).encode()
        ).hexdigest()
        require(
            fingerprint
            == trial["state_sha"]
            == logged["low"]["state_sha"]
            == logged["local"]["state_sha"]
            and start.slot == int(logged["low"]["slot"]),
            "请求状态摘要或起点不一致，已停止。",
        )
        proposed = trial["proposals"]
        require(
            0 < len(proposed) <= 3 and len(proposed) == int(logged["low"]["shaped"]),
            "候选数不匹配。",
        )
        cases.append(("low", proposed))
        cases.extend((item["name"], [item]) for item in proposed)
    references = []
    if seed == 300 and start.slot == 55 and start.n == 8 and p.eligible(start).all():
        references = example(start)
        cases.extend((q["name"], [q]) for q in references)
    elif args.demo:
        raise SystemExit("本地未重现第 55 步，不能用此对照。")
    print(f"S11 seed {seed}，时隙 {start.slot}，等待 {delay} 步。API 请求 0 次。")
    arrival, planner = deepcopy(snap)
    for _ in range(delay):
        arrival.step(planner.act(arrival)[0])
    comparable = not arrival.outage and np.array_equal(
        p.eligible(arrival), p.eligible(start)
    )
    stats = []
    traces = []
    for label, raw in cases:
        m, actions = p.evaluate(snap, raw, delay if raw else 0)
        if label in logged:
            confirm(m, logged[label])
        if label == "local":
            baseline = m
            base_actions = actions
        trace = events(label, snap, actions, base_actions, delay)
        dt = c["dt"]
        require(
            sum(r["met"] for r in trace) * dt == m["met_boat_s"]
            and sum(r["lost"] for r in trace) * dt == m["lost_boat_s"]
            and sum(r["used_gateways"] >= 2 for r in trace) * dt == m["multi_exit_s"],
            "轨迹累计不一致。",
        )
        traces.extend(trace)
        available = p.validate(arrival, raw) if comparable and raw else []
        shown = next((q for q in available if q.name == m["selected"]), None)
        if len(raw) == 1 and available:
            shown = available[0]
        estimate = (
            round(shown.features[6] * len(start.boats)) if shown is not None else None
        )
        first = next(
            (r["service_slot"] for r in trace if r["met"] == len(start.boats)), None
        )
        moves = sum(r["moves"] for r in trace[delay:])
        stats.append(
            {
                "branch": label,
                "endpoint_met_estimate": estimate,
                "moves_after_wait": moves,
                "different_actions_vs_local": sum(r["diff_vs_local"] for r in trace),
                "first_all_met_slot": first,
                "delta_met_boat_s": m["met_boat_s"] - baseline["met_boat_s"],
                "delta_lost_boat_s": m["lost_boat_s"] - baseline["lost_boat_s"],
                "delta_fill_pp": round(
                    100 * (m["mean_fill"] - baseline["mean_fill"]), 5
                ),
                "delta_energy_kj": round(m["energy_kj"] - baseline["energy_kj"], 5),
                **m,
            }
        )
        print(
            f"{label} 采纳 {m['selected'] or '-'} 端点预计达标 {estimate if estimate is not None else '-'} 艘"
            f" | 等待后机动 {moves} 步 | 双出口 {m['multi_exit_s']} 秒 | 达标 {m['met_boat_s']} 艇秒"
            f" | 断连 {m['lost_boat_s']} 艇秒 | 满足度 {m['mean_fill']:.2%}",
            flush=True,
        )
    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "audit.csv", stats)
    write_csv(out / "slots.csv", traces)
    (out / "controls.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "slot": start.slot,
                "delay_slots": delay,
                "dt": c["dt"],
                "mix": c["planner"]["mix"],
                "model_sha": p.sha(path),
                "source": root.name if root else "demo",
                "retrospective_local_targets": references,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("结果", out.resolve())


if __name__ == "__main__":
    main()
