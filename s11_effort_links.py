"""Offline link audit of the archived S11 seed-300 overload experiment.

The height sweeps freeze the observed snapshot, including remaining lifetimes.
They test static connectivity and routing, not the feasibility of flying there.
All UAV numbers in the output are one-based.
"""

import argparse
import csv
import json
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import torch

import s11_effort_pilot as pilot
from relay.qos import forecast
from relay.radio import links
from s11_effort_audit import read_json, require, write_csv

ARCHIVE = Path("results/effort_audit/20261228_171753_628138")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_step(w, row):
    a = np.asarray(json.loads(row["action"]))
    require(
        a.shape == (w.n,)
        and a.dtype.kind in "iu"
        and (a >= 0).all()
        and (a < len(w.moves)).all()
        and np.count_nonzero(a) <= 1
        and not (w.outage and a.any()),
        "非法动作",
    )
    step = w.step(a)
    d = pilot.diagnostics(w.net, w.demand, w.c)
    direct = w.net.parent >= w.n
    require(
        int(row["action_slot"]) == step["slot"]
        and int(row["service_slot"]) == w.slot
        and int(row["met"]) == (w.shared >= w.demand).sum()
        and int(row["lost"]) == (w.net.owner < 0).sum()
        and abs(float(row["fill"]) - w.fill) < 1e-8
        and abs(float(row["cost_j"]) - step["cost_j"]) < 1e-6
        and np.flatnonzero(direct).tolist() == json.loads(row["direct_ids"])
        and d["edge_flows"][direct].tolist() == json.loads(row["gateway_flows"])
        and int(row["used_gateways"]) == d["used_gateways"],
        f"{row['branch']} 第 {w.slot} 步与档案不一致，请核对权重和场景。",
    )
    return d


def replay(root, w0):
    grouped = defaultdict(list)
    for row in read_rows(root / "slots.csv"):
        grouped[row["branch"]].append(row)
    summary = {row["branch"]: row for row in read_rows(root / "audit.csv")}
    require(
        set(grouped) == set(summary) and {"low", "reference_split"} <= set(grouped),
        "需要包含 low 与 reference_split 的完整审计结果。",
    )
    states = {}
    timeline = []
    for label, rows in grouped.items():
        w = deepcopy(w0)
        require(len(rows) == w.c["planner"]["horizon"], "时隙不完整")
        for r in rows:
            check_step(w, r)
            if label in ("low", "reference_split"):
                states[label, w.slot] = deepcopy(w)
            timeline.append(
                {
                    "branch": label,
                    "service_slot": w.slot,
                    "met": r["met"],
                    "flows": r["gateway_flows"],
                    "snr_5_ship_db": 10 * np.log10(w.net.ship[4, 0]),
                    "snr_6_5_db": 10 * np.log10(w.net.air[5, 4]),
                    "snr_8_3_db": 10 * np.log10(w.net.air[7, 2]),
                    "threshold_db": w.c["threshold_db"],
                }
            )
        totals = {
            "met_boat_s": w.c["dt"] * sum(int(r["met"]) for r in rows),
            "lost_boat_s": w.c["dt"] * sum(int(r["lost"]) for r in rows),
            "mean_fill": np.mean([float(r["fill"]) for r in rows]),
            "multi_exit_s": w.c["dt"] * sum(int(r["used_gateways"]) >= 2 for r in rows),
            "energy_kj": sum(float(r["cost_j"]) for r in rows) / 1000,
        }
        require(
            all(abs(v - float(summary[label][k])) < 1e-7 for k, v in totals.items()),
            "汇总与轨迹不一致",
        )
    return states, timeline


def count_met(w, positions):
    shape = (len(positions), w.n)
    _, shared, _ = forecast(
        links(positions, w.boats, w.wave, w.c),
        np.broadcast_to(w.alive, shape),
        np.broadcast_to(w.life, shape),
        w.c,
        balance_demand=w.demand,
    )
    return np.count_nonzero(shared >= w.demand, axis=1)


def height_scan(w):
    dz = w.c["vertical_mps"] * w.c["dt"]
    z = np.arange(w.c["lower"][2], w.c["upper"][2] + 1e-8, dz)
    grid = np.array(list(product(z, repeat=2)))
    pos = np.tile(w.x, (len(grid), 1, 1))
    pos[:, 4:6, 2] = grid
    counts = count_met(w, pos)
    current = np.isclose(grid, w.x[4:6, 2]).all(axis=1)
    require(
        current.sum() == 1 and counts[current][0] == (w.shared >= w.demand).sum(),
        "当前高度校验失败",
    )
    return grid, counts


def ablate(w, arrival):
    # Revert just one UAV at a time, holding all other endpoints fixed.
    changed = np.flatnonzero(np.linalg.norm(w.x - arrival.x, axis=1) > 1e-6)
    positions = np.tile(w.x, (len(changed), 1, 1))
    positions[np.arange(len(changed)), changed] = arrival.x[changed]
    return [
        {"reverted_uav": int(i + 1), "met": int(m)}
        for i, m in zip(changed, count_met(w, positions), strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ARCHIVE)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--out", type=Path, default=Path("results/effort_links"))
    parser.add_argument(
        "--verify-trace", action="store_true", help="允许权重文件摘要不同，仍逐步核验"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    ctrl = read_json(args.run / "controls.json")
    c = pilot.config()
    require(
        ctrl["seed"] == 300
        and ctrl["slot"] == 55
        and ctrl["dt"] == c["dt"]
        and ctrl["delay_slots"] == 2,
        "本复核仅适用于 S11 种子 300、第 55 步、两步延迟的对照。",
    )
    path = pilot.checkpoint(args.models, 11)
    require(path.is_file(), "请用 --models 指定含 cfppo.pt 的目录。")
    matches = pilot.sha(path) == ctrl["model_sha"]
    require(matches or args.verify_trace, "权重文件摘要不同，请使用原权重。")
    if not matches:
        print("注意，权重文件摘要不同。仅核验记录动作对应的轨迹，不验证策略一致性。")
    agent = pilot.make_policy(pilot.World(c, pilot.Trace(c, "S11", 0)), "cfppo")
    info = pilot.load_model(path, agent, "cfppo")
    require(
        info["seed"] == 11 and info["episodes"] == 8, "需要种子 11、8 回合的 CFPPO。"
    )
    agent.action_mode = "argmax"
    start, _ = pilot.collect(c, agent, 300, ["overload"])["overload"]
    require(start.slot == 55, "过载起点与原实验不一致。")
    states, timeline = replay(args.run, start)
    print(f"已逐步核对 {len(timeline)} 条记录。")
    sweep = []
    for (label, slot), w in states.items():
        if slot < 57:
            continue
        grid, counts = height_scan(w)
        sweep.append(
            {
                "branch": label,
                "service_slot": slot,
                "grid_size": len(grid),
                "max_met": int(counts.max()),
                "positive": int((counts > 0).sum()),
                "all_met": int((counts == len(w.boats)).sum()),
                "positive_height_pairs_m": json.dumps(grid[counts > 0].tolist()),
            }
        )
    for label in ("low", "reference_split"):
        group = [r for r in sweep if r["branch"] == label]
        print(
            label,
            "固定水平位置，有艇达标的高度组合数合计",
            sum(r["positive"] for r in group),
            "/",
            sum(r["grid_size"] for r in group),
        )
    w = states["reference_split", 77]
    require(w.met == 1, "对照在第 77 步未重现全艇达标。")
    revert = ablate(w, states["reference_split", 57])
    print("第 77 步分别退回第 57 步位置", revert)
    i, a = np.nonzero(w.mask[:, 1:])
    neighbors = np.tile(w.x, (len(i), 1, 1))
    neighbors[np.arange(len(i)), i] += w.moves[a + 1]
    met = count_met(w, neighbors)
    print(f"对照终点单机移动后零达标的静态布局 {sum(met == 0)}/{len(met)}")
    out = args.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / "links.csv", timeline)
    write_csv(out / "heights.csv", sweep)
    write_csv(out / "revert.csv", revert)
    write_csv(
        out / "neighbors.csv",
        [
            {"uav": k + 1, "action": j + 1, "met": m}
            for k, j, m in zip(i, a, met, strict=True)
        ],
    )
    print("复核目录", out.resolve())


if __name__ == "__main__":
    main()
