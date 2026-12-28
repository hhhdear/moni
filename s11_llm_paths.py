"""Paired S11 multi-step planning, optional physical feedback and measured API delays."""

import argparse
import csv
import json
import math
import os
import random
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from relay.dual_gateway import propose
from relay.lookahead import Planner, frozen_world
from relay.plans import eligible
from relay.provider import model_id_arg
from relay.radio import snr
from relay.routing import diagnostics
from s11_effort_pilot import (
    LEVELS,
    MODEL,
    Trace,
    World,
    checkpoint,
    config,
    load_model,
    make_policy,
    overloaded,
    query,
    sha,
)
from s11_mission import finish, local_step, observe, totals
from s11_physics import screen
from s11_recovery import probe, replay


def parse_paths(raw, n):
    """Reject whole malformed paths, never silently shorten a maneuver."""
    valid = []
    if not isinstance(raw, list):
        return []
    for path in raw[:3]:
        if not isinstance(path, list) or not 1 <= len(path) <= 60:
            continue
        if not all(
            isinstance(x, list)
            and len(x) == 3
            and all(type(k) is int for k in x)
            and 1 <= x[0] <= n
            and 1 <= x[1] <= 10
            and 1 <= x[2] <= 60
            for x in path
        ):
            continue
        if sum(x[2] for x in path) <= 60 and path not in valid:
            valid.append(path)
    return valid


def message(w):
    def margin(s):
        return (
            (10 * np.log10(np.maximum(s, 1e-12)) - w.c["threshold_db"])
            .round(2)
            .tolist()
        )

    state = {
        "uav_xyz": w.x.round(2).tolist(),
        "usv_xyz": w.boats.round(2).tolist(),
        "ship_xyz": w.c["ships"],
        "bounds": [w.c["lower"], w.c["upper"]],
        "safe_m": w.c["safe"],
        "alive": w.alive.tolist(),
        "remaining_slots": w.life.round(1).tolist(),
        "hops_to_ship": w.net.hops.tolist(),
        "ship_margin_db": margin(w.net.ship),
        "air_margin_db": margin(w.net.air),
        "boat_to_uav_margin_db": margin(
            snr(w.boats[:, None, :], w.x[None, :, :], w.wave, w.c, True)
        ),
        "legal_actions": [np.flatnonzero(row).tolist() for row in w.mask],
        "wave_m": float(w.wave),
        "demand_mbps": w.demand / 1e6,
        "received_mbps": (w.shared / 1e6).round(3).tolist(),
        "action_dxyz": w.moves.round(3).tolist(),
        "dt_s": w.c["dt"],
    }
    return [
        {
            "role": "system",
            "content": """Plan maritime UAV relay maneuvers in simulation.
Return only JSON {"plans":[[[uav_id,action_id,repeat],...],...]}.
Give 1-3 distinct paths. Each segment moves ONE live UAV for repeat consecutive slots,
all others hover. Positive integers only, UAV IDs start at 1, action IDs 1..10 index
action_dxyz (0 is hover, excluded). Total repeats per path <=60. Local policy resumes
after each path. Margin >=0 means usable link. Hops 0 is disconnected. Sea reflection
makes altitude important. Prioritize minimizing disconnected boat-seconds, then maximize
boats meeting demand over 60 slots. Reconnect broken chains or relieve a shared bottleneck.
Protect handovers before battery expiry. No explanations.""",
        },
        {"role": "user", "content": json.dumps(state, allow_nan=False)},
    ]


def advance(w, planner, path, end):
    """Mutate only this branch. Abort a stale or unsafe suffix and return to local."""
    records = []
    state = (w.wave, tuple(w.alive))
    stop = "complete"
    count = 0
    for u, a, k in path:
        move = np.zeros(w.n, int)
        move[u - 1] = a
        for _ in range(k):
            if w.slot >= end or w.slot >= w.c["slots"]:
                stop = "insufficient_time"
            elif w.outage or state != (w.wave, tuple(w.alive)):
                stop = "state_changed"
            elif not w.mask[u - 1, a]:
                stop = "illegal_move"
            if stop != "complete":
                break
            diag = diagnostics(w.net, w.demand, w.c)
            diag["backup_move"] = False
            records.append(observe(w.step(move), diag))
            planner.pending.clear()
            planner.last = None
            count += 1
        if stop != "complete":
            break
    while w.slot <= end:
        records.append(local_step(w, planner))
    return records, count, stop


def rank(snapshot, paths, end):
    """Predict only with present external conditions. Include service after last move."""
    w, p = snapshot
    report = []
    for path in [[], *paths]:
        rows, n, stop = advance(frozen_world(w), deepcopy(p), path, end)
        service = rows[1:]
        report.append(
            {
                "path": path,
                "stop": stop,
                "steps": n,
                "lost_boat_s": sum(r["lost"] for r in service) * w.c["dt"],
                "met_boat_s": sum(r["met"] for r in service) * w.c["dt"],
                "energy_j": sum(r["cost_j"] for r in rows[:-1]),
                "first_full_step": next(
                    (i for i, r in enumerate(service, 1) if not r["lost"]), None
                ),
                "final_gateways": rows[-1]["gateways"],
            }
        )

    def score(r):
        return (-r["lost_boat_s"], r["met_boat_s"])

    usable = [
        r for r in report[1:] if r["stop"] == "complete" and score(r) > score(report[0])
    ]
    best = max(usable, key=lambda r: (score(r), -r["energy_j"]), default=report[0])
    return best["path"], report


def execute(snap, prefix, paths, delay, base):
    w, p = deepcopy(snap)
    end = w.slot + w.c["planner"]["horizon"]
    if delay >= w.c["planner"]["horizon"] or delay > w.c["planner"]["timeout"]:
        return base, {"decision": "late"}
    if not paths:
        return base, {"decision": "no_plan"}
    rows = prefix.copy()
    for _ in range(delay):
        rows.append(local_step(w, p))
    if rows != base[: len(rows)]:
        raise RuntimeError("Pre-arrival mismatch")
    if w.outage:
        return base, {"decision": "link_down"}
    best, report = rank((w, p), paths, end)
    if not best:
        return base, {"decision": "rejected", "forecast": report}
    tail, n, stop = advance(w, p, best, end)
    rows.extend(tail)
    while w.slot <= w.c["slots"]:
        rows.append(local_step(w, p))
    return rows, {"decision": stop, "selected": best, "executed": n, "forecast": report}


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    tmp.replace(path)


def ask(a, dest, tag, level, messages):
    body = {
        "model": a.model,
        "reasoning_effort": level,
        "messages": messages,
        "max_tokens": a.max_tokens,
        "temperature": 0.2,
    }
    file = dest / (tag + ".json")
    if file.exists():
        record = json.loads(file.read_text(encoding="utf8"))
        if record["body"] != body:
            raise ValueError("请求配置有变化，请换新目录")
        paths = record["paths"]
        if paths != parse_paths(paths, 8) or (
            file.with_suffix(".reserved").exists() != a.live
        ):
            raise ValueError("请求缓存异常，请检查结果目录")
        return paths, record["meta"]
    if not a.live:
        paths, meta = [[[1, 9, 1]]], {"status": "offline_fixture", "seconds": 0}
    else:
        # Reserve a call before sending. A crash never silently bills it twice.
        if len(list(a.out.glob("*/*.reserved"))) >= a.max_calls:
            raise RuntimeError("已达到调用上限")
        file.with_suffix(".reserved").touch(exist_ok=False)
        print("请求", dest.name, tag, flush=True)
        paths, meta = query(body, 8, a.timeout, parse=parse_paths, invalid="bad_path")
    save(file, {"body": body, "paths": paths, "meta": meta})
    return paths, meta


def run_seed(a, c, agent, seed, dest):
    w = World(c, Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    p = Planner.for_executor(agent, "A6-H1")
    prefix = []
    h = c["planner"]["horizon"]
    while w.slot <= c["slots"]:
        if (
            w.slot + h <= c["slots"]
            and not w.outage
            and (w.net.coverage == 0 or (eligible(w).any() and overloaded(w)))
        ):
            break
        prefix.append(local_step(w, p))
    results = []
    triggered = w.slot <= c["slots"]
    event = ("blackout" if w.net.coverage == 0 else "overload") if triggered else "none"
    snap = (w, p)
    base = finish(snap, prefix, [])[1] if triggered else prefix
    ref = totals(base, c)

    def record(branch, rows, info, meta=None, delay=0):
        m = totals(rows, c)
        m["met_pct"] = 100 * m["met_boat_s"] / (len(w.boats) * c["slots"] * c["dt"])
        if event == "blackout":
            m["first_full_s"] = next(
                (
                    i * c["dt"]
                    for i, r in enumerate(rows[len(prefix) :])
                    if not r["lost"]
                ),
                None,
            )
        save(dest / (branch + "_run.json"), {"info": info, "slots": rows})
        results.append(
            dict(
                seed=seed,
                event=event,
                slot=w.slot if triggered else None,
                branch=branch,
                decision=info["decision"],
                executed=info.get("executed"),
                delay_slots=delay,
                **m,
                delta_met=m["met_boat_s"] - ref["met_boat_s"],
                delta_lost=m["lost_boat_s"] - ref["lost_boat_s"],
                **(meta or {}),
            )
        )
        print(
            seed,
            branch,
            info["decision"],
            (meta or {}).get("feedback_status", (meta or {}).get("status", "")),
            "达标",
            m["met_boat_s"],
            "断连",
            m["lost_boat_s"],
            flush=True,
        )

    record("local", base, {"decision": "local"})
    if triggered:
        d = c["planner"]["delay"]
        if event == "blackout":
            moves, info = probe(w)
            rows, n = replay(snap, prefix, moves, d)
            record(
                "recovery",
                rows,
                dict(decision="move" if n else "local", executed=n, **info),
                delay=d,
            )
        else:
            plans, _ = propose(w)
            chosen, forecast = screen(snap, plans, d)
            summary, rows = finish(snap, prefix, chosen)
            record(
                "screened",
                rows,
                {"decision": summary["selected"] or "local", "forecast": forecast},
                delay=d,
            )
    levels = list(a.levels)
    random.Random(seed).shuffle(levels)
    for level in levels:
        if not triggered:
            record(level, base, {"decision": "no_event"})
            if a.reflect:
                record(level + "_feedback", base, {"decision": "no_event"})
            continue
        messages = message(w)
        paths, m = ask(a, dest, level, level, messages)
        delay = math.ceil(m["seconds"] / c["dt"]) if a.live else c["planner"]["delay"]
        rows, info = execute(snap, prefix, paths, delay, base)
        meta = dict(m, calls=int(a.live), valid_paths=len(paths))
        record(level, rows, info, meta, delay)
        if not a.reflect:
            continue
        if not paths or delay >= min(h, c["planner"]["timeout"]):
            record(
                level + "_feedback",
                rows,
                dict(info, feedback="skipped"),
                dict(meta, feedback_status="skipped"),
                delay,
            )
            continue
        # Never feed actual future trial outcomes or the physical baseline to the model.
        start = time.monotonic()
        _, forecast = rank(snap, paths, w.slot + h)
        timing = dest / (level + "_timing.json")
        if not timing.exists():
            save(timing, time.monotonic() - start)
        elapsed = json.loads(timing.read_text())
        follow = messages + [
            {"role": "assistant", "content": json.dumps({"plans": paths})},
            {
                "role": "user",
                "content": "Frozen physical trials from initial observation. Empty path is local. Fix failures or improve the best. Return same JSON schema. "
                + json.dumps(forecast),
            },
        ]
        revised, m2 = ask(a, dest, level + "_revision", level, follow)
        seconds = m["seconds"] + m2["seconds"] + elapsed
        delay = math.ceil(seconds / c["dt"]) if a.live else 2 * c["planner"]["delay"]
        combined = dict(
            meta,
            feedback_status=m2["status"],
            calls=2 * int(a.live),
            seconds=seconds,
            feedback_seconds=elapsed,
            revised_paths=len(revised),
        )
        for key in (
            "total_tokens",
            "completion_tokens",
            "reasoning_tokens",
            "prompt_tokens",
        ):
            combined[key] = m[key] + m2[key] if key in m and key in m2 else None
        rows, info = execute(snap, prefix, revised or paths, delay, base)
        record(level + "_feedback", rows, info, combined, delay)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[807, 808])
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--reflect", action="store_true")
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--model", type=model_id_arg, default=MODEL)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args(argv)
    limit = len(a.seeds) * len(a.levels) * (1 + int(a.reflect))
    if len(set(a.seeds)) != len(a.seeds) or any(
        s < 0 or 11 <= s <= 18 for s in a.seeds
    ):
        parser.error("种子须互异、非负且排除训练种子 11–18")
    if len(set(a.levels)) != len(a.levels) or min(a.timeout, a.max_tokens) <= 0:
        parser.error("档位不可重复，超时及输出上限须为正")
    if a.live:
        if a.max_calls < limit:
            parser.error(f"本组最多需要 {limit} 次，请缩小实验或显式授权预算")
        key = os.getenv("TONGJI_API_KEY", "").strip()
        if (
            not key
            or not key.isascii()
            or not key.isprintable()
            or any(k.isspace() for k in key)
        ):
            parser.error("请在本机配置 TONGJI_API_KEY")
    elif a.max_calls:
        parser.error("真实请求需要 --live")
    torch.set_num_threads(1)
    c = config()
    path = checkpoint(a.models, 11)
    if not path.is_file():
        parser.error("用 --models 指定含 cfppo.pt 的目录")
    agent = make_policy(World(c, Trace(c, "S11", 0)), "cfppo")
    origin = load_model(path, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        parser.error("需要训练种子11，8回合 CFPPO")
    agent.action_mode = "argmax"
    if not a.out:
        a.out = Path("results/llm_paths") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    settings = dict(
        vars(a),
        configuration=c,
        model_sha=sha(path),
        script_sha=sha(Path(__file__)),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    for key in ("models", "out"):
        del settings[key]
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "settings.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf8")) != settings:
            parser.error("目录配置不同，请改用新的 --out")
        for marker in a.out.glob("*/*.reserved"):
            if not marker.with_suffix(".json").exists():
                parser.error(
                    f"{marker} 的请求状态未知，未重复扣费。请另开目录仅补跑缺少的种子和档位"
                )
    elif any(a.out.iterdir()):
        parser.error("请选择空目录")
    else:
        save(manifest, settings)
    print("目录", a.out.resolve(), "最多请求", limit if a.live else 0, flush=True)
    results = []
    for seed in a.seeds:
        dest = a.out / str(seed)
        dest.mkdir(exist_ok=True)
        results.extend(run_seed(a, c, agent, seed, dest))
        fields = list(dict.fromkeys(k for r in results for k in r))
        tmp = a.out / "summary.tmp"
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(results)
        try:
            tmp.replace(a.out / "summary.csv")
        except PermissionError:
            alt = a.out / f"summary_until_{seed}.csv"
            tmp.replace(alt)
            print("summary.csv 被占用，最新汇总另存到", alt, flush=True)


if __name__ == "__main__":
    main()
