"""Offline paired S11 replay of archived Tongji paths. No provider calls."""

import argparse
import csv
import json
import math
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import s11_llm_paths as sim

ROOTS = ("llm_paths_overload_v1", "llm_paths_blackout")
HORIZONS = (10, 60, 120)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def windows(rows, dt):
    # rows[0] precedes the first movement.
    return [
        {
            "steps": h,
            "lost": sum(r["lost"] for r in rows[1 : h + 1]) * dt,
            "met": sum(r["met"] for r in rows[1 : h + 1]) * dt,
            "energy": sum(r["cost_j"] for r in rows[:h]),
        }
        for h in HORIZONS
        if h < len(rows)
    ]


def predict(snapshot, path, delay):
    w, planner = snapshot
    start = w.slot
    deadline = w.c["planner"]["horizon"] - delay
    if sum(k for _, _, k in path) > deadline:
        return {"stop": "insufficient_time"}
    end = min(start + HORIZONS[-1], w.c["slots"])
    u = sim.frozen_world(w)
    p = deepcopy(planner)
    # Share the first 59 service slots. At offset 60 the scenarios can diverge.
    rows, _, stop = sim.advance(u, p, path, min(start + 59, end))
    if stop != "complete":
        return {"stop": stop}
    scenarios = {}
    for name in ("hold", "calm"):
        trail = rows
        if end >= start + 60:
            v, q = deepcopy((u, p))
            if name == "calm":
                v.trace.wave = v.trace.wave.copy()
                v.trace.wave[v.slot - 1 :] = 0.2
                v.refresh()
            trail = rows + [sim.local_step(v, q) for _ in range(end - v.slot + 1)]
        scenarios[name] = windows(trail, w.c["dt"])
    return {"stop": stop, "scenarios": scenarios}


def score(base, test, mode):
    """Every checked horizon must preserve connectivity relative to local."""
    if test["stop"] != "complete":
        return None
    gains = []
    for name in ("hold",) if mode == "hold" else ("hold", "calm"):
        for a, b in zip(base["scenarios"][name], test["scenarios"][name], strict=True):
            if b["lost"] > a["lost"]:
                return None
            gains.append(
                (
                    (a["lost"] - b["lost"]) / a["steps"],
                    (b["met"] - a["met"]) / a["steps"],
                    (a["energy"] - b["energy"]) / a["steps"],
                )
            )
    value = tuple(sum(col) / len(col) for col in zip(*gains, strict=True))
    return value if value[:2] > (0, 0) else None


def pool(first, second, incumbent):
    # Retain the first winner, then fill a three-path budget with new proposals.
    result = []
    for path in [incumbent, *second, *first]:
        if path and path not in result:
            result.append(path)
    return result[:3]


def load_reply(folder, tag, model, prompt):
    data = read(folder / (tag + ".json"))
    body = data["body"]
    if (
        body["model"] != model
        or body["reasoning_effort"] != tag.split("_")[0]
        or body["messages"][:2] != prompt
        or sim.parse_paths(data["paths"], 8) != data["paths"]
    ):
        raise ValueError(f"Archive mismatch {folder}/{tag}")
    return data["paths"], data["meta"]


def trial(c, agent, seed, root, settings, dest):
    folder = root / str(seed)
    w = sim.World(c, sim.Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    planner = sim.Planner.for_executor(agent, "A6-H1")
    h = c["planner"]["horizon"]
    prefix = []
    while w.slot + h <= c["slots"]:
        if not w.outage and (
            w.net.coverage == 0 or (sim.eligible(w).any() and sim.overloaded(w))
        ):
            break
        prefix.append(sim.local_step(w, planner))
    else:
        raise ValueError(f"No matching event for {seed}")
    prompt = sim.message(w)
    event = "blackout" if not w.net.coverage else "overload"
    snapshots = {}
    forecasts = {}
    results = []
    audit = []
    decisions = []

    def arrival(d):
        if d not in snapshots:
            u, p = deepcopy((w, planner))
            pre = prefix + [sim.local_step(u, p) for _ in range(d)]
            snapshots[d] = ((u, p), pre)
        return snapshots[d]

    def choose(paths, d, mode):
        if not paths or d >= h or d > c["planner"]["timeout"]:
            return []
        snap, _ = arrival(d)
        if snap[0].outage:
            return []
        best = []
        value = None
        for path in [[], *paths]:
            key = (d, json.dumps(path))
            if key not in forecasts:
                clock = time.perf_counter()
                result = predict(snap, path, d)
                audit.append(
                    {
                        "delay": d,
                        "path": path,
                        "seconds": time.perf_counter() - clock,
                        **result,
                    }
                )
                forecasts[key] = result
            if not path:
                base = forecasts[key]
                continue
            s = score(base, forecasts[key], mode)
            if s is not None and (value is None or s > value):
                best, value = path, s
        return best

    def add(level, method, path, d, meta, calls, paths):
        decisions.append((level, method, path, d, meta, calls, paths))

    replies = {
        level: load_reply(folder, level, settings["model"], prompt)
        for level in settings["levels"]
    }
    # Offline ablation only. The online choice never observes another arm's delay.
    matched = max(
        math.ceil(replies[k][1]["seconds"] / c["dt"]) for k in ("low", "high")
    )
    for level, (first, m) in replies.items():
        delay = math.ceil(m["seconds"] / c["dt"])
        best = choose(first, delay, "multi")
        add(level, "hold", choose(first, delay, "hold"), delay, m, 1, first)
        add(level, "multi", best, delay, m, 1, first)
        if level in ("low", "high"):
            add(level, "matched", choose(first, matched, "multi"), matched, m, 1, first)
        if not settings["reflect"]:
            continue
        revised = []
        spent = m
        d = delay
        calls = 1
        if first and delay < min(h, c["planner"]["timeout"]):
            revised, m2 = load_reply(
                folder, level + "_revision", settings["model"], prompt
            )
            seconds = (
                m["seconds"] + m2["seconds"] + read(folder / (level + "_timing.json"))
            )
            spent = {
                "seconds": seconds,
                "status": m2["status"],
                "total_tokens": m["total_tokens"] + m2["total_tokens"]
                if "total_tokens" in m and "total_tokens" in m2
                else None,
            }
            d = math.ceil(seconds / c["dt"])
            calls = 2
        replace = revised or first
        retained = pool(first, revised, best)
        add(level, "replace", choose(replace, d, "multi"), d, spent, calls, replace)
        winner = choose(retained, d, "multi")
        add(level, "retain", winner, d, spent, calls, retained)
        if best:
            add(level, "early_stop", best, delay, m, 1, first)
        else:
            add(level, "early_stop", winner, d, spent, calls, retained)
    # No observed post-decision service is used above. Evaluate on actual trajectories now.
    base = sim.finish((w, planner), prefix, [])[1]

    def check(rows, file):
        saved = read(folder / file)["slots"]
        if any(
            a[k] != b[k]
            for a, b in zip(rows, saved, strict=True)
            for k in ("action", "met", "lost")
        ):
            raise ValueError(f"Cannot reproduce {seed}/{file}")

    check(base, "local_run.json")
    ref = sim.totals(base, c)
    runs = {}

    def emit(level, method, path, d, meta, calls, paths, rows, stop):
        metrics = sim.totals(rows, c)
        results.append(
            {
                "seed": seed,
                "event": event,
                "trigger": w.slot,
                "level": level,
                "method": method,
                "source_status": meta.get("status"),
                "calls": calls,
                "tokens": meta.get("total_tokens"),
                "seconds": meta.get("seconds"),
                "delay_slots": d,
                "offered": len(paths),
                "path": json.dumps(path),
                "execution": stop,
                **metrics,
                "delta_met": metrics["met_boat_s"] - ref["met_boat_s"],
                "delta_lost": metrics["lost_boat_s"] - ref["lost_boat_s"],
            }
        )

    emit("local", "local", [], 0, {}, 0, [], base, "local")
    physical = "recovery" if event == "blackout" else "screened"
    control = read(folder / (physical + "_run.json"))
    emit(
        "physical",
        physical,
        [],
        c["planner"]["delay"],
        {},
        0,
        [],
        control["slots"],
        control["info"]["decision"],
    )
    for level, method, path, d, meta, calls, paths in decisions:
        key = (d, json.dumps(path))
        if not path:
            rows, stop = base, "local"
        else:
            if key not in runs:
                (u, p), pre = deepcopy(arrival(d))
                tail, _, stop = sim.advance(u, p, path, w.slot + h)
                rows = pre + tail
                while u.slot <= c["slots"]:
                    rows.append(sim.local_step(u, p))
                runs[key] = (rows, stop)
            rows, stop = runs[key]
        emit(level, method, path, d, meta, calls, paths, rows, stop)
        if method in ("multi", "replace"):
            tag = level + ("_feedback" if method == "replace" else "")
            old = read(folder / (tag + "_run.json"))
            emit(
                level,
                "v1" if method == "multi" else "v1_feedback",
                old["info"].get("selected", []),
                d,
                meta,
                calls,
                paths,
                old["slots"],
                old["info"]["decision"],
            )
    sim.save(dest / f"{seed}.json", {"trials": audit, "decisions": decisions})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--archive", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/s11_multiscale"))
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument(
        "--batch", type=Path, help="Single live s11_llm_paths output directory"
    )
    a = parser.parse_args()
    torch.set_num_threads(1)
    c = sim.config()
    model = sim.checkpoint(a.models, 11)
    if not model.is_file():
        parser.error("用 --models 指定含 cfppo.pt 的目录")
    agent = sim.make_policy(sim.World(c, sim.Trace(c, "S11", 0)), "cfppo")
    origin = sim.load_model(model, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        parser.error("需要种子11、8回合的 CFPPO")
    agent.action_mode = "argmax"
    cases = {}
    sources = (
        {a.batch.name: a.batch}
        if a.batch
        else {name: a.archive / name for name in ROOTS}
    )
    for root in sources.values():
        settings = read(root / "settings.json")
        if settings["configuration"] != c or not settings["live"]:
            parser.error(f"档案配置不一致 {root}")
        if not {"low", "high"} <= set(settings["levels"]):
            parser.error("配对延迟对照需要 low 和 high")
        for seed in settings["seeds"]:
            cases[seed] = (root, settings)
    seeds = a.seeds or list(cases)
    if len(set(seeds)) != len(seeds) or not set(seeds) <= cases.keys():
        parser.error(f"请选择不重复的档案种子 {list(cases)}")
    dest = a.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    print("离线回放，API 调用 0 次", dest.resolve(), flush=True)
    sim.save(
        dest / "settings.json",
        {
            "seeds": seeds,
            "model_sha": sim.sha(model),
            "configuration": c,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "horizons": HORIZONS,
            "script_sha": sim.sha(Path(__file__)),
            "archive_weights": {
                n: read(root / "settings.json")["model_sha"]
                for n, root in sources.items()
            },
            "archives": {
                n: sim.sha(root / "settings.json") for n, root in sources.items()
            },
        },
    )
    with (dest / "summary.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = None
        for seed in seeds:
            print("运行", seed, flush=True)
            rows = trial(c, agent, seed, *cases[seed], dest)
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            for r in rows:
                if r["method"] in ("multi", "retain", "early_stop"):
                    print(
                        seed,
                        r["level"],
                        r["method"],
                        r["delta_met"],
                        r["delta_lost"],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
