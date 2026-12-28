"""Full S11 replay with one planning opportunity and two fixed-budget shortlists. Offline only."""

import argparse
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from relay.dual_gateway import propose
from relay.lookahead import Planner
from relay.plans import eligible
from s11_effort_audit import write_csv
from s11_effort_pilot import (
    Trace,
    World,
    checkpoint,
    config,
    load_model,
    make_policy,
    overloaded,
    run_window,
    sha,
)
from s11_physics import screen

METHODS = ("local", "physics", "screened", "diverse")


def pair_id(plan):
    """Changing the order of the two chains does not create a new pair."""
    return tuple(sorted(map(tuple, plan["proposal_chains"])))


def shortlist(pool, count):
    """Prioritize distinct chain pairs among equally good static met counts."""
    if not pool:
        return []
    heads, others, seen = [], [], set()
    for p in pool:
        key = pair_id(p)
        if p["static_met_boats"] == pool[0]["static_met_boats"] and key not in seen:
            heads.append(p)
            seen.add(key)
        else:
            others.append(p)
        if len(heads) == count:
            break
    return (heads + others)[:count]


def observe(row, diag):
    return {
        "slot": row["slot"],
        "met": round(row["qos_met"] * len(row["owner"])),
        "lost": int(np.count_nonzero(row["owner"] < 0)),
        "cost_j": float(row["cost_j"]),
        "fill": float(row["qos_fill"]),
        "gateways": int(diag["used_gateways"]),
        "backup": int(diag["backup_move"]),
        "guide_available": int("guide_changed_top" in diag),
        "wave_m": float(row["wave_m"]),
        "direct_uavs": json.dumps((np.flatnonzero(row["hops"] == 1) + 1).tolist()),
        "alive_uavs": json.dumps((np.flatnonzero(row["alive"]) + 1).tolist()),
        "action": json.dumps(row["actions"].tolist()),
    }


def local_step(w, planner):
    action, diag = planner.act(w)
    return observe(w.step(action), diag)


def totals(records, c):
    if [r["slot"] for r in records] != list(range(1, c["slots"] + 1)):
        raise ValueError("Missing or duplicate slots")
    return {
        "met_boat_s": sum(r["met"] for r in records) * c["dt"],
        "lost_boat_s": sum(r["lost"] for r in records) * c["dt"],
        "blackout_s": sum(r["lost"] == len(c["usv"]) for r in records) * c["dt"],
        "first_blackout_slot": next(
            (r["slot"] for r in records if r["lost"] == len(c["usv"])), None
        ),
        "energy_kj": round(sum(r["cost_j"] for r in records) / 1000, 6),
        "mean_fill": sum(r["fill"] for r in records) / len(records),
    }


def finish(snapshot, prefix, options):
    """One guide window. Continue locally with the same state, battery and queue."""
    w, planner = deepcopy(snapshot)
    c = w.c
    t = w.slot
    h = c["planner"]["horizon"]
    records = prefix.copy()

    def log(row, diag):
        records.append(observe(row, diag))

    window, _ = run_window(w, planner, options, c["planner"]["delay"], record=log)
    while w.slot <= c["slots"]:
        records.append(local_step(w, planner))
    # State at slot t precedes the first action. Its outcome is measured at t+1.
    for name in ("met", "lost"):
        if (
            sum(r[name] for r in records[t : t + h]) * c["dt"]
            != window[name + "_boat_s"]
        ):
            raise ValueError("Window and full episode disagree")
    metrics = {
        "selected": window["selected"],
        "arrival": window["arrival"],
        "backup_steps": sum(r["backup"] for r in records[t - 1 : t - 1 + h]),
        "window_met": window["met_boat_s"],
        "window_lost": window["lost_boat_s"],
        **totals(records, c),
    }
    return metrics, records


def experiment(c, agent, seed):
    w = World(c, Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    planner = Planner.for_executor(agent, "A6-H1")
    p = c["planner"]
    prefix = []
    while w.slot <= c["slots"]:
        if (
            w.slot + p["horizon"] <= c["slots"]
            and not w.outage
            and eligible(w).any()
            and overloaded(w)
        ):
            break
        prefix.append(local_step(w, planner))
    triggered = w.slot <= c["slots"]
    start = w.slot if triggered else None
    options = {name: [] for name in METHODS}
    report = {}
    if triggered:
        pool, stats = propose(w, return_pool=True)
        first = pool[: p["candidates"]]
        varied = shortlist(pool, p["candidates"])
        report = {"stats": stats, "shortlists": {}}
        options["physics"] = first
        for method, plans in (("screened", first), ("diverse", varied)):
            options[method], projected = screen((w, planner), plans, p["delay"])
            report["shortlists"][method] = {"plans": plans, "frozen": projected}
        base, base_records = finish((w, planner), prefix, [])
    else:
        base_records = prefix
        base = {
            "selected": "",
            "arrival": "no_window",
            "backup_steps": None,
            "window_met": None,
            "window_lost": None,
            **totals(prefix, c),
        }
    summaries = []
    slots = []
    for name in METHODS:
        if options[name]:
            result, records = finish((w, planner), prefix, options[name])
            arrival_index = start - 1 + p["delay"]
            if records[:arrival_index] != base_records[:arrival_index]:
                raise ValueError("Before-arrival divergence")
        else:
            result, records = base, base_records
        slots.extend({"branch": name, **r} for r in records)
        candidates = (
            report["shortlists"][name]["plans"]
            if triggered and name in ("screened", "diverse")
            else options[name]
        )
        summaries.append(
            {
                "seed": seed,
                "branch": name,
                "trigger": start,
                "trigger_eligible": int(eligible(w).sum()) if triggered else None,
                "chain_pairs": len(set(map(pair_id, candidates))),
                "evaluated": report["stats"]["evaluated"]
                if triggered and name != "local"
                else 0,
                "trials": len(candidates) if name in ("screened", "diverse") else 0,
                **result,
                "delta_met": result["met_boat_s"] - base["met_boat_s"],
                "delta_lost": result["lost_boat_s"] - base["lost_boat_s"],
                "delta_energy_kj": round(result["energy_kj"] - base["energy_kj"], 6),
            }
        )
    return summaries, slots, report


def setup(description, folder):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(801, 811)))
    parser.add_argument("--out", type=Path, default=Path("results") / folder)
    a = parser.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or any(
        s < 0 or 11 <= s <= 18 for s in a.seeds
    ):
        parser.error("使用互异的非负评估种子，排除训练种子 11–18")
    path = checkpoint(a.models, 11)
    if not path.is_file():
        parser.error("用 --models 指定含 cfppo.pt 的目录")
    torch.set_num_threads(1)
    c = config()
    agent = make_policy(World(c, Trace(c, "S11", 0)), "cfppo")
    origin = load_model(path, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        parser.error("需要训练种子 11、8 回合的 CFPPO")
    agent.action_mode = "argmax"
    dest = a.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True, exist_ok=False)
    print("结果目录", dest.resolve(), "API 请求 0 次", flush=True)
    settings = {
        "scenario": "S11",
        "executor": "A6-H1",
        "seeds": a.seeds,
        "model_sha": sha(path),
        "configuration": c,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (dest / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    return c, agent, a.seeds, dest


def main():
    c, agent, seeds, dest = setup(__doc__, "s11_mission")
    summary = []
    for seed in seeds:
        rows, slots, details = experiment(c, agent, seed)
        sub = dest / str(seed)
        sub.mkdir()
        (sub / "plans.json").write_text(
            json.dumps(details, indent=2, allow_nan=False), encoding="utf-8"
        )
        write_csv(sub / "slots.csv", slots)
        write_csv(sub / "summary.csv", rows)
        summary.extend(rows)
        for r in rows:
            print(
                f"{seed} {r['branch']:9s} 触发 {r['trigger'] or '-'} 全程达标 {r['met_boat_s']} 艇秒 断连 {r['lost_boat_s']} 艇秒",
                flush=True,
            )
    write_csv(dest / "summary.csv", summary)


if __name__ == "__main__":
    main()
