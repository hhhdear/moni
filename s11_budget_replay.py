"""Offline evaluation of cached budget replies under original and multiscale screening."""

import argparse
import math
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch

import s11_budget as b
import s11_llm_paths as sim
from s11_multiscale import predict, score


def multiscreen(snapshot, prefix, paths, d, base):
    planner = snapshot[0].c["planner"]
    if d >= planner["horizon"] or d > planner["timeout"]:
        return base, {"decision": "late"}
    if not paths:
        return base, {"decision": "no_plan"}
    w, p = deepcopy(snapshot)
    end = w.slot + planner["horizon"]
    pre = prefix + [sim.local_step(w, p) for _ in range(d)]
    if pre != base[: len(pre)]:
        raise ValueError("Arrival mismatch")
    if w.outage:
        return base, {"decision": "link_down"}
    ref = predict((w, p), [], d)
    reports = [predict((w, p), path, d) for path in paths]
    scores = [score(ref, r, "multi") for r in reports]
    eligible = [i for i, s in enumerate(scores) if s is not None]
    info = {"decision": "rejected", "scores": scores, "forecast": [ref, *reports]}
    if not eligible:
        return base, info
    chosen = paths[max(eligible, key=lambda i: scores[i])]
    tail, n, stop = sim.advance(w, p, chosen, end)
    rows = pre + tail
    while w.slot <= w.c["slots"]:
        rows.append(sim.local_step(w, p))
    info.update(selected=chosen, executed=n, decision=stop)
    return rows, info


def snapshot(c, agent, seed, prompt):
    w = sim.World(c, sim.Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    p = sim.Planner.for_executor(agent, "A6-H1")
    prefix = []
    while w.slot + c["planner"]["horizon"] <= c["slots"]:
        if not w.outage and (
            w.net.coverage == 0 or (sim.eligible(w).any() and sim.overloaded(w))
        ):
            break
        prefix.append(sim.local_step(w, p))
    if sim.message(w) != prompt:
        raise ValueError(f"Seed {seed} does not match the recorded prompt")
    base = sim.finish((w, p), prefix, [])[1]
    check(b.SOURCE / str(seed) / "local_run.json", base)
    return (w, p), prefix, base


def check(path, rows):
    saved = b.read(path)["slots"]
    if any(
        r[k] != s[k]
        for r, s in zip(saved, rows, strict=True)
        for k in ("action", "met", "lost")
    ):
        raise ValueError(f"Different trace: {path}")


def aggregate(rows):
    result = []
    for key in sorted({(r["group"], r["level"], r["screen"]) for r in rows}):
        g, l, screen = key
        part = [r for r in rows if (r["group"], r["level"], r["screen"]) == key]
        accepted = sum(r["accepted"] for r in part)
        valid = sum(r["status"] == "ok" for r in part)
        total = sum((r["total_tokens"] or 0) for r in part)
        value = {
            "group": g,
            "level": l,
            "screen": screen,
            "n": len(part),
            "accepted_rate": accepted / len(part),
            "accepted_given_ok": accepted / valid if valid else None,
        }
        for k in (
            "met_pct",
            "lost_boat_s",
            "blackout_s",
            "mean_fill",
            "energy_kj",
            "delta_met",
            "delta_lost",
            "screen_and_replay_s",
        ):
            value[k] = b.average(part, k)
        cost_known = all(r["total_tokens"] is not None for r in part)
        for k in ("delta_met", "delta_lost"):
            value[k + "_per_1k_tokens"] = (
                sum(r[k] for r in part) * 1000 / total if cost_known and total else None
            )
        result.append(value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--out", type=Path, default=Path("results/budget_replay"))
    parser.add_argument("--seeds", nargs="+", type=int)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--history", action="store_true", help="Verify historical B0 responses"
    )
    src.add_argument("--batch", type=Path)
    a = parser.parse_args()
    prompts = b.prompts()
    cfg = b.read((b.SOURCE if a.history else a.batch) / "settings.json")
    if a.history:
        jobs = [(1, s, "B0", l) for s in cfg["seeds"] for l in b.LEVELS]
    else:
        if cfg["prompt_sha"] != b.PROMPT_SHA or cfg["design"] != 1:
            parser.error("Unknown budget archive")
        jobs = b.schedule(cfg)
    seeds = a.seeds or cfg["seeds"]
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(cfg["seeds"]):
        parser.error("Invalid seed subset")
    torch.set_num_threads(1)
    c = sim.config()
    model = sim.checkpoint(a.models, 11)
    agent = sim.make_policy(sim.World(c, sim.Trace(c, "S11", 0)), "cfppo")
    origin = sim.load_model(model, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        parser.error("需要种子11，8回合 CFPPO")
    agent.action_mode = "argmax"
    output = a.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    sim.save(
        output / "settings.json",
        {
            "source": cfg,
            "historical": a.history,
            "seeds": seeds,
            "model_sha": sim.sha(model),
        },
    )
    print("离线回放", output.resolve(), flush=True)
    results = []
    missing = []
    if not a.history:
        available = []
        for job in jobs:
            rep, seed, g, l = job
            if seed not in seeds:
                continue
            path = b.filename(a.batch, job)
            if path.exists():
                available.append(job)
            else:
                status = (
                    "unknown" if path.with_suffix(".reserved").exists() else "pending"
                )
                missing.append(
                    {
                        "repeat": rep,
                        "seed": seed,
                        "group": g,
                        "level": l,
                        "status": status,
                    }
                )
        jobs = available
        if missing:
            b.csv_file(output / "missing.csv", missing)
            print("缺少记录，未计入回放", len(missing))
    for s in seeds:
        if not any(job[1] == s for job in jobs):
            continue
        snap, prefix, base = snapshot(c, agent, s, prompts[s])
        ref = sim.totals(base, c)
        for job in jobs:
            rep, seed, g, l = job
            if seed != s:
                continue
            body = b.payload(prompts[s], cfg["model"], g, l, cfg.get("large", 32768))
            if a.history:
                result = b.read(b.SOURCE / str(s) / (l + ".json"))
                result.update(request_sha=b.digest(result["body"]), start=None)
            else:
                result = b.read(b.filename(a.batch, job))
            row = b.item(job, body, result)
            d = math.ceil(row["seconds"] / c["dt"])
            for name, func in (("original", sim.execute), ("multi", multiscreen)):
                start = time.monotonic()
                rows, info = func(snap, prefix, result["paths"], d, base)
                elapsed = time.monotonic() - start
                if a.history and name == "original":
                    check(b.SOURCE / str(s) / (l + "_run.json"), rows)
                m = sim.totals(rows, c)
                results.append(
                    dict(
                        row,
                        screen=name,
                        delay_slots=d,
                        decision=info["decision"],
                        accepted=int(bool(info.get("selected"))),
                        screen_and_replay_s=elapsed,
                        met_pct=100
                        * m["met_boat_s"]
                        / (c["slots"] * c["dt"] * len(snap[0].boats)),
                        **m,
                        delta_met=m["met_boat_s"] - ref["met_boat_s"],
                        delta_lost=m["lost_boat_s"] - ref["lost_boat_s"],
                    )
                )
                sim.save(output / f"{s}_{rep}_{g}_{l}_{name}.json", info)
        b.csv_file(output / "paired.csv", results)
        b.csv_file(output / "summary.csv", aggregate(results))
        print(s, len(results), flush=True)


if __name__ == "__main__":
    main()
