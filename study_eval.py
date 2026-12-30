"""Offline validation and paired first-relay interventions. No provider."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache

import numpy as np
import torch

import full_baselines as fb
from full_baselines import ex, io, sim, st
from study_train import EP, KINDS, ROOT, SEEDS

VALID = range(3201, 3207)
TEST = range(3301, 3313)
CONDITIONS = (("clean", 0), ("moving", 1), ("static", 2))
STRESS = (("moving", 1), ("static", 2), ("moving", 2))
WINDOWS = (10, 60, 120)


@lru_cache(None)
def model(kind, seed, ep):
    torch.set_num_threads(1)
    c = sim.config()
    policy = sim.make_policy(st.world(c, 0), kind)
    path = ROOT / kind / str(seed) / f"ep{ep}.pt"
    meta = sim.load_model(path, policy, kind)
    if meta["episodes"] != ep or meta["seed"] != seed:
        raise ValueError(path)
    policy.eval().requires_grad_(False)
    policy.action_mode = "argmax"
    return policy


def simulate(w, p, first=None, limit=None):
    """Repeat until first actionable choice, or continue from that slot."""
    rows, history, moves = [], [], []
    ready = w.slot
    origin = position = arrival = None
    end = min(w.c["slots"] + 1, w.slot + limit) if limit else w.c["slots"] + 1
    seek = first is None
    while w.slot < end:
        if "cochannel" in w.c:
            history = (history + [np.array(w.c["cochannel"]["xyz"])])[-6:]
        state = (w.wave, tuple(w.alive))
        if moves and (
            state != origin
            or w.outage
            or w.net.coverage
            or not np.array_equal(position, w.x)
        ):
            moves = []
        if not moves and w.slot >= ready and not w.net.coverage and not w.outage:
            if seek:
                options = ex.rescues(w)
                if len(options) >= 2:
                    return rows, history, options
                moves = options[0] if options else []
            elif first is not None:
                moves, first = list(first), None
            else:
                moves = ex.reconnect(w)
            ready = w.slot + w.c["planner"]["window"]
            arrival = w.slot + w.c["planner"]["delay"]
            origin, position = state, w.x.copy()
        if moves and w.slot >= arrival and not w.mask[np.arange(w.n), moves[0]].all():
            moves = []
        if moves and w.slot >= arrival:
            rows.append(
                sim.observe(
                    w.step(moves.pop(0)), {"used_gateways": 0, "backup_move": False}
                )
            )
            p.pending.clear()
            p.last = None
            position = w.x.copy()
        else:
            rows.append(sim.local_step(w, p))
    return rows, history, []


def rank(row):
    return (row["lost_boat_s"], -row["met_boat_s"], row["energy_kj"])


def score(rows, dt):
    return {
        "lost_boat_s": dt * sum(r["lost"] for r in rows),
        "met_boat_s": dt * sum(r["met"] for r in rows),
        "energy_kj": sum(r["cost_j"] for r in rows) / 1000,
    }


def roles(w, agent, describe=None):
    p = sim.Planner.for_executor(agent, "A6-H1")
    prefix, history, options = simulate(w, p)
    if not options:
        return {
            "slot": 0,
            "picks": {str(h): 0 for h in WINDOWS},
            "candidates": [{"uav": None, "actual": sim.totals(prefix, w.c)}],
        }
    # Forecast from current observations only. Repeat remains active after intervention.
    frozen = fb.forecast_world(sim.frozen_world(w), history, True)
    frozen.c = dict(w.c)
    candidates = []
    for seq in options:
        trial, _, _ = simulate(*deepcopy((frozen, p)), first=seq, limit=max(WINDOWS))
        candidates.append(
            {
                "uav": int(seq[0].argmax()) + 1,
                "action": int(seq[0].max()),
                "steps": len(seq),
                **({"features": describe(w, seq)} if describe else {}),
                "forecast": {str(h): score(trial[:h], w.c["dt"]) for h in WINDOWS},
            }
        )
    picks = {
        str(h): min(
            range(len(options)), key=lambda i: rank(candidates[i]["forecast"][str(h)])
        )
        for h in WINDOWS
    }
    for opt, seq in zip(candidates, options):
        actual, _, _ = simulate(*deepcopy((w, p)), first=seq)
        opt["actual"] = sim.totals(prefix + actual, w.c)
    return {"slot": w.slot, "picks": picks, "candidates": candidates}


def jobs(stage):
    if stage == "roles":
        return [
            ("cfppo", s, 64, env, m, v)
            for s in SEEDS
            for env in TEST
            for m, v in STRESS
        ]
    return [
        (k, s, e, env, m, v)
        for k in KINDS
        for s in SEEDS
        for e in EP
        for env in VALID
        for m, v in CONDITIONS
    ]


def run(item):
    stage, job = item
    k, s, e, env, mode, scale = job
    path = ROOT / stage / ("_".join(map(str, job)) + ".json")
    sha = sim.sha(ROOT / k / str(s) / f"ep{e}.pt")
    if path.exists():
        record = io.read(path)
        if record["sha"] != sha or record["job"] != list(job):
            raise ValueError(path)
        return record
    policy = model(k, s, e)
    c = sim.config()
    w = fb.ocean(c, env, mode, scale, fb.reference(c))
    if stage == "roles":
        data = roles(w, policy)
    else:
        data = fb.base(w, k, policy)
    record = {"job": list(job), "sha": sha, "data": data}
    sim.save(path, record)
    return record


def flatten(record, stage):
    keys = ("kind", "train", "ep", "env", "mode", "scale")
    base = dict(zip(keys, record["job"]))
    data = record["data"]
    if stage == "roles":
        candidates = data["candidates"]
        actual = [r["actual"] for r in candidates]
        choices = {
            "repeat": 0,
            **data["picks"],
            "oracle": min(range(len(actual)), key=lambda i: rank(actual[i])),
        }
        for method, idx in choices.items():
            yield dict(
                **base,
                method=method,
                slot=data["slot"],
                options=len(actual) if data["slot"] else 0,
                idx=idx,
                uav=candidates[idx]["uav"],
                **actual[idx],
            )
    else:
        yield dict(**base, **data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["roles", "validation"])
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    stage = args.stage
    (ROOT / stage).mkdir(parents=True, exist_ok=True)
    tasks = jobs(stage)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, record in enumerate(pool.map(run, [(stage, t) for t in tasks]), 1):
            rows.extend(flatten(record, stage))
            print(stage, i, len(tasks), record["job"], flush=True)
    with (ROOT / f"{stage}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
