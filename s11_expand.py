"""Paired offline topology and forecast-horizon experiment."""

import argparse
import time
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch

import s11_macro as mac
from relay.recovery import reconnect
from relay.resilience import reference
from s11_macro import io, sim, st
from s11_mission import pair_id, run_window

H = (30, 60, 120)
CASES = [
    (s, mode) for s in (2301, 2302, 2303) for mode in ("clean", "static", "moving")
] + [(s, "clean") for s in (2101, 2103, 2106)]


class Ocean(sim.World):
    mode = "clean"

    def refresh(self):
        if self.mode != "clean" and self.slot >= self.ref["onset"]:
            xyz = self.ref["xyz"].copy()
            if self.mode == "moving":
                xyz[1] += 5 * self.c["dt"] * (self.slot - self.ref["onset"])
            self.c["cochannel"] = {"xyz": xyz, "power_w": 2 * self.ref["critical_w"]}
        super().refresh()


def layout_options(pool):
    chosen = pool[:3]
    ids = {pair_id(p) for p in chosen}
    other = sorted(
        pool[3:], key=lambda p: (-p["static_met_boats"], p["estimated_moves"])
    )
    for p in other:
        if pair_id(p) not in ids:
            chosen.append(p)
            ids.add(pair_id(p))
            if len(chosen) == 5:
                break
    if other:
        unseen = [p for p in other if p not in chosen]
        if unseen:
            chosen.append(
                min(
                    unseen, key=lambda p: (p["estimated_moves"], -p["static_met_boats"])
                )
            )
    return chosen


def rescues(w):
    u = copy(w)
    u.mask = w.mask.copy()
    options = []
    for _ in range(4):
        seq = reconnect(u)
        if not seq:
            break
        options.append(seq)
        i = int(seq[0].argmax())
        u.mask[i, 1:] = False
    return options


def rollout(snap, pre, plan, jammed, frozen):
    w, p = deepcopy(snap)
    if frozen:
        w = sim.frozen_world(w)
        w.mode = (
            "clean"  # retain the current INR source in c, never extrapolate its motion
        )
        w.c = dict(w.c, slots=w.slot + max(H))
        pre = []
    if jammed:
        rows, _ = sim.replay((w, p), pre, plan or [], 2)
    else:
        rows = pre.copy()
        run_window(
            w,
            p,
            [plan] if plan else [],
            2,
            record=lambda r, d: rows.append(sim.observe(r, d)),
        )
        while w.slot <= w.c["slots"]:
            rows.append(sim.local_step(w, p))
    if not frozen:
        return sim.totals(rows, w.c)
    return {
        str(h): {
            "met_boat_s": 5 * sum(r["met"] for r in rows[1 : h + 1]),
            "lost_boat_s": 5 * sum(r["lost"] for r in rows[1 : h + 1]),
            "mean_fill": sum(r["fill"] for r in rows[1 : h + 1]) / h,
            "energy_kj": sum(r["cost_j"] for r in rows[:h]) / 1000,
        }
        for h in H
    }


def collect(c, agent, seed, mode):
    ref = reference(c)
    w = Ocean(c, sim.Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    w.mode, w.ref = mode, ref
    p = sim.Planner.for_executor(agent, "A6-H1")
    jam = mode != "clean"
    pre = []
    while w.slot + max(H) <= c["slots"]:
        if (jam and w.slot == ref["onset"]) or (
            not jam
            and not w.outage
            and (w.net.coverage == 0 or (sim.eligible(w).any() and sim.overloaded(w)))
        ):
            break
        pre.append(sim.local_step(w, p))

    no_event = w.slot + max(H) > c["slots"]
    if no_event:
        while w.slot <= c["slots"]:
            pre.append(sim.local_step(w, p))
        return {
            "seed": seed,
            "mode": mode,
            "slot": 0,
            "initial": [1.0] * 6,
            "source": None,
            "names": ["local"],
            "topology": [],
            "forecast": [{str(h): {k: 0 for k in mac.KEYS} for h in H}],
            "actual": [sim.totals(pre, c)],
            "generation_s": 0,
            "search_s": 0,
        }
    jam = jam or w.net.coverage == 0
    snap = w, p
    start = time.perf_counter()
    if jam:
        options = rescues(w)
        names = [
            f"relay_{int(m[0].argmax()) + 1}_{int(m[0].max())}_{len(m)}"
            for m in options
        ]
        topo = names
    else:
        pool, _ = sim.propose(w, return_pool=True)
        options = layout_options(pool)
        names = [m["name"] for m in options]
        topo = [m["proposal_chains"] for m in options]
    generation = time.perf_counter() - start
    options = [None, *options]
    forecasts = [rollout(snap, pre, o, jam, True) for o in options]
    elapsed = time.perf_counter() - start
    actual = [rollout(snap, pre, o, jam, False) for o in options]
    return {
        "seed": seed,
        "mode": mode,
        "slot": w.slot,
        "initial": st.state(w).tolist(),
        "source": w.c.get("cochannel"),
        "names": ["local", *names],
        "topology": topo,
        "forecast": forecasts,
        "actual": actual,
        "generation_s": generation,
        "search_s": elapsed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("results/s11_test"))
    p.add_argument("--out", type=Path, default=Path("results/expand"))
    p.add_argument("--part", type=int, choices=(0, 1))
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    if not a.report:
        c = sim.config()
        file = sim.checkpoint(a.models, 11)
        agent = sim.make_policy(st.world(c, 0), "cfppo")
        origin = sim.load_model(file, agent, "cfppo")
        if origin["seed"] != 11 or origin["episodes"] != 8:
            raise ValueError("wrong CFPPO checkpoint")
        agent.eval().requires_grad_(False)
        agent.action_mode = "argmax"
        for i, (seed, mode) in enumerate(CASES):
            if a.part is not None and i % 2 != a.part:
                continue
            path = a.out / f"{seed}_{mode}.json"
            tag = {"model": sim.sha(file), "config": io.digest(c), "version": 1}

            if path.exists():
                if io.read(path)["tag"] != tag:
                    raise ValueError("wrong cache")
                r = io.read(path)
            else:
                r = collect(c, agent, seed, mode)
                sim.save(path, dict(tag=tag, **r))
            if mode != "clean":
                for j in range(len(r["names"]) - 1):
                    target = a.out / f"{seed}_{mode}_repeat{j}.json"
                    if target.exists():
                        if io.read(target)["tag"] != tag:
                            raise ValueError("wrong repeat cache")
                    else:
                        sim.save(
                            target, dict(tag=tag, **repeated(c, agent, seed, mode, j))
                        )
            print(seed, mode, r["names"], flush=True)
    if a.report or a.part is None:
        report(a.out)


def repeated(c, agent, seed, mode, first=0):
    """Reactive reference. Use the same two-slot delay at each recovery attempt."""
    ref = reference(c)
    w = Ocean(c, sim.Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    w.mode, w.ref = mode, ref
    p = sim.Planner.for_executor(agent, "A6-H1")
    rows = []
    next_attempt = ref["onset"]
    attempts = 0
    moves = []
    origin, position, arrival = None, None, 0
    while w.slot <= c["slots"]:
        state = (w.wave, tuple(w.alive))
        if moves and (
            state != origin
            or w.outage
            or w.net.coverage > 0
            or not np.array_equal(w.x, position)
        ):
            moves = []
        if (
            not moves
            and w.slot >= next_attempt
            and w.net.coverage == 0
            and not w.outage
        ):
            moves = rescues(w)[first] if attempts == 0 and first else reconnect(w)
            attempts += 1
            next_attempt = w.slot + c["planner"]["window"]
            arrival = w.slot + 2
            origin = state
            position = w.x.copy()
        if moves and w.slot >= arrival and not w.mask[np.arange(w.n), moves[0]].all():
            moves = []
        if moves and w.slot >= arrival:
            diag = sim.diagnostics(w.net, w.demand, w.c)
            diag["backup_move"] = False
            rows.append(sim.observe(w.step(moves.pop(0)), diag))
            position = w.x.copy()
            p.pending.clear()
            p.last = None
        else:
            rows.append(sim.local_step(w, p))
    return dict(attempts=attempts, **sim.totals(rows, c))


def rank(ms, restore):
    base = ms[0]
    ids = [
        i
        for i, m in enumerate(ms)
        if m["lost_boat_s"] <= base["lost_boat_s"]
        and (restore or m["met_boat_s"] > base["met_boat_s"])
    ]

    def key(i):
        m = ms[i]
        score = (m["met_boat_s"], -m["lost_boat_s"])
        if restore:
            score = score[::-1]
        return (*score, m["mean_fill"] if restore else 0, -m["energy_kj"])

    return max(ids, key=key, default=0)


@torch.no_grad()
def decisions(record, heads):
    restore = record["initial"][0] == 0
    fs = record["forecast"]
    prior = 1 if restore and len(fs) > 1 else rank([f["60"] for f in fs[:4]], restore)
    out = {"local": 0, "prior": prior}
    for h in H:
        ms = [f[str(h)] for f in fs]
        out[f"search_{h}"] = rank(ms, restore)
        x = mac.inputs({"forecast": ms, "initial": record["initial"]})

        # Fill fraction has no time dimension. Recompute the normalized features.
        x[:, :3] = mac.gains(ms, 60 * h)
        for source, z in [
            ("fixed", [1 / 3] * 3),
            ("rule", st.rule(record["initial"])),
            (
                "random",
                np.random.default_rng(record["seed"]).dirichlet(np.ones(3)).tolist(),
            ),
        ]:
            scores = heads(x[None], torch.tensor([z], dtype=torch.float32), "hyper")[0]
            out[f"hyper_{source}_{h}"] = int(
                scores.masked_fill(x[:, 1] < 0, -torch.inf).argmax()
            )
    return out


def report(root):
    import statistics

    train = [
        io.read(Path("benchmarks/s11_macro") / f"{s}.json") for s in mac.SPLITS["train"]
    ]
    heads = mac.train(train)
    rows = []
    audit = []
    cases = {}
    roles = []
    for seed, mode in CASES:
        r = io.read(root / f"{seed}_{mode}.json")
        if (r["seed"], r["mode"]) != (seed, mode) or r["tag"]["config"] != train[0][
            "tag"
        ]["config"]:
            raise ValueError("unexpected archive")
        if cases and r["tag"] != next(iter(cases.values()))["tag"]:
            raise ValueError("mixed runs")
        cases[seed, mode] = r
        group = "legacy" if seed < 2300 else mode
        picks = decisions({k: r[k] for k in ("initial", "forecast", "seed")}, heads)
        if mode == "moving":
            static = cases[seed, "static"]
            if any(r[k] != static[k] for k in ("initial", "forecast", "names")):
                raise ValueError("motion leak")
        ref = r["actual"][picks["prior"]]
        repeat = None
        if mode != "clean":
            repeat = io.read(root / f"{seed}_{mode}_repeat0.json")
            picks["repeat"] = None
            for j, role in enumerate(r["names"][1:]):
                v = io.read(root / f"{seed}_{mode}_repeat{j}.json")
                if v["tag"] != r["tag"]:
                    raise ValueError("mixed repeat results")
                roles.append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "first": role,
                        "index": j,
                        "attempts": v["attempts"],
                        "met_boat_s": v["met_boat_s"],
                        "lost_boat_s": v["lost_boat_s"],
                        "energy_kj": v["energy_kj"],
                        "delta_met": v["met_boat_s"] - repeat["met_boat_s"],
                        "delta_lost": v["lost_boat_s"] - repeat["lost_boat_s"],
                    }
                )
        for name, i in picks.items():
            m = r["actual"][i] if i is not None else repeat
            rows.append(
                {
                    "group": group,
                    "seed": seed,
                    "method": name,
                    "choice": r["names"][i] if i is not None else "repeat",
                    "met_pct": m["met_boat_s"] / 144,
                    "lost_boat_s": m["lost_boat_s"],
                    "blackout_s": m["blackout_s"],
                    "energy_kj": m["energy_kj"],
                    "delta_met": m["met_boat_s"] - ref["met_boat_s"],
                    "delta_lost": m["lost_boat_s"] - ref["lost_boat_s"],
                }
            )
        for benchmark, base in [("prior", ref), ("repeat", repeat)]:
            if base is None:
                continue
            ids = [
                i
                for i, m in enumerate(r["actual"])
                if m["lost_boat_s"] <= base["lost_boat_s"]
            ]
            best = max(
                ids,
                key=lambda i: (
                    r["actual"][i]["met_boat_s"],
                    -r["actual"][i]["lost_boat_s"],
                ),
                default=None,
            )
            audit.append(
                {
                    "group": group,
                    "seed": seed,
                    "benchmark": benchmark,
                    "options": len(r["names"]),
                    "search_s": r["search_s"],
                    "best": r["names"][best] if ids else None,
                    "extra_met": r["actual"][best]["met_boat_s"] - base["met_boat_s"]
                    if ids
                    else None,
                    "delta_lost": r["actual"][best]["lost_boat_s"] - base["lost_boat_s"]
                    if ids
                    else None,
                }
            )
    summary = []
    for group, name in sorted({(r["group"], r["method"]) for r in rows}):
        sub = [r for r in rows if (r["group"], r["method"]) == (group, name)]
        summary.append(
            dict(
                group=group,
                method=name,
                n=len(sub),
                wins=sum(r["delta_met"] > 0 and r["delta_lost"] <= 0 for r in sub),
                **{
                    k: statistics.mean(r[k] for r in sub)
                    for k in (
                        "met_pct",
                        "lost_boat_s",
                        "blackout_s",
                        "energy_kj",
                        "delta_met",
                        "delta_lost",
                    )
                },
            )
        )
    for name, items in [
        ("roles", roles),
        ("paired", rows),
        ("summary", summary),
        ("ceiling", audit),
    ]:
        io.csv_file(root / f"{name}.csv", items)


if __name__ == "__main__":
    main()
