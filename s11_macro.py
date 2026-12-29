"""Offline single-decision S11 macro policy pilot. No API client is invoked."""

import argparse
import time
from copy import deepcopy
from itertools import chain
from pathlib import Path
from statistics import mean

import numpy as np
import torch

import s11_budget as io
import s11_llm_paths as sim
import s11_strategy as st

SPLITS = {
    "train": [807, 808] + list(range(1301, 1307)),
    "dev": [1001, 1002, 1003, 1004, 1005, 1007],
    "test": list(range(2101, 2107)),
    "challenge": [2228, 2253, 2255],
}
KEYS = ("met_boat_s", "lost_boat_s", "mean_fill", "energy_kj")


def metrics(rows, c):
    return sim.totals(rows, c)


def collect(c, agent, seed):
    clock = time.perf_counter()
    w = st.world(c, seed)
    p = sim.Planner.for_executor(agent, "A6-H1")
    pre = []
    h = c["planner"]["horizon"]
    d = c["planner"]["delay"]
    while w.slot <= c["slots"]:
        if (
            w.slot + h <= c["slots"]
            and not w.outage
            and (w.net.coverage == 0 or (sim.eligible(w).any() and sim.overloaded(w)))
        ):
            break
        pre.append(sim.local_step(w, p))
    if w.slot > c["slots"]:
        return {
            "seed": seed,
            "event": "none",
            "slot": 0,
            "initial": [1.0] * 6,
            "arrival": [1.0] * 6,
            "physical": 0,
            "names": ["local"],
            "forecast": [dict.fromkeys(KEYS, 0)],
            "actual": [metrics(pre, c)],
        }
    snap = w, p
    event = "blackout" if w.net.coverage == 0 else "overload"
    initial = st.state(w).tolist()
    u, q = deepcopy(snap)
    for _ in range(d):
        sim.local_step(u, q)
    arrival = st.state(u).tolist()
    planning = time.perf_counter()
    names = ["local"]
    physical = 0
    if event == "blackout":
        moves, _ = sim.probe(w)
        if moves:
            names.append("reconnect")
            physical = 1
        forecasts = []
        for m in [[], moves][: len(names)]:
            f = sim.frozen_world(w)
            f.c = dict(f.c, slots=w.slot + h)
            rows, _ = sim.replay((f, p), [], m, d)
            forecasts.append(
                {
                    "met_boat_s": sum(r["met"] for r in rows[1:]) * c["dt"],
                    "lost_boat_s": sum(r["lost"] for r in rows[1:]) * c["dt"],
                    "mean_fill": mean(r["fill"] for r in rows[1:]),
                    "energy_kj": sum(r["cost_j"] for r in rows[:-1]) / 1000,
                }
            )
    else:
        plans, _ = sim.propose(w)
        names.extend(x["name"] for x in plans)
        chosen, proj = sim.screen(snap, plans, d)
        if chosen:
            physical = names.index(chosen[0]["name"])
        forecasts = [{k: proj[n][k] for k in KEYS} for n in names]
    search = time.perf_counter() - planning
    # Full trajectories are stored separately. Only training seeds supply labels.
    actual = [metrics(sim.finish(snap, pre, [])[1], c)]
    if event == "blackout":
        if moves:
            actual.append(metrics(sim.replay(snap, pre, moves, d)[0], c))
    else:
        for plan in plans:
            actual.append(metrics(sim.finish(snap, pre, [plan])[1], c))
    return {
        "seed": seed,
        "event": event,
        "slot": w.slot,
        "initial": initial,
        "arrival": arrival,
        "physical": physical,
        "names": names,
        "forecast": forecasts,
        "actual": actual,
        "search_seconds": search,
        "total_seconds": time.perf_counter() - clock,
    }


def generate(a):
    c = sim.config()
    if (
        c["slots"],
        c["dt"],
        len(c["usv"]),
        c["planner"]["horizon"],
        c["planner"]["delay"],
    ) != (240, 5, 12, 60, 2):
        raise ValueError("requires fixed S11 timing and fleet")
    file = sim.checkpoint(a.models, 11)
    agent = sim.make_policy(st.world(c, 0), "cfppo")
    origin = sim.load_model(file, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        raise ValueError("need seed 11 / 8 episodes")
    agent.eval().requires_grad_(False)
    agent.action_mode = "argmax"
    for seed in chain.from_iterable(SPLITS.values()):
        if seed % a.parts != a.part:
            continue
        dest = a.out / f"{seed}.json"
        tag = {"config": io.digest(c), "model": sim.sha(file), "version": 1}
        if dest.exists():
            if io.read(dest)["tag"] != tag:
                raise ValueError("incompatible cache")
            continue
        r = collect(c, agent, seed)
        sim.save(dest, dict(tag=tag, **r))
        print(seed, r["event"], r["names"], r["physical"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("results/s11_test"))
    p.add_argument("--out", type=Path, default=Path("results/s11_macro"))
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if not 0 <= a.part < a.parts:
        p.error("invalid part")
    a.out.mkdir(exist_ok=True, parents=True)
    if not a.report:
        generate(a)
    if a.report or a.parts == 1:
        report(a.out)


def gains(metrics, capacity):
    ref = metrics[0]
    # Convert energy saving to a fraction of local energy over the same window.
    return torch.tensor(
        [
            [
                0.5
                * (
                    (m["met_boat_s"] - ref["met_boat_s"]) / capacity
                    + m["mean_fill"]
                    - ref["mean_fill"]
                ),
                (ref["lost_boat_s"] - m["lost_boat_s"]) / capacity,
                (ref["energy_kj"] - m["energy_kj"]) / max(1.0, ref["energy_kj"]),
            ]
            for m in metrics
        ],
        dtype=torch.float32,
    )


def inputs(r):
    g = gains(r["forecast"], 3600)
    # Three gains, current outage severity, battery and absolute local fill.
    x = torch.cat(
        (
            g,
            torch.tensor(
                [[1 - r["initial"][0], r["initial"][4], r["forecast"][0]["mean_fill"]]]
            ).expand(len(g), 3),
        ),
        dim=1,
    )
    return x


def train(records):
    if sorted(r["seed"] for r in records) != SPLITS["train"]:
        raise ValueError("training split mismatch")
    torch.manual_seed(11)
    heads = st.Heads(4)
    opt = torch.optim.Adam(heads.parameters(), lr=0.005)
    data = [
        (inputs(r), gains(r["actual"], 14400)) for r in records if len(r["names"]) > 1
    ]
    if not data:
        raise ValueError("no trainable macros")
    for _ in range(80):
        z = torch.cat([torch.eye(3), torch.rand(9, 3)])
        z = z / z.sum(1, keepdim=True)
        terms = []
        for x, y in data:
            # One decision per mission: sampled full-return targets for each option.
            target = (20 * z @ y.T).softmax(-1)
            for method in st.METHODS:
                logits = heads(x.expand(len(z), -1, -1), z, method)
                terms.append(-(target * logits.log_softmax(-1)).sum(-1).mean())
        opt.zero_grad()
        torch.stack(terms).mean().backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 2, error_if_nonfinite=True)
        opt.step()
    return heads.eval()


@torch.no_grad()
def select(r, heads, override=None):
    x = inputs(r)
    n = len(x)
    physical = r["physical"]
    valid = x[:, 1] >= 0

    def probability(logits):
        return logits.masked_fill(~valid, -torch.inf).softmax(-1)

    eq = [1 / 3] * 3
    a2 = probability(x[:, :3].mean(1) * 20)
    output = [
        ("A0", "local", 0),
        ("A1", "physics", physical),
        ("A2", "fixed", int(a2.argmax())),
    ]
    initial = np.array(r["initial"])
    beta = st.fusion(10, 600, initial, np.array(r["arrival"]), True)
    anchor = torch.zeros(n)
    anchor[physical] = 1.0
    strategies = [
        ("fixed", eq),
        ("rule", st.rule(initial)),
        ("random", np.random.default_rng(r["seed"]).dirichlet(np.ones(3)).tolist()),
    ]
    for source, weights in strategies if override is None else override:
        z = torch.tensor([weights], dtype=torch.float32)
        for i, kind in enumerate(st.METHODS, 3):
            probs = probability(heads(x[None], z, kind)[0])
            output.append(("A" + str(i), source, int(probs.argmax())))
            if kind == "hyper":
                mix = beta * probs + (1 - beta) * anchor
                output.append(("A6", source, int(mix.masked_fill(~valid, -1).argmax())))
    return output, beta


def report(root):
    data = {
        k: [io.read(root / f"{s}.json") for s in seeds] for k, seeds in SPLITS.items()
    }
    tag = data["train"][0]["tag"]
    for split, rs in data.items():
        for s, r in zip(SPLITS[split], rs, strict=True):
            if (
                r["tag"] != tag
                or r["seed"] != s
                or len(r["actual"]) != len(r["names"])
                or len(r["forecast"]) != len(r["names"])
            ):
                raise ValueError("cache mismatch")
    heads = train(data["train"])
    rows = []
    audit = []
    sensitivity = []
    grid = [
        ("grid", [i / 10, j / 10, (10 - i - j) / 10])
        for i in range(11)
        for j in range(11 - i)
    ]
    for split in ("dev", "test", "challenge"):
        if split not in data:
            continue
        for r in data[split]:
            options, beta = select({k: v for k, v in r.items() if k != "actual"}, heads)
            sweep, _ = select(
                {k: v for k, v in r.items() if k != "actual"}, heads, grid
            )
            for method in ("A3", "A4", "A5", "A6"):
                picks = [i for m, _, i in sweep if m == method]
                if len(picks) != len(grid):
                    raise ValueError("incomplete sweep")
                sensitivity.append(
                    {
                        "split": split,
                        "seed": r["seed"],
                        "method": method,
                        "grid_size": len(grid),
                        "unique_options": len(set(picks)),
                        "different_from_physics": sum(
                            i != r["physical"] for i in picks
                        ),
                        "best_extra_met_no_more_loss": max(
                            [
                                r["actual"][i]["met_boat_s"]
                                - r["actual"][r["physical"]]["met_boat_s"]
                                for i in set(picks)
                                if r["actual"][i]["lost_boat_s"]
                                <= r["actual"][r["physical"]]["lost_boat_s"]
                            ],
                            default=None,
                        ),
                    }
                )
            ref = r["actual"][0]
            physical = r["actual"][r["physical"]]
            # Post-hoc diagnostic, forbidden as a feature for any online selector.
            best = max(
                (m for m in r["actual"] if m["lost_boat_s"] <= physical["lost_boat_s"]),
                key=lambda m: (m["met_boat_s"], -m["lost_boat_s"]),
            )
            audit.append(
                {
                    "split": split,
                    "seed": r["seed"],
                    "event": r["event"],
                    "options": len(r["names"]),
                    "search_s": r.get("search_seconds", 0),
                    "extra_met_at_no_more_loss": best["met_boat_s"]
                    - physical["met_boat_s"],
                    "lost_saved_at_best_met": physical["lost_boat_s"]
                    - best["lost_boat_s"],
                }
            )
            fixed = {
                method: index for method, source, index in options if source == "fixed"
            }
            for method, source, index in options:
                m = r["actual"][index]
                rows.append(
                    dict(
                        split=split,
                        seed=r["seed"],
                        event=r["event"],
                        method=method,
                        source=source,
                        choice=r["names"][index],
                        differs_fixed=int(index != fixed[method])
                        if method in fixed
                        else None,
                        differs_physics=int(index != r["physical"]),
                        beta=beta if method == "A6" else None,
                        met_pct=m["met_boat_s"] / 144,
                        **m,
                        delta_met=m["met_boat_s"] - ref["met_boat_s"],
                        delta_lost=m["lost_boat_s"] - ref["lost_boat_s"],
                        vs_physics_met=m["met_boat_s"] - physical["met_boat_s"],
                        vs_physics_lost=m["lost_boat_s"] - physical["lost_boat_s"],
                    )
                )
    summary = []
    for split, method, source in sorted(
        {(r["split"], r["method"], r["source"]) for r in rows}
    ):
        sub = [
            r
            for r in rows
            if (r["split"], r["method"], r["source"]) == (split, method, source)
        ]
        summary.append(
            dict(
                split=split,
                method=method,
                source=source,
                n=len(sub),
                more_loss_than_physics=sum(r["vs_physics_lost"] > 0 for r in sub),
                **{
                    k: mean(r[k] for r in sub)
                    for k in [
                        "met_pct",
                        "lost_boat_s",
                        "blackout_s",
                        "energy_kj",
                        "delta_met",
                        "delta_lost",
                        "vs_physics_met",
                        "vs_physics_lost",
                    ]
                },
            )
        )
    io.csv_file(root / "sensitivity.csv", sensitivity)
    io.csv_file(root / "audit.csv", audit)
    io.csv_file(root / "paired.csv", rows)
    io.csv_file(root / "summary.csv", summary)
    for r in summary:
        if r["source"] not in ("random",) and (
            r["source"] != "fixed" or r["method"] == "A2"
        ):
            print(
                r["split"],
                r["method"],
                round(r["met_pct"], 3),
                round(r["lost_boat_s"], 2),
            )


if __name__ == "__main__":
    main()
