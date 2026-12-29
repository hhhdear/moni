"""Offline S11 baseline matrix with per-environment, per-checkpoint restart."""

import argparse
import multiprocessing
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch

import s11_expand as ex
from relay.qos import candidates
from relay.resilience import reference
from s11_expand import io, mac, sim, st

ENV = tuple(range(3101, 3131))
TRAIN = (11, 31, 51)
CASES = [("clean", 0)] + [(m, k) for k in (2, 1, 0.5) for m in ("static", "moving")]
LEARNED = ("cfppo", "qippo", "ippo", "mrlmn")
STATIC = ("hover", "greedy", "qos_greedy")
SCENES = ["S1", "S9", "S10", "S6"]
ROOT = Path(__file__).resolve().parent
WINDOWS = ex.H


class Sea(sim.World):
    source = None

    def refresh(self):
        if self.source:
            start, xyz, velocity, power = self.source
            if self.slot >= start:
                self.c["cochannel"] = {
                    "xyz": (xyz + (self.slot - start) * velocity).tolist(),
                    "power_w": power,
                }
        super().refresh()


def ocean(c, seed, mode, scale, ref):
    w = Sea(c, sim.Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    if scale:
        w.source = (
            ref["onset"],
            np.array(ref["xyz"]),
            np.array([0.0, 25.0 if mode == "moving" else 0.0, 0.0]),
            scale * ref["critical_w"],
        )
    return w


def base(w, method, agent):
    rows = []
    while w.slot <= w.c["slots"]:
        if method == "hover" or w.outage:
            action = np.zeros(w.n, int)
        elif method == "greedy":
            action = w.greedy()
        elif method == "qos_greedy":
            acts, v = candidates(w)
            action = acts[v.sum(1).argmax()]
        else:
            action = agent.act(w, np.zeros_like(w.mask, dtype=float), 0.0)
        rows.append(
            sim.observe(w.step(action), {"used_gateways": 0, "backup_move": False})
        )
    return sim.totals(rows, w.c)


def repeat(w, agent):
    p = sim.Planner.for_executor(agent, "A6-H1")
    moves = []
    rows = []
    ready = 1
    origin = position = arrival = None
    while w.slot <= w.c["slots"]:
        state = (w.wave, tuple(w.alive))
        if moves and (
            state != origin
            or w.outage
            or w.net.coverage
            or not np.array_equal(position, w.x)
        ):
            moves = []
        if not moves and w.slot >= ready and not w.net.coverage and not w.outage:
            moves = ex.reconnect(w)
            ready = w.slot + w.c["planner"]["window"]
            arrival = w.slot + 2
            origin = state
            position = w.x.copy()
        if moves and w.slot >= arrival and not w.mask[np.arange(w.n), moves[0]].all():
            moves = []
        if moves and w.slot >= arrival:
            rows.append(
                sim.observe(
                    w.step(moves.pop(0)), {"used_gateways": 0, "backup_move": False}
                )
            )
            position = w.x.copy()
            p.pending.clear()
            p.last = None
        else:
            rows.append(sim.local_step(w, p))
    return sim.totals(rows, w.c)


def forecast_world(w, history, trend):
    # Do not carry the simulator's source velocity into candidate trials.
    u = copy(w)
    u.source = None
    if trend and len(history) >= 2:
        velocity = (history[-1] - history[0]) / (len(history) - 1)
        u.source = (w.slot, history[-1], velocity, w.c["cochannel"]["power_w"])
    return u


def plan(w, agent, heads):
    p = sim.Planner.for_executor(agent, "A6-H1")
    pre = []
    history = []
    while w.slot + max(WINDOWS) <= w.c["slots"]:
        if "cochannel" in w.c:
            history.append(np.array(w.c["cochannel"]["xyz"]))
            history = history[-6:]
        # Same observation time for all single-intervention methods.
        if (
            w.slot >= 36
            and not w.outage
            and (not w.net.coverage or (sim.eligible(w).any() and sim.overloaded(w)))
        ):
            break
        pre.append(sim.local_step(w, p))
    if w.slot + max(WINDOWS) > w.c["slots"]:
        while w.slot <= w.c["slots"]:
            pre.append(sim.local_step(w, p))
        m = sim.totals(pre, w.c)
        return [(kind, h, m, "none", 0, 0) for kind, h in plan_keys()]
    restore = not w.net.coverage
    started = time.monotonic()
    if restore:
        opts = ex.rescues(w)
    else:
        # Nominal geometry only generates targets. All screening uses actual SINR.
        nominal = copy(w)
        nominal.c = dict(w.c, cochannel=None)
        pool, _ = sim.propose(nominal, return_pool=True)
        opts = ex.layout_options(pool)
    options = [None, *opts]
    names = ["local"] + (
        [f"u{int(a[0].argmax()) + 1}_a{int(a[0].max())}_{len(a)}" for a in opts]
        if restore
        else [a["name"] for a in opts]
    )
    picks = {("a6_h1", 0): 0}

    def trials(trend):
        u = forecast_world(w, history, trend)
        return [ex.rollout((u, p), pre, o, restore, True) for o in options]

    frozen = trials(False)
    predicted = (
        trials(True)
        if len(history) > 1 and not np.array_equal(history[0], history[-1])
        else frozen
    )
    scores = ex.decisions(
        {"seed": 0, "initial": st.state(w).tolist(), "forecast": predicted}, heads
    )
    for h in WINDOWS:
        picks["physical", h] = ex.rank([o[str(h)] for o in frozen], restore)
        picks["trend", h] = scores[f"search_{h}"]
        picks["hyper", h] = scores[f"hyper_rule_{h}"]
    seconds = time.monotonic() - started
    actual = {
        i: ex.rollout((w, p), pre, options[i], restore, False)
        for i in set(picks.values())
    }
    return [
        (k, h, actual[i], names[i], w.slot, seconds if h else 0.0)
        for (k, h), i in picks.items()
    ]


def plan_keys():
    return [("a6_h1", 0)] + [
        (k, h) for h in WINDOWS for k in ("physical", "trend", "hyper")
    ]


def filename(models, s, k):
    return models / f"models{s}" / k / f"{k}.pt"


def prepare(models, train):
    hashes = {}
    for s in TRAIN:
        for k in LEARNED:
            file = filename(models, s, k)
            settings = file.parent / "settings.json"
            if train and (
                not file.exists()
                or torch.load(file, map_location="cpu", weights_only=True)["origin"][
                    "episodes"
                ]
                < 8
            ):
                cmd = [
                    sys.executable,
                    "-m",
                    "relay",
                    "train",
                    k,
                    "--seed",
                    str(s),
                    "--scenarios",
                    *SCENES,
                    "--randomize",
                    "--episodes",
                    "8",
                    "--out",
                    str(file.parent),
                ]
                if k == "mrlmn":
                    cmd += ["--provider", "rule", "--kd-schedule", "constant"]
                if settings.exists():
                    cmd += ["--resume"]
                subprocess.run(cmd, check=True, cwd=ROOT)
            if not file.exists():
                raise ValueError(f"{file} missing; use --train")
            args = io.read(settings)["args"]
            if (
                args["scenarios"] != SCENES
                or not args["randomize"]
                or args["episodes"] != 8
                or args["seed"] != s
                or args["kind"] != k
                or (k == "mrlmn" and args.get("kd_schedule") != "constant")
                or args["provider"] != ("rule" if k == "mrlmn" else "none")
            ):
                raise ValueError(f"wrong training metadata {file}")
            meta = torch.load(file, map_location="cpu", weights_only=True)["origin"]
            if meta["episodes"] != 8 or meta["seed"] != s:
                raise ValueError(f"incomplete training {file}")
            hashes[f"{s}_{k}"] = sim.sha(file)
    return hashes


def setup(models, root):
    global C, REF, AGENTS, HEADS, OUT
    torch.set_num_threads(1)
    C = sim.config()
    REF = reference(C)
    OUT = root
    HEADS = mac.train(
        [
            io.read(ROOT / "benchmarks" / "s11_macro" / f"{s}.json")
            for s in mac.SPLITS["train"]
        ]
    )
    AGENTS = {}
    for s in TRAIN:
        for k in LEARNED:
            a = sim.make_policy(st.world(C, 0), k)
            sim.load_model(filename(models, s, k), a, k)
            a.eval().requires_grad_(False)
            a.action_mode = "argmax"
            AGENTS[s, k] = a


def label(job):
    seed, mode, scale, s = job
    return f"{seed}_{mode}_{scale}_{s}.json"


def check(job, rows):
    seed, mode, scale, s = job
    expected = {(k, 0) for k in (*LEARNED, "repeat")} | set(plan_keys())
    if s == TRAIN[0]:
        expected |= {(k, 0) for k in STATIC}
    if (
        len(rows) != len(expected)
        or {(r["method"], r["horizon"]) for r in rows} != expected
    ):
        raise ValueError("missing or duplicate method")
    for r in rows:
        if (r["seed"], r["mode"], r["scale"], r["train"]) != (
            seed,
            mode,
            scale,
            0 if r["method"] in STATIC else s,
        ):
            raise ValueError("wrong case")
        if not (
            0
            <= r["blackout_s"] * 12
            <= r["lost_boat_s"]
            <= 14400 - r["met_boat_s"]
            <= 14400
            and 0 <= r["mean_fill"] <= 1
            and 0 < r["energy_kj"] <= 1680
        ):
            raise ValueError(r)


def worker(job):
    start = time.monotonic()
    seed, mode, scale, s = job
    w = ocean(C, seed, mode, scale, REF)
    rows = []

    def record(k, h, m, choice="", trigger=0, search_s=0):
        rows.append(
            dict(
                seed=seed,
                mode=mode,
                scale=scale,
                train=0 if k in STATIC else s,
                method=k,
                horizon=h,
                choice=choice,
                trigger=trigger,
                search_s=search_s,
                met_pct=m["met_boat_s"] / 144,
                **m,
            )
        )

    for k in (STATIC if s == TRAIN[0] else ()) + LEARNED:
        record(k, 0, base(deepcopy(w), k, AGENTS.get((s, k))))
    cf = AGENTS[s, "cfppo"]
    record("repeat", 0, repeat(deepcopy(w), cf))
    for result in plan(w, cf, HEADS):
        record(*result)
    check(job, rows)
    sim.save(OUT / label(job), rows)
    return label(job), round(time.monotonic() - start, 1)


def matrix():
    return [
        (seed, mode, scale, s) for seed in ENV for mode, scale in CASES for s in TRAIN
    ]


METRICS = ("met_pct", "lost_boat_s", "blackout_s", "mean_fill", "energy_kj")


def summarize(rows):
    from collections import defaultdict

    groups = defaultdict(list)
    for r in rows:
        groups[r["mode"], r["scale"], r["seed"], r["method"], r["horizon"]].append(r)
    per_case = {}
    for key, vs in groups.items():
        if sorted(v["train"] for v in vs) == ([0] if key[3] in STATIC else list(TRAIN)):
            per_case[key] = np.array([[v[k] for k in METRICS] for v in vs]).mean(0)
    out = []
    for mode, scale, method, h in sorted({(k[0], k[1], k[3], k[4]) for k in per_case}):
        paired = []
        for seed in ENV:
            case = mode, scale, seed
            v = per_case.get((*case, method, h))
            ref = per_case.get((*case, "repeat", 0))
            if v is not None and ref is not None:
                paired.append([v, ref])
        if not paired:
            continue
        a = np.asarray(paired)
        diff = a[:, 0] - a[:, 1]
        n = len(a)
        sample = np.random.default_rng(11).integers(n, size=(2000, n))
        limits = np.quantile(diff[sample].mean(1), [0.025, 0.975], axis=0)
        line = {"mode": mode, "scale": scale, "method": method, "horizon": h, "n": n}
        for i, k in enumerate(METRICS):
            line[k] = float(a[:, 0, i].mean())
            line["vs_repeat_" + k] = float(diff[:, i].mean())
            line[k + "_lo"] = float(limits[0, i]) if n > 1 else None
            line[k + "_hi"] = float(limits[1, i]) if n > 1 else None
        out.append(line)
    return out


def report(out, jobs):
    rows = []
    done = 0
    for j in jobs:
        path = out / label(j)
        if path.exists():
            batch = io.read(path)
            check(j, batch)
            rows.extend(batch)
            done += 1
    complete = done == len(jobs)
    io.csv_file(out / "paired.csv", rows)
    io.csv_file(out / "summary.csv", summarize(rows))
    sim.save(
        out / "progress.json",
        {
            "completed": done,
            "total": len(jobs),
            "rows": len(rows),
            "complete": complete,
        },
    )
    print(
        f"已验证 {done}/{len(jobs)} 个任务，{len(rows)} 行，完整={complete}", flush=True
    )
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/full_baselines_v1"))
    parser.add_argument("--models", type=Path, default=Path("results/full_models"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    if a.workers <= 0 or (a.limit is not None and a.limit <= 0):
        parser.error("positive workers/limit required")
    torch.set_num_threads(1)
    jobs = matrix()
    root = a.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    if a.report:
        if not settings.exists() or io.read(settings)["matrix"] != io.digest(jobs):
            parser.error("wrong matrix")
        report(root, jobs)
        return
    if not settings.exists() and any(root.iterdir()):
        parser.error("use empty output directory")
    c = sim.config()
    if (
        c["dt"],
        c["slots"],
        len(c["usv"]),
        len(c["uav"]),
        c["planner"]["delay"],
        c["planner"]["horizon"],
    ) != (5, 240, 12, 8, 2, 60):
        parser.error("requires S11 timings and fleet")
    models = a.models.resolve()
    cfg = {
        "matrix": io.digest(jobs),
        "environment": list(ENV),
        "training": list(TRAIN),
        "windows": list(WINDOWS),
        "config": io.digest(c),
        "models": prepare(models, a.train),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "sources": {
            path.name: sim.sha(path)
            for path in [
                Path(__file__),
                *ROOT.glob("s11_*.py"),
                *(ROOT / "relay").glob("*.py"),
            ]
        },
        "teacher": [
            sim.sha(ROOT / "benchmarks" / "s11_macro" / f"{i}.json")
            for i in mac.SPLITS["train"]
        ],
    }
    if settings.exists():
        if io.read(settings) != cfg:
            parser.error("版本、源文件、模型或配置变化，请另建目录")
    else:
        sim.save(settings, cfg)
    if report(root, jobs):
        return
    pending = [j for j in jobs if not (root / label(j)).exists()][: a.limit]
    print(f"启动 {len(pending)} 任务，{a.workers} 进程，{root}", flush=True)
    with ProcessPoolExecutor(
        max_workers=a.workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=setup,
        initargs=(models, root),
    ) as pool:
        for n, (name, secs) in enumerate(pool.map(worker, pending), 1):
            print(f"[{n}/{len(pending)}] {name} {secs}s", flush=True)
            if n in (1, 3, 6, 9) or n % 12 == 0:
                report(root, jobs)
    if not report(root, jobs) and a.limit is None:
        raise RuntimeError("incomplete")


if __name__ == "__main__":
    main()
