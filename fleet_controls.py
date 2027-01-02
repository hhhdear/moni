"""Frozen T5/T6 controls for the independent replication. No API calls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fleet_update as u
import full_baselines as fb

f, io = u.f, u.io
CONTROLS = ("rule_event", "sinr2", "repeat", "cfppo", "hover", "greedy")
PILOT = tuple(range(3701, 3704))
HOLDOUT = tuple(range(3801, 3813))
TABLE = u.ROOT / "benchmarks/replication_v1/controls.json"


def jobs(seeds):
    return [
        (s, t, (11, 31, 51)[i % 3]) for i, s in enumerate(seeds) for t in ("T5", "T6")
    ]


def calculate(task):
    root, job, method = task
    target = u.path(root, job, method)
    if target.exists():
        return
    if method in u.RULES:
        u.offline(task)
        return
    u.torch.set_num_threads(1)
    seed, case, train = job
    w, _ = f.setup(seed, case)
    if method == "cfppo":
        p = f.Planner.for_executor(f.actor(train), "A6-H1")
        rows = []
        while w.slot <= w.c["slots"]:
            act, diag = p.act(w)
            rows.append(f.sim.observe(w.step(act), diag))
        metrics = f.sim.totals(rows, w.c)
    else:
        metrics = fb.base(w, method, None)
    metrics["met_pct"] = (
        100 * metrics["met_boat_s"] / (w.c["dt"] * len(w.boats) * w.c["slots"])
    )
    io.save(
        target,
        {
            "env": seed,
            "case": case,
            "train": train,
            "method": method,
            "metrics": metrics,
            "events": [],
            "rescues": [],
            "guided_steps": 0,
            "dual_steps": 0,
            "role_steps": 0,
        },
    )


def build(seeds, root, workers, out):
    root.mkdir(parents=True, exist_ok=True)
    tasks = [(root, j, m) for j in jobs(seeds) for m in CONTROLS]
    with ProcessPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(calculate, tasks), 1):
            print(i, len(tasks), flush=True)
    rows = [u.metrics(io.read(u.path(*task))) for task in tasks]
    out.parent.mkdir(parents=True, exist_ok=True)
    io.save(out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--holdout", action="store_true")
    p.add_argument("--out", type=Path, default=Path("results/control_check"))
    a = p.parse_args()
    build(HOLDOUT if a.holdout else PILOT, a.out, a.workers, a.out / "controls.json")
