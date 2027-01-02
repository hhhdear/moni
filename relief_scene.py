"""T7: announced mid-chain relief on paired S11 missions, offline only.

Run in the repository root. No LLM responses are needed to simulate both
admissible actions. Only the public views are inputs to the later model.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

import fleet_roles as f
import full_baselines as fb
from topology_check import rng

SEEDS = {3601: 11, 3602: 31, 3603: 51}
CASES = ("T7N", "T7S")
NOTICE = 43
START = 94
END = 154  # exclusive
EARLY = (110, 150)
LATE = (164, 204)
BOUNDARY = f.FIRST + f.PERIOD
TIMES = {"advance": NOTICE, "boundary": BOUNDARY, "reactive": START}
ROOT = Path(__file__).resolve().parent / "benchmarks/relief_v1"


def setup(seed, case):
    if case not in CASES:
        raise ValueError(case)
    c = f.sim.config()
    ref = fb.reference(c)
    tr = f.sim.Trace(c, "S11", seed, True)
    # One pair has identical geometry and exogenous conditions. Change only
    # which of the two relief units is on the earlier survey shift.
    x = np.array(c["uav"], float)
    x[4:6] = [[8400, 3000, 120], [8400, -3000, 120]]
    order = rng(seed, 1).permutation(8)
    ids = np.argsort(order)
    bridge, north, south = map(int, ids[[2, 4, 5]])
    first, second = (north, south) if case == "T7N" else (south, north)
    c["uav"] = x[order].tolist()
    tr.energy = tr.energy[order]
    tr.failed = tr.failed[:, order].copy()
    windows = {bridge: (START, END), first: EARLY, second: LATE}
    for i, (a, b) in windows.items():
        tr.failed[a - 1 : b - 1, i] = True
    w = fb.Sea(c, tr, online_kind="cfppo", balance=True)
    theta = rng(seed, 5).uniform(-np.pi, np.pi)
    w.source = (
        ref["onset"],
        np.array([4000.0, 4000.0, 3.0]),
        5 * np.array([np.cos(theta), np.sin(theta), 0]),
        2 * ref["critical_w"],
    )
    return w, bridge, sorted([north, south]), windows


def station(w, i):
    # Offset by 2.5 times separation to avoid the nominal bridge position.
    return np.array([12000.0, np.sign(w.c["uav"][i][1]) * 2.5 * w.c["safe"], 120.0])


def step_toward(w, i):
    d = np.linalg.norm(w.x[i] + w.moves - station(w, i), axis=1)
    return int(np.argmin(np.where(w.mask[i], d, np.inf)))


def describe(w, bridge, reserves, windows, hist):
    view = f.snapshot(w, hist, None, [])
    view.pop("rescue")
    view.pop("previous")
    view.update(
        bridge_id=bridge + 1,
        bridge_offline=[START, END - 1],
        seconds_per_slot=w.c["dt"],
        delivery_slots=f.DELAY,
        standby_options=[
            {
                "id": i + 1,
                "station_xyz": f.point(station(w, i)),
                "min_flight_slots": int(
                    np.ceil(
                        np.linalg.norm(w.x[i] - station(w, i))
                        / (w.c["dt"] * w.c["horizontal_mps"])
                    )
                ),
                "survey_radio_silence": [windows[i][0], windows[i][1] - 1],
            }
            for i in reserves
        ],
    )
    return view


def flight(seed, case, timing, candidate, *, view_only=False):
    w, bridge, reserves, windows = setup(seed, case)
    i = None if candidate is None else reserves[candidate]
    agent = f.actor(SEEDS[seed])
    p = f.Planner.for_executor(agent, "A6-H1")
    history = []
    rows = []
    queued = []
    ready = f.FIRST
    origin = pos = arrive = None
    issued = TIMES.get(timing)
    deployed = first_arrival = None
    steering = peak = 0
    while w.slot <= w.c["slots"]:
        t = w.slot
        if t <= NOTICE:
            history.append(
                dict(
                    slot=t,
                    source=w.c.get("cochannel", {}).get("xyz"),
                    service=[float(w.net.coverage), float(w.met)],
                    **{k: w.boats[mask].mean(0) for k, mask in f.clusters(w).items()},
                )
            )
            history = history[-f.COOLDOWN - 1 :]
            if t == NOTICE:
                view = describe(w, bridge, reserves, windows, history)
                if view_only:
                    return view
        # Shared S11 recovery path if the fleet loses all paths. Do not
        # reserve a busy vehicle when the global controller needs it.
        state = (w.wave, tuple(w.alive))
        if queued and (
            state != origin
            or w.outage
            or w.net.coverage
            or not np.array_equal(pos, w.x)
        ):
            queued = []
        if not queued and t >= ready and not w.net.coverage and not w.outage:
            ready = t + f.COOLDOWN
            options = f.ex.rescues(w)
            if options:
                queued = options
                origin, pos, arrive = state, w.x.copy(), t + f.DELAY
        if queued and t == arrive:
            queued, _ = f.joint(
                queued, None, "repeat" if timing == "repeat" else "sinr2", w
            )
        if queued and t >= arrive and not w.mask[np.arange(w.n), queued[0]].all():
            queued = []
        recovering = bool(queued and t >= arrive)
        if recovering:
            a = queued.pop(0)
            diag = {"used_gateways": 0, "backup_move": False}
            p.pending.clear()
            p.last = None
        else:
            a, diag = p.act(w)
        if (
            i is not None
            and issued + f.DELAY <= t < END
            and w.alive[i]
            and not w.outage
        ):
            dist = np.linalg.norm(w.x[i] - station(w, i))
            if first_arrival is None and dist <= w.c["horizontal_mps"] * w.c["dt"]:
                first_arrival = t
            # A single staging assignment. Backup and recovery commands
            # have priority on that airframe. Joint steps obey safe_mask.
            if np.count_nonzero(a) < 2 and not (
                a[i] and (recovering or diag.get("backup_move") or diag.get("queued"))
            ):
                move = step_toward(w, i)
                if move != a[i]:
                    a = a.copy()
                    a[i] = move
                    steering += 1
                if move and deployed is None:
                    deployed = t
        peak = max(peak, int(np.count_nonzero(a)))
        if peak > 2:
            raise ValueError("too many simultaneous maneuvers")
        rows.append(f.sim.observe(w.step(a), diag))
        if recovering:
            pos = w.x.copy()
    totals = f.sim.totals(rows, w.c)

    if not (
        0
        <= totals["met_boat_s"]
        <= len(rows) * w.c["dt"] * len(w.boats) - totals["lost_boat_s"]
    ):
        raise ValueError("inconsistent boat-time accounting")

    def lost(start, end):
        return sum(r["lost"] for r in rows[start - 1 : end - 1]) * w.c["dt"]

    return view, dict(
        env=seed,
        case=case,
        train=SEEDS[seed],
        timing=timing,
        standby=i + 1 if i is not None else 0,
        met_pct=100 * totals["met_boat_s"] / (len(rows) * w.c["dt"] * len(w.boats)),
        **totals,
        pre_lost=lost(1, START),
        handover_lost=lost(START, END),
        post_lost=lost(END, len(rows) + 1),
        first_move=deployed,
        arrived=first_arrival,
        steered=steering,
        peak_moves=peak,
    )


def job(args):
    f.torch.set_num_threads(1)
    seed, case = args
    records = []
    initial = None
    for timing, candidate in [("repeat", None), ("sinr2", None)] + [
        (t, i) for t in TIMES for i in range(2)
    ]:
        view, row = flight(seed, case, timing, candidate)
        if records:
            assert view == initial
        else:
            initial = view
        records.append(row)
    return initial, records


def masked(v):
    v = deepcopy(v)
    for o in v["standby_options"]:
        o.pop("survey_radio_silence")
    return v


def run(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    jobs = [(s, c) for s in SEEDS for c in CASES]
    views = {}
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for (s, c), (v, r) in zip(jobs, pool.map(job, jobs)):
            views[f"{s}_{c}"] = v
            if c == CASES[-1]:
                assert masked(v) == masked(views[f"{s}_{CASES[0]}"])
            rows.extend(r)
            print(
                s,
                c,
                [
                    (
                        z["timing"],
                        z["standby"],
                        z["handover_lost"],
                        z["lost_boat_s"],
                        z["arrived"],
                    )
                    for z in r
                ],
                flush=True,
            )
    f.io.save(out / "views.json", views)
    with (out / "branches.csv").open("w", newline="", encoding="utf-8") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("results/relief_offline"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    run(a.out, a.workers)
