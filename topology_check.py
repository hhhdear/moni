"""Paired offline T0-T6 S11 stress test. No LLM access."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np

from relay.radio import network
from study_eval import SEEDS, fb, io, model, roles, sim

ENV = range(3401, 3413)
TYPES = tuple(f"T{i}" for i in range(7))
OUT = Path("results/topology_v1")


def rng(seed, stream):
    return np.random.default_rng([seed, stream])


def setup(seed, case):
    c = sim.config()
    ref = fb.reference(c)
    # Fix demand, power and trace independently of the new positions.
    tr = sim.Trace(c, "S11", seed, True)
    x = np.array(c["uav"], float)
    ids = np.arange(len(x))
    if case in ("T2", "T6"):
        # One retry window of horizontal flight, capped by minimum separation.
        d = np.linalg.norm(x[:, None] - x, axis=-1)
        radius = min(
            (d[d > 0].min() - c["safe"]) / 2,
            c["horizontal_mps"] * c["dt"] * c["planner"]["window"],
        )
        r = rng(seed, 2)
        for n in range(1000):
            theta = r.uniform(-np.pi, np.pi, len(x))
            y = x.copy()
            y[:, :2] += (
                radius
                * np.sqrt(r.random((len(x), 1)))
                * np.stack((np.cos(theta), np.sin(theta)), 1)
            )
            if np.any(y < c["lower"]) or np.any(y > c["upper"]):
                continue
            net = network(
                y, tr.boats[0], tr.wave[0], c, np.ones(len(x), bool), np.ones(len(x))
            )
            if net.coverage == 1:
                x = y
                break
        else:
            raise ValueError("initially disconnected")
    if case in ("T1", "T6"):
        ids = rng(seed, 1).permutation(len(x))
        x = x[ids]
        tr.energy = tr.energy[ids]
        tr.failed = tr.failed[:, ids]
    c["uav"] = x.tolist()
    if case in ("T3", "T6"):
        r = rng(seed, 3)
        base = np.array(c["usv"], float)
        start = base[:, :2] + r.uniform(-200, 200, base[:, :2].shape)
        dist = np.linalg.norm(np.diff(tr.boats[:, :, :2], axis=0), axis=2)
        go = np.argmax(dist > 0, axis=0)
        bearing = r.uniform(-np.pi, np.pi, 2)[(base[:, 1] > 0).astype(int)]
        direction = np.stack((np.cos(bearing), np.sin(bearing)), 1)
        steps = np.maximum(0, np.arange(c["slots"])[:, None] - go)
        z = start + steps[:, :, None] * direction * 5 * c["dt"]
        lo, hi = np.array(c["lower"][:2]), np.array(c["upper"][:2])
        tr.boats[:, :, :2] = lo + np.abs((z - hi) % (2 * (hi - lo)) - (hi - lo))
    pos = np.array(ref["xyz"])
    if case in ("T4", "T6"):
        # Uniform over original deployment bounding box.
        nominal = np.array(sim.config()["uav"])[:, :2]
        pos[:2] = rng(seed, 4).uniform(nominal.min(0), nominal.max(0))
    angle = rng(seed, 5).uniform(-np.pi, np.pi) if case in ("T5", "T6") else None
    velocity = (
        np.array([0.0, 25.0, 0.0])
        if angle is None
        else 25 * np.array([np.cos(angle), np.sin(angle), 0.0])
    )
    w = fb.Sea(c, tr, online_kind="cfppo", balance=True)
    w.source = (ref["onset"], pos, velocity, 2 * ref["critical_w"])
    return w, {
        "ids": (ids + 1).tolist(),
        "x": x.tolist(),
        "source": pos.tolist(),
        "velocity": velocity.tolist(),
        "trace": tr.fingerprint(),
        "demand": w.demand,
        "power": w.source[-1],
    }


def features(w, seq):
    i = int(seq[0].argmax())
    x = w.x.copy()
    x[i] += len(seq) * w.moves[seq[0][i]]
    net = network(x, w.boats, w.wave, w.c, w.alive, w.life, balance_demand=w.demand)
    return {
        "energy": float(w.energy[i]),
        "sinr": float(net.ship[i].max()),
        "topology": float(net.coverage - net.removed[i]),
        "pos": w.x[i].tolist(),
    }


def run(job):
    seed, case = job
    s = SEEDS[(seed - ENV.start) % len(SEEDS)]
    path = OUT / f"{seed}_{case}.json"
    w, geometry = setup(seed, case)
    sha = sim.sha(Path(f"results/study_v1/cfppo/{s}/ep64.pt"))
    if path.exists():
        old = io.read(path)
        if old["sha"] != sha or old["geometry"] != geometry:
            raise ValueError(path)
        return path.name
    a = model("cfppo", s, 64)
    base = fb.base(deepcopy(w), "cfppo", a)
    data = roles(w, a, describe=features)
    sim.save(
        path,
        {
            "seed": seed,
            "case": case,
            "train": s,
            "sha": sha,
            "geometry": geometry,
            "base": base,
            "data": data,
        },
    )
    return path.name


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        for i, name in enumerate(
            pool.map(run, [(s, t) for s in ENV for t in TYPES]), 1
        ):
            print(i, name, flush=True)
