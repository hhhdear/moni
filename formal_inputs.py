"""Offline generation for 30 new T7 pairs and 30 new T5/T6 blocks."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fleet_controls as c
import relief_scene as scene

FLEET = tuple(range(4101, 4131))
T7 = {4201 + i: (11, 31, 51)[i % 3] for i in range(30)}
ROOT = c.u.ROOT / "benchmarks/formal_v1"


def block(item):
    root, i = item
    seed = list(T7)[i]
    scene.SEEDS = T7
    for case in scene.CASES:
        file = root / f"{seed}_{case}.json"
        if not file.exists():
            c.io.save(file, scene.job((seed, case)))
    for j in c.jobs(FLEET)[2 * i : 2 * i + 2]:
        for method in c.CONTROLS:
            c.calculate((root, j, method))
    return i


def pack(root, out):
    out.mkdir(parents=True, exist_ok=True)
    views, rows = {}, []
    for seed in T7:
        for case in scene.CASES:
            k = f"{seed}_{case}"
            views[k], r = c.io.read(root / (k + ".json"))
            rows.extend(r)
        assert scene.masked(views[f"{seed}_T7N"]) == scene.masked(views[f"{seed}_T7S"])
    c.io.save(out / "views.json", views)
    with (out / "branches.csv").open("w", newline="", encoding="utf8") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    c.io.save(
        out / "controls.json",
        [
            c.u.metrics(c.io.read(c.u.path(root, j, m)))
            for j in c.jobs(FLEET)
            for m in c.CONTROLS
        ],
    )


def public_views(out):
    scene.SEEDS = T7
    c.u.torch.set_num_threads(1)
    out.mkdir(exist_ok=True, parents=True)
    views = {}
    for seed in T7:
        for case in scene.CASES:
            views[f"{seed}_{case}"] = scene.flight(
                seed, case, "repeat", None, view_only=True
            )
        assert scene.masked(views[f"{seed}_T7N"]) == scene.masked(views[f"{seed}_T7S"])
        print(seed, flush=True)
    c.io.save(out / "views.json", views)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--cache", type=Path, default=Path("results/formal_cache"))
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--views-only", action="store_true")
    a = p.parse_args()
    if a.views_only:
        public_views(a.out)
        raise SystemExit
    a.cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        for idx in pool.map(block, [(a.cache, i) for i in range(len(T7))]):
            print(idx + 1, "of", len(T7), flush=True)
    pack(a.cache, a.out)
