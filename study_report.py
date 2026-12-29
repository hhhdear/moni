"""Validate complete matrices; pair by environment after averaging training repeats."""

import csv
from collections import defaultdict

import numpy as np

from study_eval import (
    CONDITIONS,
    EP,
    KINDS,
    ROOT,
    SEEDS,
    STRESS,
    TEST,
    VALID,
    WINDOWS,
    flatten,
    io,
    jobs,
    rank,
)

METRICS = ("met_pct", "lost_boat_s", "blackout_s", "energy_kj")


def write(name, rows):
    with (ROOT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        out.writerows(rows)


def values(m):
    vec = np.array(
        [m["met_boat_s"] / 144, m["lost_boat_s"], m["blackout_s"], m["energy_kj"]]
    )
    if (
        not np.isfinite(vec).all()
        or (vec < 0).any()
        or vec[0] > 100
        or not 12 * vec[2] <= vec[1] <= 14400 - m["met_boat_s"]
    ):
        raise ValueError(m)
    return vec


def paired(x, y):
    # rows are independent environments, NOT training repeats
    diff = x - y
    rng = np.random.default_rng(3301)
    sims = diff[rng.integers(len(x), size=(5000, len(x)))].mean(1)
    result = {}
    for i, name in enumerate(METRICS):
        result[name] = x[:, i].mean()
        result["delta_" + name] = diff[:, i].mean()
        result["lo_" + name], result["hi_" + name] = np.percentile(
            sims[:, i], [2.5, 97.5]
        )
    return result


def collect(stage):
    records = {}
    for task in jobs(stage):
        path = ROOT / stage / ("_".join(map(str, task)) + ".json")
        rec = io.read(path)
        if list(task) != rec["job"] or task in records:
            raise ValueError(path)
        records[task] = rec
    return records


def validation():
    records = collect("validation")
    rows = []
    for k in KINDS:
        for mode, scale in CONDITIONS:
            prev = None
            for ep in EP:
                x = np.array(
                    [
                        [
                            values(records[k, s, ep, env, mode, scale]["data"])
                            for s in SEEDS
                        ]
                        for env in VALID
                    ]
                )
                means = x.mean(1)
                rows.append(
                    dict(
                        kind=k,
                        mode=mode,
                        scale=scale,
                        ep=ep,
                        n=len(VALID),
                        min_train_met=x.mean(0)[:, 0].min(),
                        max_train_met=x.mean(0)[:, 0].max(),
                        **paired(means, means if prev is None else prev),
                    )
                )
                prev = means
    write("curve.csv", rows)


def roles():
    records = collect("roles")
    rows, details = [], []
    for mode, scale in STRESS:
        groups = defaultdict(list)
        changed = defaultdict(int)
        triggered = 0
        for env in TEST:
            for s in SEEDS:
                rec = records["cfppo", s, 64, env, mode, scale]
                data = rec["data"]
                opts = data["candidates"]
                if data["slot"]:
                    triggered += 1
                    if len({opt["uav"] for opt in opts}) != len(opts) or len(opts) < 2:
                        raise ValueError(rec["job"])
                    for h in WINDOWS:
                        pick = min(
                            range(len(opts)),
                            key=lambda i: rank(opts[i]["forecast"][str(h)]),
                        )
                        if data["picks"][str(h)] != pick:
                            raise ValueError(rec["job"])
                for i, opt in enumerate(opts):
                    details.append(
                        dict(
                            env=env,
                            train=s,
                            mode=mode,
                            scale=scale,
                            slot=data["slot"],
                            idx=i,
                            uav=opt["uav"],
                            action=opt.get("action"),
                            steps=opt.get("steps"),
                            **opt["actual"],
                        )
                    )
                indices = {r["method"]: r["idx"] for r in flatten(rec, "roles")}
                for i in range(1, 4):
                    indices[f"fixed_{i + 1}"] = i if len(opts) > i else 0
                for uav in range(1, 9):
                    indices[f"uav_{uav}"] = next(
                        (i for i, o in enumerate(opts) if o["uav"] == uav), 0
                    )
                for method, i in indices.items():
                    groups[method].append(values(opts[i]["actual"]))
                    changed[method] += int(i != 0)
        means = {
            k: np.array(v).reshape(len(TEST), len(SEEDS), -1).mean(1)
            for k, v in groups.items()
        }
        for method, x in means.items():
            rows.append(
                dict(
                    mode=mode,
                    scale=scale,
                    method=method,
                    n=len(TEST),
                    triggered=triggered,
                    changed=changed[method],
                    **paired(x, means["repeat"]),
                )
            )
    write("role_summary.csv", rows)
    write("candidates.csv", details)


def training():
    rows = []
    for k in KINDS:
        for s in SEEDS:
            with (ROOT / k / str(s) / "training.csv").open(encoding="utf-8-sig") as f:
                log = list(csv.DictReader(f))
            if [int(r["episode"]) for r in log] != list(range(1, 65)) or any(
                int(r["api_attempts"]) for r in log
            ):
                raise ValueError((k, s))
            for r in log:
                rows.append(
                    dict(
                        kind=k,
                        train=s,
                        **{
                            a: r[a]
                            for a in (
                                "episode",
                                "seed",
                                "scenario",
                                "qos_met",
                                "coverage",
                                "loss",
                                "api_attempts",
                            )
                        },
                    )
                )
    write("training.csv", rows)


if __name__ == "__main__":
    training()
    validation()
    roles()
