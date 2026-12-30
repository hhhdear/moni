"""Offline, standard-library audit of the frozen six paired fleet scenarios."""

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
D = HERE / "data"
LIVE = HERE.parents[1] / "results/fleet_live_v1"
SCENES = [
    (str(seed), case, str(train))
    for seed, train in [(3501, 11), (3502, 31), (3503, 51)]
    for case in ("T5", "T6")
]
METHODS = (
    "hover",
    "greedy",
    "qos_greedy",
    "ippo",
    "qippo",
    "mrlmn",
    "cfppo",
    "repeat",
    "sinr2",
    "rule_once",
    "rule_periodic",
    "rule_event",
    "llm_once",
    "llm_periodic",
    "llm_event",
)
METRICS = ("lost_boat_s", "met_pct", "blackout_s", "energy_kj", "mean_fill")


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def datafile(name, rows, build):
    dest = D / name
    if build:
        with dest.open("w", newline="", encoding="utf-8-sig") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    stored = read(dest)
    assert len(stored) == len(rows), name
    for a, b in zip(stored, rows):
        for k, v in b.items():
            assert (
                math.isclose(float(a[k]), v, abs_tol=1e-7)
                if isinstance(v, (int, float))
                else a[k] == v
            ), (name, k, v, a[k])


def audit(build=False):
    complete = json.loads((LIVE / "progress.json").read_text(encoding="utf-8"))
    assert complete["complete"] and complete["unknown"] == 0 and complete["paired"] == 6
    base, live = read(D / "classical.csv"), read(LIVE / "episodes.csv")
    assert len(base) == 42 and len(live) == 48
    pairs = {
        (tuple(z[k] for k in ("env", "case", "train")), z["method"]): z
        for z in base + live
    }
    assert len(pairs) == 90 and set(pairs) == {(c, m) for c in SCENES for m in METHODS}
    for z in pairs.values():
        assert math.isclose(100 * float(z["met_boat_s"]) / 14400, float(z["met_pct"]))
        assert (
            12 * float(z["blackout_s"])
            <= float(z["lost_boat_s"])
            <= 14400 - float(z["met_boat_s"])
        )
    data = []
    diffs = []
    for m in METHODS:
        cases = [pairs[c, m] for c in SCENES]
        r = dict(
            method=m,
            n=len(cases),
            **{k: mean(float(z[k]) for z in cases) for k in METRICS},
        )
        data.append(r)
        if m == "llm_event":
            continue
        for c in SCENES:
            a, b = pairs[c, "llm_event"], pairs[c, m]
            diffs.append(
                dict(
                    env=c[0],
                    case=c[1],
                    train=c[2],
                    control=m,
                    **{"delta_" + k: float(a[k]) - float(b[k]) for k in METRICS},
                )
            )
    datafile("summary.csv", data, build)
    datafile("paired.csv", diffs, build)
    for z in read(LIVE / "summary.csv"):
        r = next(r for r in data if r["method"] == z["method"])
        for k in METRICS[:-1]:
            assert math.isclose(float(z[k]), r[k])
    reqs = read(LIVE / "requests.csv")
    raw = {z["request"]: z for z in reqs}
    assert len(raw) == len(reqs) == complete["unique_attempts"] == 64
    assert (
        sum(int(z["total_tokens"]) for z in reqs) == complete["known_tokens"] == 108040
    )
    valid = [z for z in reqs if z["status"] == "ok"]
    assert len(valid) == 62 and sum(float(z["seconds"]) <= 10 for z in valid) == 61
    u = [z for z in read(LIVE / "updates.csv") if z["method"].startswith("llm_")]
    assert {z["request"] for z in u} == set(raw)
    for z in u:
        assert all(
            raw[z["request"]][k] == z[k]
            for k in ("roles", "seconds", "status", "total_tokens")
        )
    for c in SCENES:
        initial = [
            z for z in u if z["env"] == c[0] and z["case"] == c[1] and z["slot"] == "32"
        ]
        assert len(initial) == 3 and len({z["request"] for z in initial}) == 1
    for m in ("llm_once", "llm_periodic", "llm_event"):
        z = [x for x in u if x["method"] == m]
        row = next(a for a in read(LIVE / "summary.csv") if a["method"] == m)
        assert len(z) == int(row["calls"]) and sum(
            x["applied"] == "True" for x in z
        ) == int(row["applied"])
        assert sum(x["changed"] == "True" and x["slot"] != "32" for x in z) == int(
            row["changes_after_initial"]
        )
        assert sum(int(x["total_tokens"]) for x in z) == int(row["tokens"])
    for m in ("llm_periodic", "rule_event", "repeat", "sinr2"):
        x = [z["delta_lost_boat_s"] for z in diffs if z["control"] == m]
        print(
            m,
            "mean, median, W/T/L",
            round(mean(x), 2),
            median(x),
            sum(t < 0 for t in x),
            x.count(0),
            sum(t > 0 for t in x),
        )
    trace = read(D / "3501_T6.csv")
    assert [int(z["slot"]) for z in trace] == list(range(1, 241))
    for m in ("llm_periodic", "llm_event"):
        ref = pairs[SCENES[1], m]
        assert sum(int(z[m + "_lost"]) for z in trace) * 5 == int(ref["lost_boat_s"])
        assert sum(int(z[m + "_met"]) for z in trace) * 5 == int(ref["met_boat_s"])
    aux = read(D / "supplement.csv")
    for label in ("fast", "initial_llm_then_rule"):
        cases = [z for z in aux if z["method"] == label]
        assert len(cases) == 6
        print(
            label,
            round(mean(float(z["lost_boat_s"]) for z in cases), 2),
            round(mean(float(z["met_pct"]) for z in cases), 2),
        )
    print("OK | 90 episodes, 6 matched scenarios, 15 methods, 64 unique requests")


if __name__ == "__main__":
    import sys

    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    audit(build="--rebuild" in sys.argv)
