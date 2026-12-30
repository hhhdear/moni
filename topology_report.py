"""Offline paired metrics. Candidate identification is separate from scoring."""

import csv
from collections import Counter

import numpy as np

from study_eval import rank
from study_report import METRICS, paired, values
from topology_check import ENV, OUT, TYPES, io, setup

PRIMARY = TYPES[2:]


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


def choose(slot, visible):
    select = {
        "Repeat": 0,
        "Fixed6": next((i for i, r in enumerate(visible) if r["uav"] == 6), 0),
    }
    for k in ("energy", "sinr", "topology"):
        select[k] = (
            max(range(len(visible)), key=lambda i: visible[i]["features"][k])
            if slot
            else 0
        )
    for h in ("10", "60", "120"):
        select[h] = (
            min(range(len(visible)), key=lambda i: rank(visible[i]["forecast"][h]))
            if slot
            else 0
        )
    select["Timing"] = select["Fixed6"] if slot == 31 else select["60"]
    return select


def process(rec):
    d = rec["data"]
    opts = d["candidates"]
    visible = [{k: v for k, v in o.items() if k != "actual"} for o in opts]
    picks = choose(d["slot"], visible)
    if not all(picks[h] == v for h, v in d["picks"].items()):
        raise ValueError("forecast mismatch")
    if d["slot"] and not 2 <= len({o["uav"] for o in opts}) == len(opts) <= 4:
        raise ValueError("invalid role candidates")
    # Only offline benchmarks use actual outcomes.
    a = np.array([values(o["actual"]) for o in opts])
    picks["Oracle"] = min(range(len(opts)), key=lambda i: rank(opts[i]["actual"]))
    picks["QoSOracle"] = min(
        range(len(opts)), key=lambda i: (-a[i, 0], a[i, 1], a[i, 3])
    )
    out = {k: a[i] for k, i in picks.items()}
    out["Random"] = a.mean(0)
    out["CFPPO"] = values(rec["base"])
    return out, picks, a


def main():
    raw, details, summary, compare = [], [], [], []
    records = {}
    for s in ENV:
        for t in TYPES:
            r = io.read(OUT / f"{s}_{t}.json")
            if (s, t) != (r["seed"], r["case"]) or setup(s, t)[1] != r["geometry"]:
                raise ValueError((s, t))
            out, picks, a = process(r)
            records[s, t] = out, picks, a
            d = r["data"]
            base = {"env": s, "case": t, "train": r["train"], "slot": d["slot"]}
            opts = d["candidates"]
            for i, o in enumerate(opts):
                details.append(
                    dict(
                        **base,
                        idx=i,
                        uav=o["uav"],
                        action=o.get("action"),
                        steps=o.get("steps"),
                        **dict(zip(METRICS, a[i])),
                    )
                )
            for k, v in out.items():
                uav = opts[picks[k]]["uav"] if k in picks else None
                identity = r["geometry"]["ids"][uav - 1] if uav else None
                raw.append(
                    dict(
                        **base,
                        method=k,
                        idx=picks.get(k),
                        uav=uav,
                        physical=identity,
                        **dict(zip(METRICS, v)),
                    )
                )
    for label, types in [(t, [t]) for t in TYPES] + [("T2-T6", PRIMARY)]:
        means = {
            k: np.array([[records[s, t][0][k] for t in types] for s in ENV]).mean(1)
            for k in out
        }
        for k, x in means.items():
            summary.append(
                dict(case=label, method=k, n=len(ENV), **paired(x, means["Repeat"]))
            )
        methods = [
            k for k in means if k not in ("Oracle", "QoSOracle", "CFPPO", "Random")
        ]
        best = min(
            methods,
            key=lambda k: (
                means[k][:, 1].mean(),
                -means[k][:, 0].mean(),
                means[k][:, 3].mean(),
            ),
        )
        bestmet = max(methods, key=lambda k: means[k][:, 0].mean())
        b = means[best]
        diff = paired(means["Oracle"], b)
        # Same candidate must satisfy both pilot thresholds on this replay.
        wins = sum(
            np.any(
                (a[:, 1] <= 0.9 * v[best][1])
                & (a[:, 0] >= v[best][0] + 3)
                & (a[:, 1] < v[best][1])
            )
            for (s, t), (v, p, a) in records.items()
            if t in types
        )
        compare.append(
            dict(
                case=label,
                best_lost=best,
                best_met=bestmet,
                lost_reduction_pct=-100 * diff["delta_lost_boat_s"] / b[:, 1].mean()
                if b[:, 1].mean()
                else 0,
                max_met_gap=means["QoSOracle"][:, 0].mean()
                - means[bestmet][:, 0].mean(),
                both=wins,
                total=len(types) * len(ENV),
                **diff,
            )
        )
    save("summary.csv", summary)
    save("bounds.csv", compare)
    save("paired.csv", raw)
    save("candidates.csv", details)
    for t in TYPES:
        print(
            t,
            Counter(
                r["uav"] for r in raw if r["case"] == t and r["method"] == "Oracle"
            ),
        )


if __name__ == "__main__":
    main()
