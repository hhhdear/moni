"""Exploratory leave-one-environment-out role selection. Keep paired futures together."""

from collections import Counter

import numpy as np

from study_report import SEEDS, STRESS, TEST, collect, paired, values, write


def options(d):
    opts = d["candidates"]
    picks = {"repeat": 0, **d["picks"]}
    for i in range(1, 4):
        picks[f"fixed_{i + 1}"] = i if i < len(opts) else 0
    for u in range(1, 9):
        picks[f"uav_{u}"] = next(
            (i for i, opt in enumerate(opts) if opt["uav"] == u), 0
        )
    return {k: values(opts[i]["actual"]) for k, i in picks.items()}


def select(train):
    names = list(train[0])

    def key(name):
        avg = np.mean([r[name] for r in train], axis=0)
        return (avg[1], -avg[0], avg[3])

    return min(names, key=key)


def main():
    records = collect("roles")
    pool = {}
    for (_, s, _, env, m, v), r in records.items():
        d = r["data"]
        pool[env, s, m, v] = (d["slot"] == 31, options(d))
    rows = []
    for env in TEST:
        train = [v for k, v in pool.items() if k[0] != env]
        global_choice = select([x for _, x in train])
        by_time = {
            onset: select([x for flag, x in train if flag == onset])
            for onset in (False, True)
        }
        for s in SEEDS:
            for m, v in STRESS:
                onset, x = pool[env, s, m, v]
                for kind, name in (
                    ("global", global_choice),
                    ("by_time", by_time[onset]),
                    ("repeat", "repeat"),
                ):
                    rows.append(
                        {
                            "env": env,
                            "seed": s,
                            "mode": m,
                            "scale": v,
                            "kind": kind,
                            "rule": name,
                            "met": x[name][0],
                            "lost": x[name][1],
                            "blackout": x[name][2],
                            "energy": x[name][3],
                        }
                    )
    write("crossfit.csv", rows)
    result = []
    for m, v in [*STRESS, ("all", 0)]:
        sub = [r for r in rows if m == "all" or (r["mode"], r["scale"]) == (m, v)]

        def matrix(kind, sub=sub):
            return (
                np.array(
                    [
                        [r[a] for a in ("met", "lost", "blackout", "energy")]
                        for r in sub
                        if r["kind"] == kind
                    ]
                )
                .reshape(len(TEST), -1, 4)
                .mean(1)
            )

        for kind in ("global", "by_time", "repeat"):
            counts = Counter(r["rule"] for r in sub if r["kind"] == kind)
            result.append(
                dict(
                    mode=m,
                    scale=v,
                    kind=kind,
                    choices=str(dict(counts)),
                    **paired(matrix(kind), matrix("repeat")),
                )
            )
    write("crossfit_summary.csv", result)


if __name__ == "__main__":
    main()
