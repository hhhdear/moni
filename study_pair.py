"""Bound gains available at onset without knowing which of two futures occurs."""

import numpy as np

from study_report import SEEDS, TEST, collect, paired, rank, values, write


def joint(static, moving):
    if not static["slot"] == moving["slot"] == 31:
        raise ValueError("Pair must branch at interference onset")
    a, b = static["candidates"], moving["candidates"]
    if [{k: v for k, v in r.items() if k != "actual"} for r in a] != [
        {k: v for k, v in r.items() if k != "actual"} for r in b
    ]:
        raise ValueError("Unpaired role or forecast observations")
    scores = np.array([[rank(r["actual"]) for r in opts] for opts in (a, b)])
    mean = scores.mean(0)
    return min(range(len(a)), key=lambda i: tuple(mean[i]))


def main():
    records = collect("roles")
    rows = []
    for env in TEST:
        for seed in SEEDS:
            pair = [
                records["cfppo", seed, 64, env, m, 2]["data"]
                for m in ("static", "moving")
            ]
            idx = joint(*pair)
            for m, d in zip(("static", "moving"), pair):
                opts = d["candidates"]
                indices = {
                    "repeat": 0,
                    "paired_oracle": idx,
                    "oracle": min(
                        range(len(opts)), key=lambda i: rank(opts[i]["actual"])
                    ),
                    **d["picks"],
                }
                for i in range(1, 4):
                    indices[f"fixed_{i + 1}"] = i if i < len(opts) else 0
                for u in range(1, 9):
                    indices[f"uav_{u}"] = next(
                        (i for i, opt in enumerate(opts) if opt["uav"] == u), 0
                    )
                for method, i in indices.items():
                    rows.append(
                        dict(
                            env=env,
                            train=seed,
                            mode=m,
                            method=method,
                            idx=i,
                            uav=opts[i]["uav"],
                            **opts[i]["actual"],
                        )
                    )
    write("paired_roles.csv", rows)
    means = {
        k: np.array([values(r) for r in rows if r["method"] == k])
        .reshape(len(TEST), len(SEEDS), 2, -1)
        .mean((1, 2))
        for k in indices
    }
    write(
        "paired_bound.csv",
        [
            dict(method=k, n=len(TEST), **paired(x, means["repeat"]))
            for k, x in means.items()
        ],
    )


if __name__ == "__main__":
    main()
