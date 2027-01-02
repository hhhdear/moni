"""Offline analysis from shareable tables. No API credentials or raw requests."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

import formal_run as run
from formal_learned import KINDS

plan, io, cue = run.plan, run.io, run.cue
GROUPS = run.c.CONTROLS + KINDS + run.u.LIVE
PRIMARY = {("fleet", "rule_event"), ("fleet", "llm_periodic"), ("t7", "llm_masked")}
NBOOT = 10000


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


def unique(rows, keys, expected):
    data = {tuple(str(r[x]) for x in keys): r for r in rows}
    if set(data) != expected or len(data) != len(rows):
        raise ValueError(f"缺失、多余或重复数据 {keys}")
    return data


def draws(train):
    rng = np.random.default_rng(41014201)
    return np.column_stack(
        [
            rng.choice(ids, (NBOOT, len(ids)))
            for s in sorted(set(train))
            if len(ids := np.flatnonzero(np.array(train) == s))
        ]
    )


def contrast(values, indices, maximize):
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("指标非有限")
    wins = int(np.sum(x > 0 if maximize else x < 0))
    ties = int(np.sum(x == 0))
    n = len(x)
    p = binomtest(wins, n - ties).pvalue if ties < n else 1.0
    lo, hi = np.quantile(x[indices].mean(1), [0.025, 0.975])
    leave = (x.sum() - x) / (n - 1)
    return {
        "seeds": n,
        "delta": x.mean(),
        "ci_low": lo,
        "ci_high": hi,
        "wins": wins,
        "ties": ties,
        "losses": n - wins - ties,
        "sign_p": p,
        "leave_min": leave.min(),
        "leave_max": leave.max(),
        "holm_p": None,
    }


def holm(rows):
    tests = sorted(
        [
            r
            for r in rows
            if (r["study"], r["control"]) in PRIMARY
            and r["metric"] == "lost_boat_s"
            and r["case"] == "all"
        ],
        key=lambda x: x["sign_p"],
    )
    if len(tests) != len(PRIMARY):
        raise ValueError("缺少预设的主对比")
    last = 0.0
    for i, r in enumerate(tests):
        last = max(last, min(1.0, (len(tests) - i) * r["sign_p"]))
        r["holm_p"] = last


def stats(study, rows, methods, seeds, cases, treatment, metrics):
    data = unique(
        rows,
        ("env", "case", "method"),
        {(str(s), t, m) for s in seeds for t in cases for m in methods},
    )
    indices = draws(list(seeds.values()))
    results, means, paired = [], [], []
    for subset in ("all", *cases):
        scope = cases if subset == "all" else (subset,)
        values = {}
        for m in methods:
            values[m] = np.array(
                [
                    [
                        np.mean([float(data[str(s), t, m][k]) for t in scope])
                        for k in metrics
                    ]
                    for s in seeds
                ]
            )
            means.append(
                dict(
                    study=study,
                    case=subset,
                    method=m,
                    seeds=len(seeds),
                    **dict(zip(metrics, values[m].mean(0), strict=True)),
                )
            )
        for m in methods:
            if m == treatment:
                continue
            delta = values[treatment] - values[m]
            base = {"study": study, "case": subset, "method": treatment, "control": m}
            for seed, v in zip(seeds, delta, strict=True):
                paired.append(
                    {
                        **base,
                        "env": seed,
                        "train": seeds[seed],
                        **{"delta_" + k: x for k, x in zip(metrics, v, strict=True)},
                    }
                )
            for k, v in zip(metrics, delta.T, strict=True):
                results.append(
                    {**base, "metric": k, **contrast(v, indices, k == "met_pct")}
                )
    return means, results, paired


def notices(out):
    views = io.read(plan.ROOT / "views.json")
    records = {}
    raw = read(out / "notices.csv")
    expected = {name: v for name, v in cue.jobs(views, plan.T7)}
    if len(raw) != len(expected) or {r["request"] for r in raw} != set(expected):
        raise ValueError("T7 记录不完整")
    for r in raw:
        name = r["request"]
        v = expected[name]
        if r["status"] == "unknown":
            raise ValueError(name)
        valid = r["status"] == "ok" and float(r["seconds"]) <= run.f.DEADLINE
        proposed = int(r["proposed"]) if r["proposed"] else None
        selected = proposed if valid else cue.choose(v, False)
        if (
            str(valid) != r["timely"]
            or selected != int(r["selected"])
            or selected not in cue.options(v)
        ):
            raise ValueError(name)
        records[name] = {
            **r,
            "selected": selected,
            "timely": valid,
            "proposed": proposed,
            **{k: int(r[k]) if r[k] else None for k in run.u.TOTAL_KEYS},
        }
    data = cue.read_branches(plan.ROOT / "branches.csv", plan.T7)
    for (name, _, _), row in data.items():
        if int(row["train"]) != plan.T7[int(row["env"])] or name not in views:
            raise ValueError(name)
    folder = out / "analysis/t7"
    folder.mkdir(parents=True, exist_ok=True)
    cue.report(folder, views, records, True, data, plan.T7)
    if list(folder.glob("*.latest.csv")):
        raise ValueError("请关闭表格并移走旧的 .latest.csv 后重新汇总")
    return read(folder / "scores.csv")


def fleet_rows(out):
    rows = (
        io.read(plan.ROOT / "controls.json")
        + io.read(plan.ROOT / "learned.json")
        + read(out / "online.csv")
    )
    jobs = set(run.JOBS)
    for r in rows:
        if (int(r["env"]), r["case"], int(r["train"])) not in jobs:
            raise ValueError("不匹配的训练种子")
        lost, met = float(r["lost_boat_s"]), float(r["met_boat_s"])
        if not (
            0 <= met <= 14400 - lost <= 14400
            and abs(float(r["met_pct"]) - met / 144) < 1e-7
        ):
            raise ValueError("错误的艇秒统计")
    return rows


def analyze(out):
    prog = io.read(out / "progress.json")
    if not prog["complete"] or prog["unknown"]:
        raise ValueError("未完成，不能生成正式统计")
    if io.read(out / "settings.json")["views"] != io.digest(
        io.read(plan.ROOT / "views.json")
    ):
        raise ValueError("T7 观测与本次实验不一致")
    folder = out / "analysis"
    t7 = notices(out)
    fleet = fleet_rows(out)
    columns = ["lost_boat_s", "met_pct", "blackout_s", "energy_kj"]
    a = stats(
        "t7",
        t7,
        cue.BASE + cue.LIVE,
        plan.T7,
        plan.scene.CASES,
        "llm_notice",
        columns + ["handover_lost"],
    )
    b = stats(
        "fleet",
        fleet,
        GROUPS,
        {s: k for s, t, k in run.JOBS},
        ("T5", "T6"),
        "llm_event",
        columns + ["calls", "tokens", "seconds"],
    )
    holm(a[1] + b[1])
    run.table(folder / "fleet.csv", fleet)
    for file, x, y in zip(("summary", "contrasts", "pairs"), a, b, strict=True):
        # Use one common header for metrics that differ between panels.
        fields = dict.fromkeys(k for r in x + y for k in r)
        run.table(folder / (file + ".csv"), [{**fields, **r} for r in x + y])
    usage = []
    for file in ("notices", "requests"):
        req = read(out / (file + ".csv"))
        if len(req) != len({r["request"] for r in req}):
            raise ValueError("重复请求")
        for status in ["all", *sorted({r["status"] for r in req})]:
            group = [r for r in req if status in ("all", r["status"])]
            times = [float(r["seconds"]) for r in group if r["seconds"]]
            usage.append(
                {
                    "stage": file,
                    "status": status,
                    "n": len(group),
                    "timely": sum(r["timely"] == "True" for r in group),
                    "known_tokens": sum(int(r["total_tokens"] or 0) for r in group),
                    "known_usage": sum(bool(r["total_tokens"]) for r in group),
                    "median_s": np.median(times) if times else None,
                    "p95_s": np.quantile(times, 0.95) if times else None,
                }
            )
    run.table(folder / "costs.csv", usage)
    for r in a[1] + b[1]:
        if r["holm_p"] is not None:
            print(
                r["study"],
                r["control"],
                f"失联差 {r['delta']:.2f}, 95% CI [{r['ci_low']:.2f},{r['ci_high']:.2f}], Holm p={r['holm_p']:.4g}",
            )
    print("汇总已保存", folder.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=run.OUT)
    analyze(p.parse_args().out)
