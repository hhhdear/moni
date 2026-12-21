"""本地通信压力测试。所有训练和测试均禁用教师与网络调用。"""

import argparse
import csv
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .report import read
from .scenarios import NAMES

BASE = ("hover", "greedy", "qos_greedy")
LEARN = ("ippo", "qippo", "cfppo")
SCORES = (
    "qos_met",
    "qos_fill",
    "unmet_boat_seconds",
    "shortfall_mbit",
    "shared_mbps",
    "coverage",
    "loss_boat_seconds",
    "objective",
    "qos_score",
    "cost_j",
)


def summarize(paths, out):
    """逐轨迹核对外生输入。按训练种子等权，基准只计一次。"""
    groups = defaultdict(lambda: defaultdict(dict))
    traces = {}
    for path in paths:
        for r in read(path / "summary.csv"):
            key = r["scenario"], r["seed"]
            if traces.setdefault(key, r["trace"]) != r["trace"]:
                raise ValueError("同一场景和种子使用了不同轨迹")
            runs = groups[r["scenario"], r["method"]][r["train_seed"]]
            if key in runs:
                raise ValueError("重复的训练种子和评估轨迹")
            runs[key] = r
    rows = []
    for (scenario, method), models in sorted(groups.items()):
        keys = {k for k in traces if k[0] == scenario}
        if any(set(runs) != keys for runs in models.values()):
            raise ValueError("配对测试轨迹不完整")
        sample = next(iter(next(iter(models.values())).values()))
        row = dict(
            scenario=scenario,
            method=method,
            source=sample["source"],
            demand_mbps=sample["demand_mbps"],
            ship_loss_db=sample["ship_loss_db"],
            train_seeds=len(models) if method in LEARN else 0,
            trajectories=len(keys),
        )
        for metric in SCORES:
            row[metric] = mean(
                mean(float(r[metric]) for r in runs.values()) for runs in models.values()
            )
        if method in LEARN:
            for base in BASE:
                baseline = groups.get((scenario, base), {}).get("", {})
                if set(baseline) != keys:
                    raise ValueError("缺少完整对照组 " + base)
                gaps = [
                    float(r["qos_met"]) - float(baseline[key]["qos_met"])
                    for runs in models.values()
                    for key, r in runs.items()
                ]
                row[base + "_delta_pp"] = 100 * mean(gaps)
                row[base + "_wins"] = sum(x > 1e-12 for x in gaps)
                row[base + "_ties"] = sum(math.isclose(x, 0, abs_tol=1e-12) for x in gaps)
                row[base + "_losses"] = sum(x < -1e-12 for x in gaps)
        rows.append(row)
    with out.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(
            f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-seeds", nargs="+", type=int, default=[11])
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--seed", type=int, default=300)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--scenarios", choices=NAMES, nargs="+", default=["S9", "S10", "S11"])
    p.add_argument("--config", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if min(a.episodes, a.repeats) < 1 or len(set(a.train_seeds)) != len(a.train_seeds):
        p.error("回合与重复次数需为正，训练种子不可重复")
    if len(set(a.scenarios)) != len(a.scenarios):
        p.error("场景不可重复")
    if any(max(s, a.seed) < min(s + a.episodes, a.seed + a.repeats) for s in a.train_seeds):
        p.error("请分离训练与评估种子区间")
    options = ["--randomize", "--provider", "none"]
    if a.config:
        options += ["--config", a.config]
    if a.resume:
        options.append("--resume")

    def run(*args):
        subprocess.run([sys.executable, "-m", "relay", *map(str, (*args, *options))], check=True)

    test = [
        "run",
        "--scenarios",
        *a.scenarios,
        "--seed",
        a.seed,
        "--repeats",
        a.repeats,
        "--action-mode",
        "argmax",
    ]
    paths = [a.out / "bases"]
    run(*test, "--methods", *BASE, "--out", paths[0])
    for seed in a.train_seeds:
        models = a.out / f"models{seed}"
        for kind in LEARN:
            run(
                "train",
                kind,
                "--seed",
                seed,
                "--episodes",
                a.episodes,
                "--scenarios",
                "S1",
                "S9",
                "S10",
                "S6",
                "--out",
                models / kind,
            )
        paths.append(a.out / f"eval{seed}")
        run(*test, "--methods", *LEARN, "--models", models, "--out", paths[-1])
    for r in summarize(paths, a.out / "comparison.csv"):
        print(
            f"{r['scenario']:4} {r['method']:12} 达标 {r['qos_met']:.2%}  "
            f"覆盖 {r['coverage']:.2%}  P2 {r['objective']:.4f}"
        )


if __name__ == "__main__":
    main()
