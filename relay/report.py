"""配对统计和绘图。读取已生成的结果，不会触发模型请求。"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .qos import QOS_POLICIES, qos_planning

CONTRASTS = [
    ("periodic", "energy"),
    ("event", "periodic"),
    ("memory", "event"),
    ("online", "memory"),
]
METRICS = (
    "loss_boat_seconds",
    "objective",
    "coverage",
    "mbps",
    "eta",
    "cost_j",
    "worst",
    "requests",
)


QOS_METRICS = (
    "qos_met",
    "qos_fill",
    "qos_score",
    "unmet_boat_seconds",
    "shared_mbps",
    "shortfall_mbit",
)


def metric_names(base, config=None):
    return METRICS + QOS_METRICS if qos_planning(config or {}, base) else METRICS


def read(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def paired(roots):
    """同一训练种子内先配对相同外生输入，再等权汇总训练种子。"""
    groups = defaultdict(lambda: defaultdict(list))
    seen = set()
    previous = None
    for root in roots:
        settings = json.loads((root / "settings.json").read_text(encoding="utf8"))
        args = settings["args"]
        protocol = (
            settings["config"],
            args["randomize"],
            args["measured"],
            args.get("action_mode", "sample"),
            args.get("low_kind", "energy"),
        )
        if previous is not None and protocol != previous:
            raise ValueError("不能合并不同实验配置的汇总，请分别生成报告")
        previous = protocol
        rows = read(root / "summary.csv")
        indexed = {(r["scenario"], r["seed"], r["method"]): r for r in rows}
        if len(rows) != len(indexed):
            raise ValueError("重复的场景/种子/方法")
        base = args.get("low_kind", "energy")
        contrasts = CONTRASTS.copy()
        use_qos = qos_planning(settings["config"], base)
        if use_qos:
            contrasts.extend((m, base) for m in ("event", "memory", "online"))
        for a, b in contrasts:
            if b == "energy":
                b = base
            for (scenario, seed, method), r in indexed.items():
                if method != a or (scenario, seed, b) not in indexed:
                    continue
                other = indexed[scenario, seed, b]
                checks = ["trace", "low_sha", "teacher"]
                if b != base:
                    checks += ["selector_sha", "backend", "model"]
                if use_qos:
                    if r["low_kind"] != base or other["low_kind"] != base:
                        raise ValueError("在线组的低层类型与设置不符")
                    checks += ["action_mode"]
                if any(r[k] != other[k] for k in checks):
                    raise ValueError("禁止配对不同轨迹、低层模型或选择器")
                key = (
                    scenario,
                    a + "-" + b,
                    r["backend"],
                    r["model"],
                    r["teacher"],
                    r["selector_backend"],
                    r.get("teacher_model", ""),
                    base,
                    "" if base in QOS_POLICIES else r.get("kd_schedule", "") or "linear",
                )
                ident = (key, r["train_seed"], seed)
                if ident in seen:
                    raise ValueError("检测到重复配对，不能作为独立重复")
                seen.add(ident)
                groups[key][r["train_seed"]].append(
                    [float(r[k]) - float(other[k]) for k in metric_names(base, settings["config"])]
                )
    return groups


def summary(roots, output, seed=0):
    groups = paired(roots)
    rng = np.random.default_rng(seed)
    with output.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "scenario",
                "delta",
                "backend",
                "model",
                "teacher",
                "selector_backend",
                "teacher_model",
                "low_kind",
                "kd_schedule",
                "metric",
                "seeds",
                "pairs",
                "mean_difference",
                "ci_low",
                "ci_high",
            ]
        )
        for key, values in sorted(groups.items()):
            data = [np.array(v) for v in values.values()]
            mean = np.mean([x.mean(0) for x in data], 0)
            bounds = None
            if len(data) >= 2:
                reps = []
                for _ in range(2000):
                    pick = rng.choice(len(data), len(data))
                    reps.append(
                        np.mean(
                            [
                                data[j][rng.integers(len(data[j]), size=len(data[j]))].mean(0)
                                for j in pick
                            ],
                            0,
                        )
                    )
                bounds = np.quantile(reps, [0.025, 0.975], axis=0)
            for j, metric in enumerate((METRICS + QOS_METRICS)[: len(mean)]):
                limits = ["", ""] if bounds is None else bounds[:, j]
                writer.writerow([*key, metric, len(data), sum(map(len, data)), mean[j], *limits])


def plot(root, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    settings = json.loads((root / "settings.json").read_text(encoding="utf8"))
    c = settings["config"]
    if (root / "training.csv").exists():
        rows = read(root / "training.csv")
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([float(r["objective"]) for r in rows])
        ax.set(
            xlabel="Episode index",
            ylabel="P2",
            title=f"Training / {settings['args']['kind']} / {settings['args']['provider']}",
        )
        fig.tight_layout()
        fig.savefig(folder / "training.png", dpi=160)
        plt.close(fig)
        return
    runs = defaultdict(list)
    for row in read(root / "summary.csv"):
        runs[row["scenario"], row["seed"]].append(row)
    for (scenario, seed), group in runs.items():
        fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
        ax = axes.flat
        records = [read(root / scenario / seed / r["method"] / "slots.csv") for r in group]
        seconds = np.arange(len(records[0])) * c["dt"]
        names = [r["method"] for r in group]
        demand = float(group[0].get("demand_mbps") or 0)
        for i, (key, title) in enumerate(
            [
                ("coverage", "USV coverage"),
                ("qos_met", f"USVs meeting {demand:.2f} Mbit/s")
                if demand
                else ("mbps", "Access rate (Mbit/s)"),
                ("worst", "Worst coverage after one removal"),
                ("peak_risk", "Peak risk"),
                ("eta", "Connected UAV fraction"),
            ]
        ):
            mat = np.array([[float(s[key]) for s in slots] for slots in records])
            heat = ax[i].imshow(
                mat,
                cmap="magma" if key == "peak_risk" else "viridis",
                aspect="auto",
                interpolation="nearest",
                vmin=0,
                vmax=mat.max() or 1 if key == "mbps" else 1,
                extent=(0, len(seconds) * c["dt"], len(group) - 0.5, -0.5),
            )
            ax[i].set_yticks(range(len(names)), names)
            ax[i].set_title(title)
            ax[i].set_xlabel("Seconds")
            fig.colorbar(heat, ax=ax[i], fraction=0.035)
        metric = "unmet_boat_seconds" if demand else "loss_boat_seconds"
        lost = np.array([float(r[metric]) for r in group])
        bars = ax[5].barh(names, lost, color="#19697b")
        ax[5].invert_yaxis()
        ax[5].set_xlim(0, max(lost.max() * 1.5, 1))
        ax[5].bar_label(
            bars,
            labels=[f"{x:g} ({r['requests']} calls)" for r, x in zip(group, lost, strict=True)],
            padding=3,
            fontsize=8,
        )
        ax[5].set_title(
            "Boat-seconds below demand (planner calls)"
            if demand
            else "Boat-seconds lost (planner calls)"
        )
        fig.suptitle(
            f"{scenario} / seed {seed} / {group[-1]['source']} / provider: {settings['args']['provider']}"
        )
        fig.savefig(folder / f"{scenario}-{seed}.png", dpi=145)
        plt.close(fig)
        # 每种方法独立保留轨迹、电量与真实生效时间。
        for r in group:
            path = root / scenario / seed / r["method"]
            slots = read(path / "slots.csv")
            pos = np.array([json.loads(s["uav"]) for s in slots])
            energy = np.array([json.loads(s["energy_j"]) for s in slots])
            fig = plt.figure(figsize=(12, 5), layout="constrained")
            xyz = fig.add_subplot(121, projection="3d")
            battery = fig.add_subplot(122)
            for i in range(pos.shape[1]):
                xyz.plot(
                    pos[:, i, 0] / 1000,
                    pos[:, i, 1] / 1000,
                    pos[:, i, 2],
                    marker=".",
                    markevery=[0, -1],
                )
                battery.plot(seconds, energy[:, i] / 1000, label=f"U{i + 1}")
            for event in map(
                json.loads, (path / "events.jsonl").read_text(encoding="utf8").splitlines()
            ):
                if event["kind"] == "feedback":
                    battery.axvline((event["start"] - 1) * c["dt"], ls=":", lw=1, color="grey")
            xyz.set(xlabel="x (km)", ylabel="y (km)", zlabel="z (m)")
            battery.axhline(c["critical"] / 1000, color="black", ls="--")
            battery.set(xlabel="Seconds", ylabel="Remaining energy (kJ)")
            battery.legend(fontsize=8, ncol=2)
            fig.suptitle(
                f"{scenario} / {seed} / {r['method']} / {r['source']} / teacher: {r['teacher']} / online: {r['backend']}"
            )
            fig.savefig(folder / f"{scenario}-{seed}-{r['method']}.png", dpi=135)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    runs = [p for p in args.runs if (p / "summary.csv").exists()]
    if runs:
        summary(runs, args.out / "paired.csv")
    if args.plot:
        for idx, p in enumerate(args.runs):
            plot(p, args.out / str(idx))
