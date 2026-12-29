"""Fit a one-split contextual policy on paired S11 outcomes. No API requests."""

import argparse
import csv
import itertools
import json
from datetime import datetime
from pathlib import Path
from statistics import mean

DEV = Path("results/s11_multiscale/20261229_104755_607223/summary.csv")
ARCHIVES = [Path("results/llm_paths_blackout"), Path("results/llm_paths_overload_v1")]
ARMS = ("local", "low", "high")
POLICIES = {"selector": ARMS, "hybrid": ("physical", *ARMS)}
CAP = 14400


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def features(state):
    """Only information available before calling the provider."""
    hops = state["hops_to_ship"]
    rates = state["received_mbps"]
    margins = sorted((r[0] for r in state["ship_margin_db"]), reverse=True)
    return {
        "blackout": int(max(rates) == 0),
        "max_hops": max(hops),
        "disconnected_uavs": hops.count(0),
        "min_life": min(state["remaining_slots"]),
        "second_ship_margin": margins[1],
        "mean_fill": mean(min(1, v / state["demand_mbps"]) for v in rates),
        "wave": state["wave_m"],
    }


def utility(r):
    # Only the coverage and two service terms in relay.qos.terms.
    return (
        1
        - float(r["lost_boat_s"]) / CAP
        + 0.5 * (float(r["met_boat_s"]) / CAP + float(r["mean_fill"]))
    )


def load_cases(summary, roots):
    cases = {}
    with summary.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            a = r["level"]
            if a not in ("local", "physical") and r["method"] != "multi":
                continue
            seed = int(r["seed"])
            group = cases.setdefault(seed, {})
            if a in group:
                raise ValueError(f"Duplicate {seed}/{a}")
            group[a] = r
    if not cases:
        raise ValueError("Empty replay")
    for seed, group in cases.items():
        if not {*ARMS, "physical"} <= group.keys():
            raise ValueError(f"Unpaired seed {seed}")
        folders = [
            p / str(seed) for p in roots if (p / str(seed) / "low.json").is_file()
        ]
        if len(folders) != 1:
            raise ValueError(f"Missing or ambiguous prompt {seed}")
        prompts = [
            read(folders[0] / (a + ".json"))["body"]["messages"][:2]
            for a in ("low", "high")
        ]
        if prompts[0] != prompts[1]:
            raise ValueError("Different observations")
        group["x"] = features(json.loads(prompts[0][1]["content"]))
    return cases


def predict(rule, x):
    return (
        rule["left"]
        if rule["feature"] is None or x[rule["feature"]] <= rule["threshold"]
        else rule["right"]
    )


def fit(train, arms):
    """Full-information policy learning. At least two training trajectories per leaf."""

    def best(group):
        def value(a):
            return (
                sum(utility(g[a]) for g in group),
                -sum(int(g[a]["calls"]) for g in group),
            )

        return max(arms, key=value)

    def quality(rule):
        rows = [g[predict(rule, g["x"])] for g in train]
        return (
            round(sum(utility(r) for r in rows), 12),
            -sum(int(r["calls"]) for r in rows),
        )

    initial = best(train)
    rule = {"feature": None, "threshold": None, "left": initial, "right": initial}
    for name in train[0]["x"]:
        values = sorted({g["x"][name] for g in train})
        for x, y in itertools.pairwise(values):
            t = (x + y) / 2
            left = [g for g in train if g["x"][name] <= t]
            right = [g for g in train if g["x"][name] > t]
            if min(len(left), len(right)) < 2:
                continue
            trial = {
                "feature": name,
                "threshold": t,
                "left": best(left),
                "right": best(right),
            }
            if quality(trial) > quality(rule):
                rule = trial
    return rule


def evaluate(dev, test=None):
    if test is not None and set(dev) & set(test):
        raise ValueError("Training/test seed overlap")
    rows = []
    folds = {}
    cases = dev if test is None else test
    for seed, g in sorted(cases.items()):
        train = [v for k, v in sorted(dev.items()) if k != seed]
        rules = {name: fit(train, arms) for name, arms in POLICIES.items()}
        folds[seed] = rules
        choices = {a: a for a in (*ARMS, "physical")}
        if all("max" in v for v in cases.values()):
            choices["max"] = "max"
        choices["event_rule"] = "physical" if g["x"]["blackout"] else "low"
        choices.update({k: predict(rule, g["x"]) for k, rule in rules.items()})
        for method, choice in choices.items():
            r = g[choice]
            rows.append(
                {
                    "seed": seed,
                    "event": r["event"],
                    "policy": method,
                    "choice": choice,
                    "utility": utility(r),
                    "met_pct": float(r["met_boat_s"]) / 144,
                    "lost_boat_s": float(r["lost_boat_s"]),
                    "blackout_s": float(r["blackout_s"]),
                    "energy_kj": float(r["energy_kj"]),
                    "calls": int(r["calls"]),
                    "tokens": int(r["tokens"])
                    if r["tokens"]
                    else (None if int(r["calls"]) else 0),
                }
            )
    return rows, folds


def write(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test", type=Path, help="New multiscale summary.csv")
    p.add_argument("--batch", type=Path, help="New live archive")
    p.add_argument("--out", type=Path, default=Path("results/s11_selector"))
    a = p.parse_args()
    if bool(a.test) != bool(a.batch):
        p.error("同时提供 --test 和 --batch")
    dev = load_cases(DEV, ARCHIVES)
    test = load_cases(a.test, [a.batch]) if a.test else None
    rows, folds = evaluate(dev, test)
    dest = a.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    write(dest / "paired.csv", rows)
    rules = {
        name: fit([dev[k] for k in sorted(dev)], arms)
        for name, arms in POLICIES.items()
    }
    config = {
        "mode": "test" if test else "leave_one_seed_out",
        "training": sorted(dev),
        "frozen": rules,
        "folds": folds,
    }
    (dest / "rules.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(config["mode"], dest)
    results = []
    for name in dict.fromkeys(r["policy"] for r in rows):
        group = [r for r in rows if r["policy"] == name]
        result = {"policy": name, "n": len(group)}
        for key in ("utility", "met_pct", "lost_boat_s", "blackout_s", "energy_kj"):
            result[key] = mean(r[key] for r in group)
        result["calls"] = sum(r["calls"] for r in group)
        result["tokens"] = (
            sum(r["tokens"] for r in group)
            if all(r["tokens"] is not None for r in group)
            else None
        )
        results.append(result)
        print(
            name,
            round(result["utility"], 4),
            round(result["met_pct"], 2),
            round(result["lost_boat_s"], 2),
            result["calls"],
        )
    write(dest / "summary.csv", results)


if __name__ == "__main__":
    main()
