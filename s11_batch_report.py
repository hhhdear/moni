"""Audit S11 replay shards, apply frozen rules and compare paired outcomes offline."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from s11_selector import ARCHIVES, DEV, evaluate, load_cases, read, utility


def load_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def merge(roots, batch):
    settings = read(batch / "settings.json")
    seeds = set(settings["seeds"])
    levels = set(settings["levels"])
    if (
        levels != {"low", "high", "max"}
        or not settings["reflect"]
        or not settings["live"]
    ):
        raise ValueError("Expected a live three-level reflection batch")
    rows = {}
    fingerprint = None
    for root in roots:
        meta = read(root / "settings.json")
        if meta["configuration"] != settings["configuration"]:
            raise ValueError("Configuration mismatch")
        current = {k: v for k, v in meta.items() if k != "seeds"}
        if fingerprint is not None and current != fingerprint:
            raise ValueError("Do not mix replays with different settings")
        fingerprint = current
        for row in load_csv(root / "summary.csv"):
            key = (int(row["seed"]), row["level"], row["method"])
            if key in rows:
                raise ValueError(f"Duplicate row {key}")
            rows[key] = row
    expected = {
        (a, m)
        for a in levels
        for m in [
            "hold",
            "multi",
            "v1",
            "replace",
            "v1_feedback",
            "retain",
            "early_stop",
        ]
    }
    expected.update({("low", "matched"), ("high", "matched"), ("local", "local")})
    if {k[0] for k in rows} != seeds:
        raise ValueError("Incomplete seed set")
    for seed in seeds:
        event = rows[seed, "local", "local"]["event"]
        baseline = "recovery" if event == "blackout" else "screened"
        if {(a, m) for s, a, m in rows if s == seed} != expected | {
            ("physical", baseline)
        }:
            raise ValueError(f"Incomplete arms for {seed}")
        if (
            rows[seed, "low", "matched"]["delay_slots"]
            != rows[seed, "high", "matched"]["delay_slots"]
        ):
            raise ValueError("Mismatched delays")
        for level in levels:
            first = rows[seed, level, "multi"]
            early = rows[seed, level, "early_stop"]
            chosen = first if json.loads(first["path"]) else rows[seed, level, "retain"]
            for k in [
                "calls",
                "tokens",
                "delay_slots",
                "path",
                "met_boat_s",
                "lost_boat_s",
            ]:
                if early[k] != chosen[k]:
                    raise ValueError(f"Early stop mismatch {seed} {level}")
    return [rows[k] for k in sorted(rows)]


def summarize(rows):
    result = []
    for policy in sorted({r["policy"] for r in rows}):
        group = [r for r in rows if r["policy"] == policy]
        out = {"policy": policy, "n": len(group)}
        for k in ("utility", "met_pct", "lost_boat_s", "blackout_s", "energy_kj"):
            out[k] = mean(float(r[k]) for r in group)
        out["calls"] = sum(int(r["calls"]) for r in group)
        out["tokens"] = (
            sum(int(r["tokens"]) for r in group)
            if all(r["tokens"] is not None for r in group)
            else None
        )
        out["choices"] = json.dumps(Counter(r["choice"] for r in group), sort_keys=True)
        result.append(out)
    return result


def contrasts(rows, pairs):
    """Paired percentile intervals across seeds, not repeated LLM generations."""
    seeds = sorted({r["seed"] for r in rows})
    index = {(r["seed"], r["policy"]): r for r in rows}
    draws = np.random.default_rng(11).integers(len(seeds), size=(10000, len(seeds)))
    result = []
    for a, b in pairs:
        for key in ("utility", "met_pct", "lost_boat_s", "blackout_s", "energy_kj"):
            delta = np.array(
                [float(index[s, a][key]) - float(index[s, b][key]) for s in seeds]
            )
            lower, upper = np.quantile(delta[draws].mean(1), [0.025, 0.975])
            result.append(
                {
                    "a": a,
                    "b": b,
                    "metric": key,
                    "n": len(delta),
                    "mean_a_minus_b": delta.mean(),
                    "lower": lower,
                    "upper": upper,
                    "higher": sum(delta > 1e-9),
                    "equal": sum(abs(delta) <= 1e-9),
                    "lower_count": sum(delta < -1e-9),
                }
            )
    return result


def ceilings(paired):
    """Metric-specific non-deployable maxima. Never used for fitting or decisions."""
    output = []
    for seed in sorted({r["seed"] for r in paired}):
        group = {r["policy"]: r for r in paired if r["seed"] == seed}
        for metric in ("utility", "met_pct"):
            physical = group["physical"][metric]
            llm = max(group[a][metric] for a in ("low", "high", "max"))
            bound = max(llm, group["local"][metric])
            output.append(
                {
                    "seed": seed,
                    "metric": metric,
                    "physical": physical,
                    "best_fixed_arm_per_seed": bound,
                    "with_physical": max(bound, physical),
                    "potential_over_physical": max(0, llm - physical),
                }
            )
    return output


def audit_batch(batch):
    summary = load_csv(batch / "summary.csv")
    records = []
    for row in summary:
        seed, branch = row["seed"], row["branch"]
        folder = batch / seed
        slots = read(folder / (branch + "_run.json"))["slots"]
        if [r["slot"] for r in slots] != list(range(1, 241)):
            raise ValueError(f"Incomplete {seed}/{branch}")
        for k in ("met", "lost"):
            if 5 * sum(s[k] for s in slots) != int(row[k + "_boat_s"]):
                raise ValueError(f"Inconsistent {seed}/{branch} {k}")
        if (
            5 * sum(s["lost"] == 12 for s in slots) != int(row["blackout_s"])
            or abs(sum(s["cost_j"] for s in slots) / 1000 - float(row["energy_kj"]))
            > 1e-6
        ):
            raise ValueError(f"Inconsistent {seed}/{branch} outage or energy")
        if not row["calls"]:
            continue
        level = branch.split("_")[0]
        if branch.endswith("_feedback") and row["calls"] == "1":
            continue
        revision = branch.endswith("_feedback")
        tag = level + ("_revision" if revision else "")
        reply = read(folder / (tag + ".json"))
        m = reply["meta"]
        if (
            m["status"] != row["feedback_status" if revision else "status"]
            or reply["body"]["reasoning_effort"] != level
        ):
            raise ValueError(f"Inconsistent request {seed}/{tag}")
        records.append(
            {
                "seed": seed,
                "round": "revision" if revision else "first",
                "level": level,
                "status": m["status"],
                "seconds": m["seconds"],
                "tokens": m.get("total_tokens"),
                "reasoning_tokens": m.get("reasoning_tokens"),
                "paths": len(reply["paths"]),
            }
        )
    if len({(r["seed"], r["level"], r["round"]) for r in records}) != len(records):
        raise ValueError("Duplicate requests")
    expected = {
        (r["seed"], r["level"] + ("_revision" if r["round"] == "revision" else ""))
        for r in records
    }
    if {(p.parent.name, p.stem) for p in batch.glob("*/*.reserved")} != expected:
        raise ValueError("Unresolved or missing reservations")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, default=Path("results/s11_eval_1001_1030"))
    p.add_argument("--replay", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    requests = audit_batch(args.batch)
    data = merge(args.replay, args.batch)
    args.out.mkdir(parents=True, exist_ok=False)
    combined = args.out / "replay.csv"
    write(combined, data)
    dev = load_cases(DEV, ARCHIVES)
    test = load_cases(combined, [args.batch])
    paired, rules = evaluate(dev, test)
    if len({json.dumps(r, sort_keys=True) for r in rules.values()}) != 1:
        raise ValueError("Rule changed across test seeds")
    (args.out / "frozen.json").write_text(
        json.dumps(next(iter(rules.values())), indent=2) + "\n", encoding="utf-8"
    )
    write(args.out / "requests.csv", requests)
    write(args.out / "ceilings.csv", ceilings(paired))
    write(args.out / "paired.csv", paired)
    write(args.out / "summary.csv", summarize(paired))
    by_event = []
    for event in sorted({r["event"] for r in paired}):
        group = [r for r in paired if r["event"] == event]
        by_event.extend({"event": event, **r} for r in summarize(group))
    write(args.out / "events.csv", by_event)
    ablations = []
    pairs = [
        ("selector", b) for b in ("local", "low", "high", "physical", "event_rule")
    ]
    pairs.extend(
        [
            ("hybrid", "physical"),
            ("event_rule", "physical"),
            ("low", "physical"),
            ("high", "physical"),
            ("high", "low"),
        ]
    )
    for r in data:
        a = r["level"]
        if a in ("physical", "local"):
            continue
        ablations.append(
            {
                "seed": int(r["seed"]),
                "policy": a + "_" + r["method"],
                "choice": r["execution"],
                "utility": utility(r),
                "met_pct": float(r["met_boat_s"]) / 144,
                "lost_boat_s": r["lost_boat_s"],
                "blackout_s": r["blackout_s"],
                "energy_kj": r["energy_kj"],
                "calls": r["calls"],
                "tokens": r["tokens"] or None,
            }
        )
    for a in ("low", "high"):
        for left, right in [
            ("multi", "v1"),
            ("multi", "hold"),
            ("retain", "replace"),
            ("early_stop", "retain"),
            ("early_stop", "multi"),
        ]:
            pairs.append((a + "_" + left, a + "_" + right))
        pairs.append((a + "_early_stop", "physical"))
        pairs.append((a + "_retain", "physical"))
    pairs.append(("high_matched", "low_matched"))
    write(args.out / "ablations.csv", summarize(ablations))
    write(args.out / "contrasts.csv", contrasts(paired + ablations, pairs))


if __name__ == "__main__":
    main()
