"""S11 失联诊断。仅对本地执行器的首次全艇失联尝试一次短航段，不使用分流或 API。"""

import json
from copy import deepcopy

import numpy as np

from relay.lookahead import Planner, frozen_world
from relay.qos import candidates
from relay.routing import diagnostics
from relay.scenarios import Trace
from relay.world import World
from s11_effort_audit import write_csv
from s11_mission import local_step, observe, setup, totals


def probe(w):
    """Freeze external observations, test all single steps and straight moves up to 3 steps."""
    if w.outage or w.net.coverage:
        return [], {}
    actions, values = candidates(w)
    info = {
        "one_step_count": len(actions),
        "one_step_max_coverage": float(values[:, 0].max()),
    }
    if info["one_step_max_coverage"] > 0:
        return [], info
    best = []
    best_fill = -1
    for action in actions[1:]:
        u = frozen_world(w)
        for k in range(1, min(3, w.c["slots"] - w.slot) + 1):
            if not u.mask[np.arange(u.n), action].all():
                break
            u.step(action)
            if u.net.coverage == 1:
                if not best or (k, -u.fill) < (len(best), -best_fill):
                    best = [action] * k
                    best_fill = u.fill
                break
    return best, info


def replay(snapshot, prefix, moves, delay):
    w, planner = deepcopy(snapshot)
    records = prefix.copy()
    start = w.slot
    position = w.x.copy()
    state = (w.wave, tuple(w.alive))
    executed = 0
    while w.slot <= w.c["slots"]:
        if (
            w.net.coverage
            or w.outage
            or (w.wave, tuple(w.alive)) != state
            or not np.array_equal(w.x, position)
            or (moves and not w.mask[np.arange(w.n), moves[0]].all())
        ):
            moves = []
        if moves and w.slot >= start + delay:
            diag = diagnostics(w.net, w.demand, w.c)
            diag["backup_move"] = False
            records.append(observe(w.step(moves[0]), diag))
            moves = moves[1:]
            position = w.x.copy()
            executed += 1
            # Replan from the new position, never resume a stale backup path.
            planner.pending.clear()
            planner.last = None
        else:
            records.append(local_step(w, planner))
    return records, executed


def experiment(c, agent, seed):
    w = World(c, Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    planner = Planner.for_executor(agent, "A6-H1")
    prefix = []
    while w.slot <= c["slots"] and w.net.coverage > 0:
        prefix.append(local_step(w, planner))
    triggered = w.slot <= c["slots"]
    path, info = probe(w) if triggered else ([], {})
    reports, slots = [], []
    base, _ = replay((w, planner), prefix, [], 0) if triggered else (prefix, 0)
    for name, delay in (
        ("local", 0),
        ("immediate", 0),
        ("delayed", c["planner"]["delay"]),
    ):
        if path and name != "local":
            records, used = replay((w, planner), prefix, path, delay)
            if records[: len(prefix) + delay] != base[: len(prefix) + delay]:
                raise ValueError("Premature recovery action")
        else:
            records, used = base, 0
        full = next((r for r in records[len(prefix) :] if r["lost"] == 0), None)
        reports.append(
            {
                "seed": seed,
                "branch": name,
                "delay_slots": delay,
                "one_step_count": info.get("one_step_count"),
                "one_step_max_coverage": info.get("one_step_max_coverage"),
                "planned_steps": len(path) if name != "local" else 0,
                "executed_steps": used,
                "first_full_s": (full["slot"] - w.slot) * c["dt"] if full else None,
                "met_at_full": full["met"] if full else None,
                **totals(records, c),
            }
        )
        slots.extend({"branch": name, **r} for r in records)
    return reports, slots, [a.tolist() for a in path]


def main():
    c, agent, seeds, dest = setup(__doc__, "s11_recovery")
    summary = []
    for seed in seeds:
        rows, slots, plan = experiment(c, agent, seed)
        sub = dest / str(seed)
        sub.mkdir()
        (sub / "moves.json").write_text(json.dumps(plan), encoding="utf-8")
        write_csv(sub / "slots.csv", slots)
        write_csv(sub / "summary.csv", rows)
        summary.extend(rows)
        print(
            seed,
            "全艇失联秒数",
            " ".join(f"{r['branch']}={r['blackout_s']}" for r in rows),
            flush=True,
        )
    write_csv(dest / "summary.csv", summary)


if __name__ == "__main__":
    main()
