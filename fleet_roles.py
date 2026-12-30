"""Closed-loop fleet roles on frozen S11 CFPPO actors. No remote calls here."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch

from relay.lookahead import Planner, choices
from relay.routing import diagnostics
from study_eval import ex, io, sim, st
from topology_check import features, setup

ACTORS = Path(__file__).resolve().parent / "benchmarks/fleet_v1/actors.json"
SCENARIOS = [
    (s, t, train)
    for s, train in zip(range(3501, 3504), (11, 31, 51))
    for t in ("T5", "T6")
]
FIRST = 32
PERIOD = 30
COOLDOWN = 10
CAP = 7
DELAY = 2
DEADLINE = 10
POLICIES = ("once", "periodic", "event")
BASES = ("repeat", "sinr2")

SYSTEM = """Plan the next 30 slots (5 s each) of an eight-UAV maritime relay mission. Roles persist until replaced. The local controller acts every slot. Minimize accumulated disconnected boat-seconds, then maximize boats meeting demand, then conserve energy. Consider motion, alternate routes, shared bottlenecks and remaining endurance. Direct ship SINR is linear, threshold 31.62; multi-hop paths can still work below this. Measurements only, future is unknown.
Return a single JSON object whose only key is "plans". Its value must be an array of eight single-letter strings, one per UAV in ID order 1..8. recent_coverage_met is a time series of [coverage fraction, demand-met fraction], oldest first. Positions are in meters, one interferer sample per active slot. Assign dead nodes X and no living node X. Choose one or two R (recovery leads, prefer shipward progress), exactly one B (standby to replace an unavailable lead), at least one N and one S (serve north and south clusters), remaining live nodes N, S or H (hold for endurance). With fewer than five live use exactly one R, then add B, N, S in that priority as numbers permit.
At a blackout, only listed rescue candidates can start a maneuver now. Choose at least one R from them if available. Two R request simultaneous recovery. Avoid redundant moves. A backup is promoted if needed. Consider future boat drift, emerging interference and role continuity. N/S move toward their group when service permits. B/H favor holding. Avoid needless churn. No other text."""


def actor(seed):
    a = sim.make_policy(st.world(sim.config(), 0), "cfppo")
    weights = io.read(ACTORS)[str(seed)]["weights"]
    a.actor.load_state_dict({"weight": torch.tensor(weights, dtype=torch.float32)})
    a.eval().requires_grad_(False)
    a.action_mode = "argmax"
    return a


def clusters(w):
    # Original groups keep their identities when they cross y=0.
    y = np.array(w.c["usv"])[:, 1]
    return {"N": y >= 0, "S": y < 0}


def point(x):
    return np.round(x, 2).tolist()


def snapshot(w, hist, old, options):
    d = diagnostics(w.net, w.demand, w.c)
    groups = {}
    for code, mask in clusters(w).items():
        center = w.boats[mask].mean(0)
        groups[code] = {
            "xyz": point(center),
            "velocity_mps": point(
                (center - hist[0][code]) / max(1, len(hist) - 1) / w.c["dt"]
            ),
            "met": int((w.shared[mask] >= w.demand).sum()),
            "count": int(mask.sum()),
        }
    nodes = []
    for i in range(w.n):
        nodes.append(
            {
                "id": i + 1,
                "alive": bool(w.alive[i]),
                "xyz": point(w.x[i]),
                "energy_kj": round(float(w.energy[i]) / 1000, 2),
                "life_slots": int(w.life[i]),
                "ship_sinr": round(float(w.net.ship[i].max()), 4),
                "neighbors": [
                    j + 1
                    for j, v in enumerate(w.net.air[i])
                    if i != j and w.alive[j] and v >= 10 ** (w.c["threshold_db"] / 10)
                ],
                "parent": int(w.net.parent[i]) + 1 if w.net.parent[i] >= 0 else None,
                "load_ratio": round(float(d["edge_load"][i]), 3),
                "coverage_loss_if_removed": round(float(w.net.impact[i]), 3),
            }
        )
    return {
        "slot": w.slot,
        "remaining_slots": w.c["slots"] - w.slot + 1,
        "previous": old,
        "ship_id": 9,
        "ship_xyz": w.c["ships"][0],
        "groups": groups,
        "interferer_recent_xyz": [r["source"] for r in hist if r["source"] is not None],
        "recent_coverage_met": [r["service"] for r in hist],
        "nodes": nodes,
        "rescue": [
            {
                "id": int(seq[0].argmax()) + 1,
                "steps": len(seq),
                "endpoint_ship_sinr": round(features(w, seq)["sinr"], 5),
            }
            for seq in options
        ],
    }


def parse(raw, view):
    if (
        not isinstance(raw, list)
        or len(raw) != 8
        or not all(type(v) is str and v in {"R", "B", "N", "S", "H", "X"} for v in raw)
    ):
        return []
    if any(
        (v == "X") == node["alive"] for v, node in zip(raw, view["nodes"], strict=True)
    ):
        return []
    c = Counter(raw)
    n = 8 - c["X"]
    if (
        not 1 <= c["R"] <= (2 if n >= 5 else 1)
        or c["B"] != int(n >= 2)
        or c["N"] < int(n >= 3)
        or c["S"] < int(n >= 4)
    ):
        return []
    if view["rescue"] and not any(raw[r["id"] - 1] == "R" for r in view["rescue"]):
        return []
    return raw


def rule(view):
    """Deterministic role control using the same observed features as the LLM."""
    pool = {r["id"]: r for r in view["nodes"] if r["alive"]}
    result = ["H" if n["alive"] else "X" for n in view["nodes"]]
    rescue = {o["id"]: o["endpoint_ship_sinr"] for o in view["rescue"]}

    def take(code, fn):
        if pool:
            i = max(pool, key=fn)
            result[i - 1] = code
            del pool[i]

    count = len(pool)
    for _ in range(2 if count >= 5 else 1):
        take(
            "R",
            lambda i: (
                rescue.get(i, -1)
                if any(k in rescue for k in pool)
                else pool[i]["ship_sinr"]
            ),
        )
    take("B", lambda i: pool[i]["life_slots"])
    for code in ("N", "S"):
        take(
            code,
            lambda i, code=code: (
                -np.linalg.norm(
                    np.subtract(pool[i]["xyz"], view["groups"][code]["xyz"])
                )
            ),
        )
    return result


def reason(mode, slot, n, last, history, alive):
    if slot < FIRST or n >= CAP:
        return None
    if not n:
        return "initial"
    if mode == "once":
        return None
    if mode == "periodic":
        return "period" if slot - last["slot"] >= PERIOD else None
    if mode != "event":
        raise ValueError(mode)
    if slot - last["slot"] < COOLDOWN:
        return None
    if tuple(alive) != last["alive"]:
        return "node_exit"
    recent = [r["service"] for r in history if r["slot"] >= last["slot"]]
    cov, _ = recent[-1]
    if cov == 0 and (last["service"][0] > 0 or any(a > 0 for a, b in recent)):
        return "blackout"
    for k, name in enumerate(("coverage_drop", "met_drop")):
        peak = max(last["service"][k], max(v[k] for v in recent))
        if peak - recent[-1][k] >= 0.15:
            return name
    return None


def joint(options, roles, mode, w):
    if not options:
        return [], []
    by_id = {int(seq[0].argmax()): seq for seq in options}
    if mode == "repeat":
        ids = list(by_id)[:1]
    elif mode == "sinr2" or roles is None:
        ids = sorted(by_id, key=lambda i: -features(w, by_id[i])["sinr"])[:2]
    else:
        # Fill missing R positions with B, then the locally ranked candidates.
        ids = sorted(by_id, key=lambda i: {"R": 0, "B": 1}.get(roles[i], 2))[
            : roles.count("R")
        ]
    moves = [
        sum((by_id[i][t] for i in ids if t < len(by_id[i])), np.zeros(w.n, int))
        for t in range(max(len(by_id[i]) for i in ids))
    ]
    return moves, [i + 1 for i in ids]


def local(w, p, roles):
    """Only rerank near-ties in the actor; no override of backup or degraded service."""
    act, diag = p.act(w)
    if (
        roles is None
        or w.outage
        or w.slot == w.c["slots"]
        or not w.net.coverage
        or diag.get("backup_move")
        or diag.get("queued")
    ):
        return act, diag, False
    opts = choices(w, p.agent, p.weight)
    best = max(opts, key=lambda o: o.prior)
    if not np.array_equal(best.action, act):
        return act, diag, False
    targets = {code: w.boats[mask].mean(0) for code, mask in clusters(w).items()}
    targets["R"] = np.array(w.c["ships"][0])

    def bonus(o):
        i = int(o.action.argmax())
        if not o.action[i]:
            return 0.0
        role = roles[i]
        if role not in targets:
            return -1.0
        before = targets[role] - w.x[i]
        step = w.moves[o.action[i]]
        return (
            np.linalg.norm(before) - np.linalg.norm(before - step)
        ) / np.linalg.norm(step)

    legal = [
        o
        for o in opts
        if o.coverage >= best.coverage
        and o.met >= best.met
        and o.prior >= best.prior - w.c["planner"]["mix"]
    ]
    chosen = max(legal, key=lambda o: o.prior + w.c["planner"]["mix"] * bonus(o))
    return chosen.action, diag, not np.array_equal(act, chosen.action)


def episode(seed, case, agent, mode, planner=None):
    w, _ = setup(seed, case)
    p = Planner.for_executor(agent, "A6-H1")
    assert w.c["dt"] * DELAY == DEADLINE and w.n == 8
    rows, events, rescues, hist = [], [], [], []
    roles = pending = last = None
    ready = FIRST
    moves = []
    origin = position = arrival = None
    influenced = joint_steps = role_steps = 0
    while w.slot <= w.c["slots"]:
        slot = w.slot
        hist.append(
            dict(
                slot=slot,
                source=w.c.get("cochannel", {}).get("xyz"),
                service=[float(w.net.coverage), float(w.met)],
                **{k: w.boats[mask].mean(0) for k, mask in clusters(w).items()},
            )
        )
        hist = hist[-COOLDOWN - 1 :]
        state = (w.wave, tuple(w.alive))
        if pending and slot == pending[0]:
            _, event = pending
            pending = None
            if (
                event["status"] == "ok"
                and event["seconds"] <= DEADLINE
                and state[1] == last["alive"]
                and not w.outage
            ):
                event["applied"] = True
                event["changed"] = roles != event["roles"]
                roles = event["roles"]
        if moves and (
            state != origin
            or w.outage
            or w.net.coverage
            or not np.array_equal(position, w.x)
        ):
            moves = []
        options = None
        if (
            mode in POLICIES
            and not w.outage
            and w.alive.any()
            and slot + DELAY <= w.c["slots"]
        ):
            cause = reason(mode, slot, len(events), last, hist, w.alive)
            if cause:
                options = ex.rescues(w) if not w.net.coverage else []
                view = snapshot(w, hist, roles, options)
                answer = planner(view)
                if answer["status"] == "ok" and not parse(answer["roles"], view):
                    raise ValueError("invalid cached role assignment")
                event = dict(
                    slot=slot, cause=cause, changed=False, applied=False, **answer
                )
                events.append(event)
                pending = (slot + DELAY, event)
                last = {
                    "slot": slot,
                    "alive": tuple(w.alive),
                    "service": hist[-1]["service"],
                }
        if not moves and slot >= ready and not w.net.coverage and not w.outage:
            options = options if options is not None else ex.rescues(w)
            ready = slot + COOLDOWN
            if options:
                arrival = slot + DELAY
                origin, position = state, w.x.copy()
                # Evaluate the branch at execution, after any due assignment.
                moves = options
        if moves and slot == arrival:
            best_ids = joint(moves, None, "sinr2", w)[1] if roles else None
            moves, ids = joint(moves, roles, mode, w)
            rescues.append(
                {"slot": slot, "ids": ids, "roles": roles, "sinr2": best_ids}
            )
        if moves and slot >= arrival and not w.mask[np.arange(w.n), moves[0]].all():
            moves = []
        if moves and slot >= arrival:
            act = moves.pop(0)
            diag = {"used_gateways": 0, "backup_move": False}
            joint_steps += int(np.count_nonzero(act) == 2)
            p.pending.clear()
            p.last = None
            moving = True
        else:
            act, diag, change = local(w, p, roles)
            influenced += int(change)
            moving = False
        role_steps += int(roles is not None)
        rows.append(sim.observe(w.step(act), diag))
        if moving:
            position = w.x.copy()
    metrics = sim.totals(rows, w.c)
    return {
        "metrics": dict(
            met_pct=100
            * metrics["met_boat_s"]
            / (w.c["dt"] * len(w.boats) * len(rows)),
            **metrics,
        ),
        "events": events,
        "rescues": rescues,
        "guided_steps": influenced,
        "dual_steps": joint_steps,
        "role_steps": role_steps,
    }
