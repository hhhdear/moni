"""Run one episode and compute metrics, independent of file and command-line I/O."""

import numpy as np

from .learning import uniform_action
from .lookahead import Planner
from .online import Controller, Offline, guide_weight
from .qos import bonus, candidates, difference
from .world import World


def episode(
    c,
    trace,
    method,
    agent=None,
    selector=None,
    provider=None,
    training=False,
    measured=False,
    fused=False,
):
    if selector and selector.low_kind != agent.kind:
        raise ValueError("选择器底座与实际策略不一致")
    executor = (
        c.get("cf_executor") if getattr(agent, "kind", None) == "cfppo" and not training else None
    )
    w = World(c, trace, online_kind=selector.low_kind if selector else None, balance=bool(executor))
    planner = Planner.for_executor(agent, executor) if executor else None
    rows = []
    control = Controller(c, method, provider, selector, measured) if selector else None
    tutor = (
        Offline(c, provider, method == "mrlmn")
        if training and method in ("energy", "mrlmn")
        else None
    )
    while w.slot <= c["slots"]:
        mix = 0.0
        guide = np.zeros(w.mask.shape)
        if control:
            guide, mix = control.advise(w)
        if tutor:
            guide = tutor.advise(w)
            if fused and tutor.start is not None and guide.any():
                mix = guide_weight(c["planner"], w.slot - tutor.start)
        if training and method in ("mrlmn", "energy"):
            shape = w.potential(method == "mrlmn")
        diagnostics = {}
        if method == "hover":
            action = np.zeros(w.n, int)
        elif method == "greedy":
            action = w.greedy()
        elif method == "qos_greedy":
            actions, scores = candidates(w)
            action = actions[scores.sum(-1).argmax()]
        elif method == "uniform":
            action, diagnostics = uniform_action(w.mask)
        elif planner:
            action, diagnostics = planner.act(w, guide, mix)
            if "guide_changed_top" not in diagnostics:
                mix = 0.0
                diagnostics["guide_changed_top"] = False
        else:
            action = agent.act(w, guide, mix, training)
            if not training:
                diagnostics = getattr(agent, "diagnostics", {})
        if training and method == "qippo":
            credit = difference(w, action)
        row = w.step(action)
        row.update(
            mix=mix, active_from=control.active["start"] if control and control.active else None
        )
        row.update(diagnostics)
        if planner:
            row["planning_score"] = row["qos_score"] - planner.weight * row["overload"]
        row["guided"] = (guide.sum(axis=1) > 0) & (mix > 0)
        rows.append(row)
        if control:
            control.observe(row)
        if training:
            done = w.slot > c["slots"]
            reward = np.full(w.n, row["objective"])
            if method == "energy":
                after = np.zeros(w.n) if done else w.potential()
                reward += c["learning"]["shaping"] * (c["learning"]["gamma"] * after - shape)
            if method == "mrlmn":
                reward += shape
            if method in ("qippo", "cfppo"):
                # 用实际下一步服务变化给本次动作记分，扣本步相对悬停的机动费。
                now = row["qos_score"] + c["weights"][2] * row["used_j"].mean() / c["capacity"]
                nxt = w.net.reward(c) + bonus(w.met, w.fill, w.demand)
                movement = (
                    c["weights"][2]
                    * c["joule_per_m"]
                    * np.linalg.norm(w.moves[action], axis=1).mean()
                    / c["capacity"]
                )
                reward = 0.0 if done else float(nxt - now - movement)
                if method == "qippo":
                    reward = reward + credit
            agent.record(reward, done)
    if control:
        control.close(w, True)
        if control.pending:
            control.events.append(
                {
                    "kind": "response",
                    "slot": c["slots"],
                    "request": control.pending[0],
                    "status": "unfinished",
                    "valid": 0,
                }
            )
    events = control.events if control else (tutor.events if tutor else [])
    return rows, events


def first_run(condition, start=0, k=3):
    return next(
        (i for i in range(start, len(condition) - k + 1) if condition[i : i + k].all()), None
    )


def metrics(rows, events, c):
    def seq(name):
        return np.asarray([r[name] for r in rows])

    coverage = seq("coverage")

    alive = seq("alive")
    # 记录时隙初的状态以及最后一次扣费造成的失效。
    last = alive[-1] & ((rows[-1]["energy_j"] - rows[-1]["used_j"]) > c["critical"])
    live = np.vstack([alive, last])
    first = np.flatnonzero(~live.all(1))
    first = int(first[0]) if len(first) else None
    fail = np.flatnonzero(~live[:, 0])
    fail = int(fail[0]) if len(fail) else None
    warning = np.flatnonzero(seq("risk")[:, 0] >= c["risk"]["critical"])
    battery_warning = np.flatnonzero(seq("urgency")[:, 0] >= c["risk"]["critical"])
    recovered = None
    handover = None
    lead = None
    if fail is not None:
        if len(warning) and warning[0] < fail:
            lead = (fail - int(warning[0])) * c["dt"]
        if fail >= 3:
            handover = bool((seq("removed")[fail - 3 : fail, 0] >= 0.90).all())
        ok = first_run(coverage >= 0.90, fail)
        if ok is not None:
            recovered = (ok - fail) * c["dt"]
    below = first_run(coverage < 0.9)
    # 最后一时隙强制悬停。退出或只能悬停的机步不用于判断随机性。
    can_move = alive & (seq("legal_actions") > 1)
    joint_entropy = [r["joint_entropy"] for r in rows if r.get("joint_entropy") is not None]
    moves = (seq("actions") != 0) & can_move
    moving_slots = np.flatnonzero(moves.any(1))
    drops = np.flatnonzero(coverage < 1)

    def decision_mean(key):
        return float(seq(key)[can_move].mean()) if key in rows[0] and can_move.any() else None

    requests = [e for e in events if e["kind"] in ("request", "teacher")]
    responses = [e for e in events if e["kind"] == "response"]
    times = [e["wall_seconds"] for e in requests if "wall_seconds" in e]
    tokens = [e["tokens"] for e in requests]
    ok_times = [
        e["wall_seconds"] for e in requests if e.get("status") == "ok" and "wall_seconds" in e
    ]
    return dict(
        **{
            key: seq(key).mean()
            for key in (
                "coverage",
                "shared_mbps",
                "qos_met",
                "qos_fill",
                "qos_score",
                "mbps",
                "eta",
                "objective",
                "worst",
                "bottleneck_mbps",
                "peak_risk",
            )
        },
        demand_mbps=rows[0]["demand_mbps"],
        ship_loss_db=rows[0]["ship_loss_db"],
        shortfall_mbit=np.maximum(rows[0]["demand_mbps"] - seq("shared_bps") / 1e6, 0).sum()
        * c["dt"],
        unmet_boat_seconds=int(round(((1 - seq("qos_met")) * seq("shared_bps").shape[1]).sum()))
        * c["dt"],
        move_count=int(moves.sum()),
        move_fraction=float(moves[can_move].mean()) if can_move.any() else None,
        last_move_slot=int(moving_slots[-1]) + 1 if moving_slots.size else None,
        joint_entropy=np.mean(joint_entropy) if joint_entropy else None,
        policy_entropy=decision_mean("policy_entropy"),
        hover_prob=decision_mean("hover_prob"),
        guided_fraction=decision_mean("guided"),
        guide_changed_slots=sum(bool(r.get("guide_changed_top", False)) for r in rows),
        first_loss_s=int(drops[0]) * c["dt"] if drops.size else None,
        cost_j=seq("cost_j").sum(),
        active_cost_j=seq("active_cost_j").sum(),
        loss_boat_seconds=int(np.count_nonzero(seq("rates_bps") == 0)) * c["dt"],
        first_failure_s=None if first is None else first * c["dt"],
        lifetime_s=None if below is None else below * c["dt"],
        u1_failure_s=None if fail is None else fail * c["dt"],
        recovery_s=recovered,
        recovery_censored=fail is not None and recovered is None,
        handover=handover,
        warning_lead_s=lead,
        battery_lead_s=(fail - int(battery_warning[0])) * c["dt"]
        if fail is not None and len(battery_warning) and battery_warning[0] < fail
        else None,
        risk_warning_slots=len(warning),
        battery_warning_slots=len(battery_warning),
        requests=len(requests),
        api_attempts=sum(e.get("attempts", 1) for e in requests if e.get("backend") == "tongji"),
        requests_ok=sum(e.get("status") == "ok" for e in requests),
        adopted=sum("choice" in e and e["choice"] < e["valid"] for e in responses),
        transport_timeouts=sum(
            sum(
                reason in ("TimeoutError", "URLError:TimeoutError")
                for reason in e.get("errors", [e.get("status")])
            )
            for e in requests
        ),
        known_tokens=sum(t for t in tokens if t is not None),
        latency_ok_p50_s=np.median(ok_times) if ok_times else None,
        planning_score=seq("planning_score").mean() if "planning_score" in rows[0] else None,
        invalid_responses=sum(not e["valid"] for e in responses),
        timeouts=sum(e["status"] == "timeout" for e in responses),
        selections=sum("choice" in e for e in responses),
        updates=sum(e.get("td") is not None for e in events),
        tokens=sum(tokens) if tokens and None not in tokens else None,
        latency_p50_s=np.median(times) if times else None,
        latency_p95_s=np.percentile(times, 95) if times else None,
    )
