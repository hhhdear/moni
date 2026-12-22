"""按仿真时钟排队的慢时标决策。请求和方案生效是两个不同的事件。"""

from collections import Counter, deque

import numpy as np

from .learning import summary
from .plans import current, eligible, teacher, verify

ONLINE = ("periodic", "event", "memory", "online")


def distribution(w):
    grid = w.c["planner"]["grid"]
    return Counter(map(tuple, np.floor(w.boats[:, :2] / grid).astype(int)))


def guide_weight(planner, age):
    if planner.get("mix_schedule", "exp") == "constant":
        return float(planner["mix"])
    return float(planner["mix"] * np.exp(-age / planner["decay"]))


class Trigger:
    def __init__(self, c, periodic=False):
        self.p = c["planner"]
        self.periodic = periodic
        self.last = None
        self.calls = 0
        self.disarmed = None

    def check(self, w, reward):
        p = self.p
        if self.calls >= p["budget"] or w.outage:
            return []
        event = []
        # 消融组只改变触发信号，保持低层观测与评分输入一致。
        signal = w.urgency if self.p.get("trigger_battery_only", False) else w.risk
        peak = int(signal.argmax())
        if signal.max() < w.c["risk"]["reset"]:
            self.disarmed = None
        if self.last is None:
            event = ["initial"]
        elif self.periodic:
            if (w.slot - 1) % p["period"] == 0:
                event = ["period"]
        else:
            dt = w.slot - self.last
            if (self.alive & ~w.alive).any():
                event.append("failure")
            if dt >= p["cooldown"]:
                if dt >= p["max_gap"]:
                    event.append("max_gap")
                if abs(w.wave - self.wave) >= p["wave_change"]:
                    event.append("sea")
                if signal[peak] >= w.c["risk"]["critical"] and peak != self.disarmed:
                    event.append("risk")
                if self.cover - w.net.coverage >= p["coverage_drop"]:
                    event.append("coverage")
                if (distribution(w) - self.dist).total() / len(w.boats) >= p["distribution_change"]:
                    event.append("boats")
                if (
                    self.reward is not None
                    and reward is not None
                    and (self.reward - reward) / max(abs(self.reward), 0.1) >= p["reward_drop"]
                ):
                    event.append("reward")
        if event:
            if signal[peak] >= w.c["risk"]["critical"]:
                self.disarmed = peak
            self.last, self.wave, self.cover, self.dist = (
                w.slot,
                w.wave,
                w.net.coverage,
                distribution(w),
            )
            self.reward, self.alive = reward, w.alive.copy()
            self.calls += 1
        return event


def validate(w, proposals, baseline=False):
    plans = []
    for raw in proposals:
        plan = verify(w, raw, baseline)
        if plan is not None and not any(np.allclose(plan.target, q.target) for q in plans):
            plans.append(plan)
    return plans


class Offline:
    def __init__(self, c, provider, baseline):
        self.p = c["planner"]
        self.provider = provider
        self.baseline = baseline
        self.plans = []
        self.events = []
        self.start = None

    def advise(self, w):
        if (
            (w.slot - 1) % self.p["teacher_period"] == 0
            and not w.outage
            and eligible(w, self.baseline).any()
        ):
            raw, meta = self.provider.query(w, [], self.baseline)
            self.plans = validate(w, raw, self.baseline)
            self.start = w.slot
            # 代理教师按失效后覆盖与风险排序，避免始终把第一项悬停当作教师。
            if self.provider.mode == "rule" and self.plans:
                self.plans.sort(
                    key=lambda plan: (
                        plan.features[0] - plan.features[3],
                        plan.features[0],
                        plan.features[1],
                        -plan.features[5],
                    ),
                    reverse=True,
                )
            self.events.append(dict(slot=w.slot, kind="teacher", valid=len(self.plans), **meta))
        # 断链或能量失效后，过期分配不能继续作为监督。
        if w.outage or (
            self.plans and not np.array_equal(self.plans[0].assigned, eligible(w, self.baseline))
        ):
            self.plans = []
        elif self.plans and self.start != w.slot:
            # 缓存部署位置，每步依当前状态重新分配并验算。
            plan = self.plans[0]
            self.plans = validate(
                w, [{"name": plan.name, "xyz": plan.target[plan.assigned]}], self.baseline
            )
        return teacher(w, self.plans[0] if self.plans else None)


class Controller:
    def __init__(self, c, method, provider, selector, measured=False):
        self.p = c["planner"]
        self.method = method
        self.provider = provider
        self.selector = selector
        self.trigger = Trigger(c, method == "periodic")
        self.use_memory = method in ("memory", "online")
        self.learn = method == "online"
        self.measured = measured
        self.memory = deque(maxlen=self.p["history"])
        self.recent = deque(maxlen=self.p["window"])
        self.pending = self.active = None
        self.events = []

    def retrieve(self, w):
        if not self.use_memory:
            return []
        x = summary(w)
        return sorted(self.memory, key=lambda e: np.linalg.norm(x - e["state"]))[
            : self.p["retrieve"]
        ]

    def close(self, w, terminal=False):
        a = self.active
        if a is None:
            return
        self.active = None
        if not a["steps"]:
            return
        td = self.selector.update(a, w, terminal) if self.learn else None
        info = {
            "state": a["state"],
            "plan": a["plan"].name,
            "target": a["plan"].target.tolist(),
            "mean_reward": a["sum"] / a["steps"],
            "start": a["start"],
            "end": w.slot - 1,
            "coverage": a["coverage"] / a["steps"],
        }
        if self.selector.qos:
            info.update(qos_met=a["met"] / a["steps"], qos_fill=a["fill"] / a["steps"])
        if self.use_memory:
            self.memory.append(info)
        self.events.append(
            dict(
                kind="feedback",
                slot=w.slot - 1,
                steps=a["steps"],
                discounted=a["total"],
                td=td,
                **info,
            )
        )

    def issue(self, w, reasons):
        mem = self.retrieve(w)
        if self.p.get("http_retries", 0):
            remaining = self.p["budget"] - self.trigger.calls + 1
            raw, meta = self.provider.query(w, mem, remaining=remaining)
            self.trigger.calls += meta.get("attempts", 1) - 1
        else:
            raw, meta = self.provider.query(w, mem)
        delay = self.p["delay"]
        if self.measured:
            delay = int(np.ceil(meta["wall_seconds"] / w.c["dt"]))
        self.pending = (w.slot, delay, raw, meta["status"])
        self.events.append(
            dict(
                kind="request", slot=w.slot, reasons=reasons, memories=len(mem), delay=delay, **meta
            )
        )

    def receive(self, w):
        start, delay, raw, status = self.pending
        if w.slot - start < min(delay, self.p["timeout"]):
            return
        self.pending = None
        if delay > self.p["timeout"]:
            status = "timeout"
        if w.outage:
            status = "outage"
        plans = validate(w, raw) if status == "ok" else []
        event = {
            "slot": w.slot,
            "kind": "response",
            "request": start,
            "status": status,
            "valid": len(plans),
        }
        self.events.append(event)
        if not plans:
            return
        self.close(w)
        plans.append(current(w))
        idx, logp, value, probs = self.selector.choose(w, plans)
        plan = plans[idx]
        self.active = {
            "plan": plan,
            "start": w.slot,
            "logp": logp,
            "value": value,
            "total": 0.0,
            "steps": 0,
            "state": summary(w).tolist(),
            "sum": 0.0,
            "coverage": 0.0,
            "met": 0.0,
            "fill": 0.0,
        }
        event.update(
            choice=idx,
            probabilities=probs,
            plan=plan.name,
            target=plan.target.tolist(),
            features=[p.features.tolist() for p in plans],
        )

    def advise(self, w):
        if self.active:
            a = self.active
            invalid = (a["plan"].assigned & ~w.alive).any()
            if w.outage or invalid or w.slot - a["start"] >= self.p["horizon"]:
                self.close(w)
        if self.pending is not None:
            self.receive(w)
        if self.pending is None and eligible(w).any():
            reasons = self.trigger.check(w, np.mean(self.recent) if self.recent else None)
            if reasons:
                self.issue(w, reasons)
                self.receive(w)
        if self.active is None:
            return teacher(w, None), 0.0
        guide = teacher(w, self.active["plan"])
        weight = guide_weight(self.p, w.slot - self.active["start"]) if guide.any() else 0.0
        return guide, weight

    def observe(self, row):
        reward = (
            row.get("planning_score", row["qos_score"]) if self.selector.qos else row["objective"]
        )
        self.recent.append(reward)
        a = self.active
        if a is not None:
            a["sum"] += reward
            a["coverage"] += row["coverage"]
            if self.selector.qos:
                a["met"] += row["qos_met"]
                a["fill"] += row["qos_fill"]
            a["total"] += self.selector.gamma ** a["steps"] * reward
            a["steps"] += 1
