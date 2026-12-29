"""Paired single-event S11 strategic conditioning pilot. Offline by default."""

import argparse
import json
import math
import os
from copy import deepcopy
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn

import s11_budget as b
import s11_llm_paths as sim
from relay.qos import candidates

TRAIN = (1201, 1202, 1203)
METHODS = ("condition", "experts", "hyper")
# Rows correspond to service, connectivity, energy. Columns follow relay.qos.terms.
OBJECTIVES = torch.tensor(
    [
        [0.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    ]
)


def world(c, seed):
    return sim.World(
        c, sim.Trace(c, "S11", seed, True), online_kind="cfppo", balance=True
    )


class Heads(nn.Module):
    """Distill three alternative policy heads on exactly the same candidate sets."""

    def __init__(self, rank):
        super().__init__()
        self.rank = rank
        self.conditional = nn.Sequential(nn.Linear(9, 24), nn.Tanh(), nn.Linear(24, 1))
        self.experts = nn.Linear(6, 3, bias=False)
        self.encoder = nn.Linear(6, 16)
        self.layer = nn.Linear(16, 16)
        self.readout = nn.Linear(16, 1)
        self.generator = nn.Sequential(
            nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 32 * rank)
        )

    def forward(self, x, z, kind):
        # [batch, actions, features]; normalized log probabilities for MoE.
        if kind == "condition":
            y = torch.cat((x, z[:, None, :].expand(-1, x.size(1), -1)), dim=-1)
            return self.conditional(y).squeeze(-1)
        if kind == "experts":
            return (
                (self.experts(x).softmax(1) * z[:, None, :])
                .sum(-1)
                .clamp_min(1e-30)
                .log()
            )
        if kind != "hyper":
            raise ValueError(kind)
        a, d = self.generator(z).reshape(-1, 2, self.rank, 16).unbind(1)
        h = self.encoder(x).tanh()
        shift = (h @ a.transpose(1, 2)) @ d / math.sqrt(self.rank)
        return self.readout((self.layer(h) + shift).tanh()).squeeze(-1)


def fit(c, agent, rank):
    heads = Heads(rank)
    samples = []
    for seed in TRAIN:
        w = world(c, seed)
        p = sim.Planner.for_executor(agent, "A6-H1")
        for t in range(c["slots"]):
            if t % 6 == 0 and not w.outage:
                _, v = candidates(w, detail=True)
                v = v[0]
                if len(v) > 1:
                    samples.append(
                        torch.asinh(1000 * torch.tensor(v - v[0], dtype=torch.float32))
                    )
            sim.local_step(w, p)
    # Group by candidate count so neither expert softmax nor labels see padding.
    opt = torch.optim.Adam(heads.parameters(), lr=0.008)
    groups = [
        torch.stack([x for x in samples if len(x) == n])
        for n in sorted({len(x) for x in samples})
    ]
    if not groups:
        raise ValueError("no trainable states")
    for _ in range(20):
        for x in groups:
            z = torch.cat((torch.eye(3), torch.rand(3, 3)), 0)
            z = (z / z.sum(1, keepdim=True)).repeat(len(x), 1)
            x = x.repeat_interleave(6, 0)
            with torch.no_grad():
                # Common prior plus weighted counterfactual objectives.
                scores = (
                    agent.actor(x).squeeze(-1)
                    + (x * (z @ OBJECTIVES)[:, None, :]).sum(-1) * 0.3
                )
                teacher = scores.softmax(-1)
            loss = sum(
                -(teacher * heads(x, z, k).log_softmax(-1)).sum(-1).mean()
                for k in METHODS
            )
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(heads.parameters(), 2, error_if_nonfinite=True)
            opt.step()
    return heads.eval(), len(samples)


class Guided:
    def __init__(self, base, heads, kind, z):
        self.base, self.heads, self.kind = base, heads, kind
        self.z = torch.tensor([z], dtype=torch.float32)
        self.beta = 0.0

    def actor(self, x):
        prior = self.base.actor(x)
        if self.beta == 0:
            return prior
        logits = self.heads(x[None], self.z, self.kind)[0, :, None]
        return prior + self.beta * ((logits - logits[:1]) - (prior - prior[:1]))


def state(w):
    return np.array(
        [
            w.net.coverage,
            w.met,
            w.fill,
            w.alive.mean(),
            np.mean(w.energy / w.c["capacity"]),
            np.mean(w.net.hops == 1),
        ]
    )


def rule(s):
    if s[0] < 1:
        return [0.15, 0.8, 0.05]
    if s[4] < 0.35:
        return [0.25, 0.25, 0.5]
    return [0.75, 0.2, 0.05]


def effort(s):
    if s[0] < 1:
        return "high"
    return "low" if s[1] < 1 else "local"


def fusion(age, ttl, initial, current, gated):
    if age < 0 or age >= ttl:
        return 0.0
    return math.exp(-age / ttl - 2 * np.abs(current - initial).mean()) if gated else 1.0


def snapshot(c, agent, seed):
    w = world(c, seed)
    p = sim.Planner.for_executor(agent, "A6-H1")
    prefix = []
    while w.slot + 60 <= c["slots"]:
        if not w.outage and (
            w.net.coverage == 0 or (sim.eligible(w).any() and sim.overloaded(w))
        ):
            break
        prefix.append(sim.local_step(w, p))
    else:
        raise ValueError(f"{seed} 未触发，不发送请求")
    return w, p, prefix


def play(snap, heads, kind, z, delay, ttl, gated):
    w, p, rows = deepcopy(snap)
    start = w.slot
    initial = state(w)
    agent = Guided(p.agent, heads, kind, z)
    p.agent = agent
    betas = []
    while w.slot <= w.c["slots"]:
        age = (w.slot - start) * w.c["dt"]
        agent.beta = fusion(age, ttl, initial, state(w), gated) if age >= delay else 0.0
        betas.append(agent.beta)
        rows.append(sim.local_step(w, p))
    return rows, mean(betas)


def parse_strategy(raw, count):
    if (
        not isinstance(raw, list)
        or len(raw) != 3
        or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in raw)
    ):
        return []
    if abs(sum(raw) - 1) > 0.01:
        return []
    return [v / sum(raw) for v in raw]


def request_body(a, snap, level):
    w, _, rows = snap
    obs = {
        "slot": w.slot,
        "dt": w.c["dt"],
        "horizon_seconds": a.ttl,
        "state": state(w).round(4).tolist(),
        "boats": len(w.boats),
        "recent_met_lost": [[r["met"], r["lost"]] for r in rows[-12:]],
        "wave_m": float(w.wave),
        "overload": float(sim.diagnostics(w.net, w.demand, w.c)["overload"]),
    }

    return {
        "model": a.model,
        "temperature": 0.2,
        "reasoning_effort": level,
        "max_tokens": a.max_tokens,
        "messages": [
            {
                "role": "system",
                "content": 'Set long-term priorities for maritime UAV relay control. Restore connectivity first if disrupted, relieve shared backhaul congestion and preserve battery. State order: boat coverage, demand met fraction, demand fill, live UAV fraction, mean battery fraction, direct gateway fraction. Recent counts are chronological. Return ONLY JSON {"plans":[service,connectivity,energy]} with three nonnegative numeric weights summing to 1. No flight actions.',
            },
            {"role": "user", "content": json.dumps(obs, allow_nan=False)},
        ],
    }


def ask(a, seed, snap, level, budget):
    path = a.out / f"{seed}_{level}.json"
    body = request_body(a, snap, level)
    key = b.digest(body)
    lock = path.with_suffix(".reserved")
    if path.exists():
        r = b.read(path)
        if r["request_sha"] != key:
            raise ValueError("缓存不匹配")
        return r
    if lock.exists():
        return {"z": [], "meta": {"status": "unknown"}}
    if not a.live or budget[0] <= 0:
        return None
    lock.touch(exist_ok=False)
    budget[0] -= 1
    print(seed, level, "请求长期战略", flush=True)
    z, meta = sim.query(body, 3, a.timeout, parse=parse_strategy, invalid="bad_weights")
    r = {"request_sha": key, "body": body, "meta": meta, "z": z}
    sim.save(path, r)
    if meta["status"].startswith("http_") or meta["status"] == "transport_error":
        budget[0] = 0
        print(meta["status"], "暂停后续请求")
    return r


def report(a, rows):
    b.csv_file(a.out / "paired.csv", rows)
    summary = []
    for key in sorted({(r["source"], r["method"]) for r in rows}):
        sub = [r for r in rows if (r["source"], r["method"]) == key]
        avg = {
            k: mean(r[k] for r in sub)
            for k in (
                "met_pct",
                "lost_boat_s",
                "energy_kj",
                "delta_met",
                "delta_lost",
                "changed_steps",
            )
        }
        summary.append(
            dict(
                source=key[0],
                method=key[1],
                n=len(sub),
                improved=sum(r["delta_lost"] <= 0 and r["delta_met"] > 0 for r in sub),
                more_loss=sum(r["delta_lost"] > 0 for r in sub),
                **avg,
            )
        )
    b.csv_file(a.out / "summary.csv", summary)


def run(a, c, agent, heads):
    rows = []
    levels = ("low", "high")
    budget = [
        a.max_calls
        - sum(
            (a.out / f"{s}_{l}.reserved").exists() or (a.out / f"{s}_{l}.json").exists()
            for s in a.seeds
            for l in levels
        )
    ]
    for seed in a.seeds:
        run_seed(a, c, agent, heads, seed, levels, budget, rows)
    print("结果", a.out.resolve())


def run_seed(a, c, agent, heads, seed, levels, budget, rows):
    snap = snapshot(c, agent, seed)
    s = state(snap[0])
    base = sim.finish(snap[:2], snap[2], [])[1]
    ref = sim.totals(base, c)
    print(seed, "触发时隙", snap[0].slot, "建议档位", effort(s), flush=True)

    def evaluate(source, method, z, delay, meta, level="", comparison=None):
        if z:
            trial, beta = play(
                snap,
                heads,
                "hyper" if method == "gated" else method,
                z,
                delay,
                a.ttl,
                method == "gated",
            )
        else:
            trial, beta = base, 0.0
        m = sim.totals(trial, c)
        row = dict(
            seed=seed,
            slot=snap[0].slot,
            event="blackout" if s[0] == 0 else "overload",
            source=source,
            method=method,
            level=level,
            status=meta["status"],
            seconds=delay,
            tokens=meta.get("total_tokens"),
            strategy=z,
            beta_mean=beta,
            versus=comparison[0] if comparison else None,
            strategy_changed_steps=sum(
                r["action"] != t["action"]
                for r, t in zip(comparison[1], trial, strict=True)
            )
            if comparison
            else None,
            strategy_delta_met=m["met_boat_s"] - comparison[2]["met_boat_s"]
            if comparison
            else None,
            strategy_delta_lost=m["lost_boat_s"] - comparison[2]["lost_boat_s"]
            if comparison
            else None,
            changed_steps=sum(
                r["action"] != t["action"] for r, t in zip(base, trial, strict=True)
            ),
            met_pct=100 * m["met_boat_s"] / (len(base) * len(c["usv"]) * c["dt"]),
            **m,
            delta_met=m["met_boat_s"] - ref["met_boat_s"],
            delta_lost=m["lost_boat_s"] - ref["lost_boat_s"],
        )
        rows.append(row)
        print(
            source,
            method,
            "Δ达标/失联艇秒",
            row["delta_met"],
            row["delta_lost"],
            flush=True,
        )

        return source, trial, m

    local = {"status": "offline"}
    fixed = {}
    evaluate("local", "cfppo", [], 0, local)
    for src, z in [
        ("fixed", [1 / 3] * 3),
        ("rule", rule(s)),
        ("random", np.random.default_rng(seed).dirichlet(np.ones(3)).tolist()),
    ]:
        for k in (*METHODS, "gated"):
            trial = evaluate(src, k, z, a.delay, local, comparison=fixed.get(k))
            if src == "fixed":
                fixed[k] = trial
    report(a, rows)
    for level in levels:
        if a.adaptive_only and level != effort(s):
            continue
        result = ask(a, seed, snap, level, budget)
        if result is None:
            continue
        meta = result["meta"]
        if meta["status"] == "unknown":
            print(seed, level, "未知请求，跳过")
            continue
        z = result["z"]
        if bool(z) != (meta["status"] == "ok") or (z and not parse_strategy(z, 3)):
            raise ValueError("缓存无效")
        delay = meta["seconds"]
        for k in (*METHODS, "gated"):
            match = evaluate(
                level + "_matched_rule", k, rule(s), delay, {"status": "matched"}
            )
            evaluate(level, k, z, delay, meta, level, match)
            if k == "gated" and level == effort(s):
                rows.append(dict(rows[-1], source="adaptive"))

        report(a, rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("results/s11_test"))
    p.add_argument("--out", type=Path, default=Path("results/s11_strategy_v1"))
    p.add_argument(
        "--seeds", nargs="+", type=int, default=[1001, 1002, 1003, 1004, 1005, 1007]
    )
    p.add_argument("--ttl", type=int, default=600)
    p.add_argument("--delay", type=int, default=30)
    p.add_argument("--rank", type=int, choices=[2, 4, 8], default=4)
    p.add_argument("--model", type=sim.model_id_arg, default=sim.MODEL)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--live", action="store_true")
    p.add_argument("--adaptive-only", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    a = p.parse_args(argv)
    if (
        len(set(a.seeds)) != len(a.seeds)
        or set(a.seeds) & set(TRAIN)
        or min(a.seeds) < 0
    ):
        p.error("训练种子和评估种子不得重复")
    if not 0 <= a.delay < a.ttl or min(a.timeout, a.max_tokens) <= 0:
        p.error("检查时延、有效期和接口参数")
    if a.max_calls < 0 or a.live != (a.max_calls > 0):
        p.error("真实请求需 --live 和正数 --max-calls")
    key = os.getenv("TONGJI_API_KEY", "").strip()
    if a.live and (
        not key
        or not key.isascii()
        or not key.isprintable()
        or any(ch.isspace() for ch in key)
    ):
        p.error("缺少 TONGJI_API_KEY")
    torch.set_num_threads(1)
    torch.manual_seed(11)
    c = sim.config()
    path = sim.checkpoint(a.models, 11)
    if not path.exists():
        p.error(f"找不到 {path}，请用 --models 指定含 cfppo.pt 的目录")
    agent = sim.make_policy(world(c, 0), "cfppo")
    origin = sim.load_model(path, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8:
        p.error("使用 seed 11、8 回合 CFPPO")
    agent.eval().requires_grad_(False)
    agent.action_mode = "argmax"
    settings = {
        k: v
        for k, v in vars(a).items()
        if k not in ("live", "max_calls", "models", "out")
    }
    settings.update(
        train=list(TRAIN), model_sha=sim.sha(path), config_sha=b.digest(c), version=1
    )
    a.out.mkdir(parents=True, exist_ok=True)
    info = a.out / "settings.json"
    if info.exists():
        if b.read(info) != settings:
            p.error("配置改变，请使用新目录")
    elif any(a.out.iterdir()):
        p.error("请选择空目录")
    else:
        sim.save(info, settings)
    print("拟合三个战略头", TRAIN, flush=True)
    heads, n = fit(c, agent, a.rank)
    print("训练快照", n, flush=True)
    run(a, c, agent, heads)


if __name__ == "__main__":
    main()
