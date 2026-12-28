"""S11/A6-H1 单次指导配对实验。放在 moni 仓库根目录运行，默认离线。

Same observed state, trace, controller and evaluation window for all arms.
Each arm has at most one request. This screening experiment does not train a policy.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from copy import deepcopy
from datetime import datetime
from http.client import HTTPException
from pathlib import Path
from urllib import error, request

import numpy as np
import torch

from relay.__main__ import load_model, make_policy, sha
from relay.ablation import checkpoint
from relay.lookahead import Planner
from relay.online import validate
from relay.plans import current, eligible, search, teacher
from relay.provider import NoRedirect, model_id_arg, payload
from relay.routing import diagnostics
from relay.scenarios import Trace, config
from relay.world import World

MODEL = "GLM-5.3-Flash"
URL = "https://agi.tongji.edu.cn/v1/chat/completions"
LEVELS = ("low", "high", "max")
STATES = ("initial", "overload", "risk")


def overloaded(w):
    diag = diagnostics(w.net, w.demand, w.c)
    return (
        w.net.coverage == 1
        and w.met == 0
        and diag["used_gateways"] == 1
        and diag["overload"] > 0
    )


def collect(c, agent, seed, states):
    """Take snapshots before acting. No lookahead into future observations."""
    w = World(c, Trace(c, "S11", seed, True), online_kind="cfppo", balance=True)
    planner = Planner.for_executor(agent, "A6-H1")
    saved = {}
    while w.slot + c["planner"]["horizon"] <= c["slots"]:
        condition = {
            "initial": w.slot == 1,
            "overload": overloaded(w),
            "risk": w.risk.max() >= c["risk"]["critical"],
        }
        if not w.outage and eligible(w).any():
            for name in states:
                if name not in saved and condition[name]:
                    saved[name] = deepcopy((w, planner))
        if len(saved) == len(states):
            return saved
        w.step(planner.act(w)[0])
    raise SystemExit(f"轨迹缺少指定状态 {sorted(set(states) - set(saved))}，未发请求。")


def candidates(raw, count):
    """Keep only numeric deployment coordinates. No free-form model text."""
    result = []
    if not isinstance(raw, list):
        return result
    for index, plan in enumerate(raw[:3]):
        points = plan.get("xyz") if isinstance(plan, dict) else None
        if (
            isinstance(points, list)
            and len(points) == count
            and all(
                isinstance(v, list)
                and len(v) == 3
                and all(type(x) in (int, float) and math.isfinite(x) for x in v)
                for v in points
            )
        ):
            result.append({"name": f"candidate_{index + 1}", "xyz": points})
    return result


def query(body, count, timeout, *, parse=candidates, invalid="bad_coordinates"):
    """One non-streaming direct POST, no redirects, retries or key logging."""
    req = request.Request(
        URL,
        data=json.dumps(body, allow_nan=False).encode(),
        headers={
            "Authorization": "Bearer " + os.environ["TONGJI_API_KEY"].strip(),
            "Content-Type": "application/json",
        },
    )
    opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
    meta = {"status": "transport_error"}
    raw = []
    start = time.monotonic()
    try:
        with opener.open(req, timeout=timeout) as response:
            buf = response.read(4 * 1024 * 1024 + 1)
            if len(buf) > 4 * 1024 * 1024:
                raise ValueError("Response too large")
            data = json.loads(buf)
        usage = data.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if type(usage.get(key)) is int:
                meta[key] = usage[key]
        reasoning = (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens"
        )
        if type(reasoning) is int:
            meta["reasoning_tokens"] = reasoning
        choice = data["choices"][0]
        finish = choice.get("finish_reason")
        if finish == "length":
            meta["status"] = "truncated"
        elif finish not in (None, "stop"):
            meta["status"] = "finish_error"
        else:
            text = choice["message"]["content"].strip()
            obj = json.loads(text.removeprefix("```json").removesuffix("```").strip())
            raw = parse(obj["plans"], count)
            meta["status"] = "ok" if raw else invalid
    except error.HTTPError as exc:
        meta["status"] = f"http_{exc.code}"
        exc.close()
    except TimeoutError:
        meta["status"] = "timeout"
    except (OSError, HTTPException):
        meta["status"] = "transport_error"
    except (
        ValueError,
        AttributeError,
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        RecursionError,
    ):
        meta["status"] = "invalid_reply"
    meta["seconds"] = time.monotonic() - start
    if meta["seconds"] > timeout:
        meta["status"] = "timeout"
        raw = []
    return raw, meta


def score(plan):
    # Fixed, causal ranking, independent of effort. Prefer autonomy on exact ties.
    return tuple(float(plan.features[j]) for j in (0, 6, 7))


def evaluate(snapshot, proposals=(), delay=0):
    """At time t+d validate the candidates using the updated world, then guide softly."""
    return run_window(*deepcopy(snapshot), proposals, delay)


def run_window(w, planner, proposals, delay, record=None):
    """Advance an owned snapshot, keeping the planner queue available for continuation."""
    p = w.c["planner"]
    active = None
    accepted = 0
    selected = ""
    guided_slots = 0
    first_guide = None
    acts = []
    met = lost = multi_exit = guide_opportunities = 0
    cost = fill = 0.0
    original = eligible(w)
    arrival = "no_candidate" if not proposals else "late"
    for step in range(p["horizon"]):
        if step == delay and proposals and delay <= p["timeout"]:
            if w.outage:
                arrival = "link_down"
            elif not np.array_equal(eligible(w), original):
                arrival = "eligible_changed"
            else:
                plans = validate(w, proposals)
                accepted = len(plans)
                arrival = "checked"
                chosen = max([current(w), *plans], key=score)
                if chosen.assigned.any():
                    active = chosen
                    selected = chosen.name
        if active and (w.outage or (active.assigned & ~w.alive).any()):
            active = None
        guide = teacher(w, active) if active else None
        action, diag = planner.act(w, guide, p["mix"] if active else 0.0)
        if "guide_changed_top" in diag:
            guide_opportunities += 1
        if diag.get("guide_changed_top"):
            guided_slots += 1
            if first_guide is None:
                first_guide = step
        if np.count_nonzero(action) > 1 or (w.outage and action.any()):
            raise ValueError("Illegal action")
        acts.append(action.tolist())
        row = w.step(action)
        if record is not None:
            record(row, diag)
        cost += float(row["cost_j"])
        # A movement influences the next slot. Compare t+1 through t+H, including waiting.
        met += int(np.count_nonzero(w.shared >= w.demand))
        lost += int(np.count_nonzero(w.net.owner < 0))
        fill += float(w.fill)
        multi_exit += diagnostics(w.net, w.demand, w.c)["used_gateways"] >= 2
    dt = w.c["dt"]
    return {
        "arrival": arrival,
        "valid": accepted,
        "selected": selected,
        "guide_opportunities": guide_opportunities,
        "changed_steps": guided_slots,
        "first_change_offset": first_guide,
        "met_boat_s": met * dt,
        "lost_boat_s": lost * dt,
        "mean_fill": fill / p["horizon"],
        "multi_exit_s": multi_exit * dt,
        "energy_kj": cost / 1000,
    }, acts


def summarize(snapshot, proposals, meta, baseline):
    dt = snapshot[0].c["dt"]
    delay = meta.get("delay_slots")
    if delay is None:
        delay = math.ceil(meta["seconds"] / dt)
    metrics, acts = evaluate(snapshot, proposals, delay)
    base, base_acts = baseline
    # Diagnostic only. Reuse exactly the same output, without any additional API call.
    instant = evaluate(snapshot, proposals, 0)[0] if proposals and delay else metrics
    first = next(
        (i for i, (a, b) in enumerate(zip(acts, base_acts, strict=True)) if a != b),
        None,
    )
    if first is not None and first < delay:
        raise AssertionError("Action changed before the reply")
    return dict(
        **metrics,
        delay_slots=delay,
        first_divergence_s=None if first is None else first * dt,
        delta_met_boat_s=metrics["met_boat_s"] - base["met_boat_s"],
        delta_lost_boat_s=metrics["lost_boat_s"] - base["lost_boat_s"],
        delta_fill_pp=round(100 * (metrics["mean_fill"] - base["mean_fill"]), 6),
        delta_multi_exit_s=metrics["multi_exit_s"] - base["multi_exit_s"],
        delta_energy_kj=round(metrics["energy_kj"] - base["energy_kj"], 6),
        instant_valid=instant["valid"],
        instant_selected=instant["selected"],
        instant_changed_steps=instant["changed_steps"],
        instant_delta_met_boat_s=instant["met_boat_s"] - base["met_boat_s"],
        instant_delta_lost_boat_s=instant["lost_boat_s"] - base["lost_boat_s"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/s11_test"))
    parser.add_argument("--seed", type=int, default=300)
    parser.add_argument("--order-seed", type=int, help="只改变档位顺序，不改变轨迹")
    parser.add_argument("--model", type=model_id_arg, default=MODEL)
    parser.add_argument("--states", nargs="+", choices=STATES, default=["overload"])
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-calls", type=int, default=0)
    parser.add_argument("--live", action="store_true", help="Send paid Tongji requests")
    parser.add_argument("--out", type=Path, default=Path("results/effort_pilot"))
    a = parser.parse_args()
    required = len(a.states) * len(LEVELS)
    if len(set(a.states)) != len(a.states) or a.max_tokens <= 0 or a.timeout <= 0:
        parser.error("状态不得重复，输出上限与超时必须大于 0")
    if a.live:
        if a.max_calls < required:
            parser.error(f"要完成整组对照需授权 {required} 次。未发请求。")
        key = os.getenv("TONGJI_API_KEY", "").strip()
        if (
            not key
            or not key.isascii()
            or not key.isprintable()
            or any(c.isspace() for c in key)
        ):
            parser.error("请检查本机 TONGJI_API_KEY，勿发送密钥")
    elif a.max_calls:
        parser.error("真实调用还需要显式 --live。未发请求。")
    torch.set_num_threads(1)
    c = config()
    path = checkpoint(a.models, 11)
    if not path.is_file():
        parser.error(
            "未找到 results/s11_test/models11/cfppo/cfppo.pt，请用 --models 指定本地模型目录"
        )
    agent = make_policy(World(c, Trace(c, "S11", 0)), "cfppo")
    origin = load_model(path, agent, "cfppo")
    if origin["seed"] != 11 or origin["episodes"] != 8 or a.seed in range(11, 19):
        parser.error("需要种子 11、8 回合的 CFPPO 和独立的评估种子")
    agent.action_mode = "argmax"
    snapshots = collect(c, agent, a.seed, a.states)
    root = a.out / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, exist_ok=False)
    order = list(LEVELS)
    order_seed = a.seed if a.order_seed is None else a.order_seed
    random.Random(order_seed).shuffle(order)
    schedule = {s: order[i:] + order[:i] for i, s in enumerate(a.states)}
    settings = {
        "mode": "live" if a.live else "offline_rule",
        "backend": "tongji" if a.live else "local",
        "model": a.model if a.live else None,
        "scenario": "S11",
        "executor": "A6-H1",
        "trace_seed": a.seed,
        "low_sha": sha(path),
        "schedule": schedule if a.live else None,
        "max_tokens": a.max_tokens,
        "timeout_s": a.timeout,
        "max_calls": a.max_calls,
        "mix": c["planner"]["mix"],
        "selector": "coverage, met, fill (lexicographic, ties favor autonomy)",
        "temperature": c["planner"]["generation_temp"],
        "order_seed": order_seed,
        "window_slots": c["planner"]["horizon"],
        "dt": c["dt"],
    }
    (root / "settings.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    print("结果目录", root.resolve(), flush=True)
    print("同济请求上限", required if a.live else 0, flush=True)
    calls = 0
    with (root / "summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = None
        for state in a.states:
            snapshot = snapshots[state]
            w = snapshot[0]
            base = evaluate(snapshot)
            print(
                state,
                "slot",
                w.slot,
                "QoS",
                round(w.met, 3),
                "coverage",
                round(w.net.coverage, 3),
            )
            body = payload(w, [], False, a.model)
            body["max_tokens"] = a.max_tokens
            fingerprint = hashlib.sha256(
                json.dumps(body, sort_keys=True).encode()
            ).hexdigest()
            for level in ["local", *(schedule[state] if a.live else ["offline_rule"])]:
                stamp = datetime.now().astimezone().isoformat(timespec="seconds")
                if level == "local":
                    proposals, meta = [], {"status": "local", "delay_slots": 0}
                elif level == "offline_rule":
                    proposals = search(w, False)
                    meta = {
                        "status": "offline_rule",
                        "delay_slots": c["planner"]["delay"],
                    }
                else:
                    if calls >= a.max_calls:
                        raise RuntimeError("调用预算已用完")
                    calls += 1
                    print(f"同济 {calls}/{required}，请求档位 {level}", flush=True)
                    proposals, meta = query(
                        dict(body, reasoning_effort=level),
                        int(eligible(w).sum()),
                        a.timeout,
                    )
                    meta["delay_slots"] = math.ceil(meta["seconds"] / c["dt"])
                    # Only sanitized numeric plans and metadata are persisted, never raw replies.
                    (root / f"{state}_{level}.json").write_text(
                        json.dumps(
                            dict(
                                effort=level,
                                state_sha=fingerprint,
                                proposals=proposals,
                                **meta,
                            ),
                            allow_nan=False,
                        ),
                        encoding="utf-8",
                    )
                result = summarize(snapshot, proposals, meta, base)
                record = dict(
                    state=state,
                    slot=w.slot,
                    start_covered=int(np.count_nonzero(w.net.owner >= 0)),
                    start_met=int(np.count_nonzero(w.shared >= w.demand)),
                    start_gateways=diagnostics(w.net, w.demand, w.c)["used_gateways"],
                    effort=level,
                    status=meta["status"],
                    start_local=stamp,
                    state_sha=fingerprint,
                    shaped=len(proposals),
                    **{
                        k: meta.get(k)
                        for k in (
                            "seconds",
                            "prompt_tokens",
                            "completion_tokens",
                            "reasoning_tokens",
                            "total_tokens",
                        )
                    },
                    **result,
                )
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                stream.flush()
                print(
                    level,
                    meta["status"],
                    "可行",
                    result["valid"],
                    "采纳",
                    result["selected"] or "-",
                    "相对本地达标艇秒变化",
                    result["delta_met_boat_s"],
                    "断连艇秒变化",
                    result["delta_lost_boat_s"],
                    "零等待达标艇秒变化",
                    result["instant_delta_met_boat_s"],
                    flush=True,
                )
                if meta["status"].startswith(("http_3", "http_4")):
                    raise SystemExit("请先核对协议、权限和限流，停止本轮调用。")


if __name__ == "__main__":
    main()
