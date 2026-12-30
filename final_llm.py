"""Small paired Tongji role pilot. No live requests unless --live and --max-calls."""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import s11_budget as io
from topology_report import choose

SOURCE = Path(__file__).resolve().parent / "benchmarks" / "topology_v1"
INPUT_SHA = "9d6b22acab67ebc87925fa211e94d2d281518a3a6d2505215ffb392beeda401f"
LEVELS = ("low", "high", "max")
DEADLINE = 10
METRICS = ("met_pct", "lost_boat_s", "blackout_s", "energy_kj")
TOKENS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")
SYSTEM = """Choose one first relay UAV for a simulated maritime blackout. After its straight maneuver, local recovery repeats as needed. Minimize long-term disconnected boat-seconds first, then maximize boat-seconds meeting demand, then save energy. A slot lasts 5 seconds. Each option has an id, current xyz in metres, residual joules, endpoint direct ship SINR (linear), endpoint coverage contribution, action and steps. Actions 1-8 are E,W,N,S,NE,SE,NW,SW at 100 m/step, 9/10 up/down at 15 m/step. Forecast arrays at 10,60,120 slots are [disconnected boat-seconds, demand-met boat-seconds, kJ]. They extrapolate observed interference motion, freezing boats and sea. Future motion is uncertain. Keep reasoning brief. Return only {"plans":[id]} with one integer from the options."""


def visible(row):
    opts = []
    for item in row["options"]:
        f = item["features"]
        forecasts = [
            [m["lost_boat_s"], m["met_boat_s"], round(m["energy_kj"], 3)]
            for m in (item["forecast"][h] for h in ("10", "60", "120"))
        ]
        opts.append(
            {
                "id": item["uav"],
                "xyz": [round(x, 2) for x in f["pos"]],
                "joules": round(f["energy"], 2),
                "sinr": round(f["sinr"], 7),
                "contribution": round(f["topology"], 5),
                "action": item["action"],
                "steps": item["steps"],
                "forecast": forecasts,
            }
        )
    return {"slot": row["slot"], "options": opts}


def route(picks):
    votes = Counter(picks[k] for k in ("Repeat", "energy", "sinr", "10", "60", "120"))
    if len(votes) == 1:
        return "local"
    if len(votes) >= 3:
        return "max"
    return "low" if max(votes.values()) == 5 else "high"


def schedule():
    rows = io.read(SOURCE / "pilot_inputs.json")
    if io.digest(rows) != INPUT_SHA:
        raise ValueError("候选输入校验失败，请恢复同一提交的文件")
    jobs = []
    for n, row in enumerate(rows):
        picks = choose(row["slot"], row["options"])
        ids = [o["uav"] for o in row["options"]]
        if not row["slot"] or len(set(ids)) != len(ids) or len(ids) < 2:
            raise ValueError("无可用分支")
        jobs.append(
            {
                "env": row["env"],
                "case": row["case"],
                "ids": ids,
                "picks": picks,
                "adaptive": route(picks),
                "message": json.dumps(visible(row), separators=(",", ":")),
                "order": LEVELS[n % 3 :] + LEVELS[: n % 3],
            }
        )
    return jobs


def outcomes(jobs):
    # Only for scoring, never used to construct requests or select an effort.
    with (SOURCE / "candidates.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {(int(r["env"]), r["case"], int(r["idx"])): r for r in csv.DictReader(f)}
    result = {}
    for j in jobs:
        key = (j["env"], j["case"])
        values = []
        for i, u in enumerate(j["ids"]):
            r = rows[(*key, i)]
            if int(r["uav"]) != u:
                raise ValueError("候选顺序与评分表不一致")
            values.append({k: float(r[k]) for k in METRICS})
        result[key] = values
    return result


def request_body(j, level, args):
    return {
        "model": args.model,
        "reasoning_effort": level,
        "temperature": 0.2,
        "max_tokens": args.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": j["message"]},
        ],
    }


def parse_role(raw, ids):
    if (
        isinstance(raw, list)
        and len(raw) == 1
        and type(raw[0]) is int
        and raw[0] in ids
    ):
        return raw
    return []


def prefix(j):
    return f"{j['env']}_{j['case']}"


def collect(args, jobs):
    used = len(list(args.out.glob("*.reserved")))
    for j in jobs:
        for level in j["order"]:
            path = args.out / f"{prefix(j)}_{level}.json"
            lock = path.with_suffix(".reserved")
            if path.exists() or lock.exists():
                continue
            if used >= args.max_calls:
                return
            body = request_body(j, level, args)
            key = os.getenv("TONGJI_API_KEY", "").strip()
            if (
                not key
                or not key.isascii()
                or not key.isprintable()
                or any(c.isspace() for c in key)
            ):
                raise ValueError("请在本机配置 TONGJI_API_KEY，不要发送密钥")
            lock.touch(exist_ok=False)
            used += 1
            print(f"[{used}/{args.max_calls}] {prefix(j)} {level} ...", flush=True)
            reply, meta = io.query(
                body,
                len(j["ids"]),
                args.timeout,
                parse=lambda raw, _, ids=j["ids"]: parse_role(raw, ids),
                invalid="bad_role",
            )
            io.save(path, {"sha": io.digest(body), "reply": reply, "meta": meta})
            status = meta["status"]
            print(status, round(meta["seconds"], 2), "s", flush=True)
            if status.startswith("http_") or status == "transport_error":
                print("接口异常，已暂停新请求。处理后重跑原命令，已记录的调用不重试。")
                return


def read_result(args, j, level):
    path = args.out / f"{prefix(j)}_{level}.json"
    lock = path.with_suffix(".reserved")
    if not path.exists():
        return {"status": "unknown" if lock.exists() else "pending", "reply": None}
    result = io.read(path)
    meta = result["meta"]
    reply = parse_role(result["reply"], j["ids"])
    if (
        not lock.exists()
        or result["sha"] != io.digest(request_body(j, level, args))
        or bool(reply) != (meta["status"] == "ok")
    ):
        raise ValueError(f"缓存不匹配 {path.name}")
    return dict(meta, reply=reply[0] if reply else None)


def report(args, jobs, truth):
    calls, paired = [], []
    pending = unknown = 0
    for j in jobs:
        key = (j["env"], j["case"])
        results = {k: read_result(args, j, k) for k in LEVELS}
        for level, r in results.items():
            pending += r["status"] == "pending"
            unknown += r["status"] == "unknown"
            calls.append(
                dict(
                    env=key[0],
                    case=key[1],
                    level=level,
                    adaptive=j["adaptive"],
                    **{k: r.get(k) for k in ("status", "reply", "seconds", *TOKENS)},
                )
            )
        if any(r["status"] == "pending" for r in results.values()):
            continue
        opts = truth[key]
        for method in ("Repeat", "sinr", "60", *LEVELS, "adaptive"):
            level = j["adaptive"] if method == "adaptive" else method
            r = results.get(level, {"status": "local", "reply": None})
            timely = r["status"] == "ok" and r["seconds"] <= DEADLINE
            suggested = j["ids"].index(r["reply"]) if r["reply"] is not None else None
            idx = suggested if timely else j["picks"].get(level, 0)
            obs = opts[idx]
            paired.append(
                dict(
                    env=key[0],
                    case=key[1],
                    method=method,
                    level=level,
                    status=r["status"],
                    seconds=r.get("seconds"),
                    total_tokens=r.get("total_tokens"),
                    reply=r["reply"],
                    timely=timely,
                    fallback=level in LEVELS and not timely,
                    applied=j["ids"][idx],
                    changed=idx != 0,
                    **obs,
                    delta_met_pct=obs["met_pct"] - opts[0]["met_pct"],
                    delta_lost_boat_s=obs["lost_boat_s"] - opts[0]["lost_boat_s"],
                    proposed_lost_boat_s=opts[suggested]["lost_boat_s"]
                    if suggested is not None
                    else None,
                    proposed_met_pct=opts[suggested]["met_pct"]
                    if suggested is not None
                    else None,
                )
            )
    groups = defaultdict(list)
    for row in paired:
        groups[row["method"]].append(row)
    summary = []
    for method, rows in groups.items():
        times = sorted(r["seconds"] for r in rows if r["seconds"] is not None)
        tokens = [r["total_tokens"] for r in rows if r["total_tokens"] is not None]
        summary.append(
            dict(
                method=method,
                n=len(rows),
                calls=sum(r["level"] in LEVELS for r in rows),
                ok=sum(r["status"] == "ok" for r in rows),
                timely=sum(r["timely"] for r in rows),
                fallback=sum(r["fallback"] for r in rows),
                changed=sum(r["changed"] for r in rows),
                p50_s=median(times) if times else None,
                p95_s=times[math.ceil(len(times) * 0.95) - 1] if times else None,
                known_usage=len(tokens),
                known_total_tokens=sum(tokens) if tokens else None,
                **{
                    k: mean(r[k] for r in rows)
                    for k in (*METRICS, "delta_met_pct", "delta_lost_boat_s")
                },
            )
        )
    io.csv_file(args.out / "requests.csv", calls)
    io.csv_file(args.out / "paired.csv", paired)
    io.csv_file(args.out / "summary.csv", summary)
    progress = {
        "planned": len(calls),
        "pending": pending,
        "unknown": unknown,
        "complete": not pending and not unknown,
        "paired_snapshots": len(paired) // 7,
    }
    io.save(args.out / "progress.json", progress)
    print(
        "已配对",
        progress["paired_snapshots"],
        "组，待请求",
        pending,
        "状态未知",
        unknown,
        "结果目录",
        args.out,
    )
    if unknown:
        print("未知请求占用预算且不重发，按回退计入，报告不完整。")
    for r in summary:
        print(
            f"{r['method']:10} 达标 {r['met_pct']:.2f}% 失联 {r['lost_boat_s']:.2f} 艇秒"
        )


def run(args):
    jobs = schedule()
    truth = outcomes(jobs)
    settings = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "timeout": args.timeout,
        "deadline": DEADLINE,
        "inputs": INPUT_SHA,
        "schedule": io.digest(jobs),
        "system": SYSTEM,
        "metrics": io.digest(list(truth.values())),
    }
    path = args.out / "settings.json"
    if path.exists():
        if io.read(path) != settings:
            raise ValueError("实验配置变更，请使用新的 --out")
    elif args.out.exists() and any(args.out.iterdir()):
        raise ValueError("目录不为空且缺少实验配置")
    print(
        args.model,
        "共",
        len(jobs),
        "组，最多",
        len(jobs) * 3,
        "次请求，自适应选档",
        dict(Counter(j["adaptive"] for j in jobs)),
    )
    if not args.live and not path.exists():
        print("离线检查通过，未请求模型。")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        io.save(path, settings)
    for j in jobs:
        for level in LEVELS:
            read_result(args, j, level)
    try:
        if args.live:
            collect(args, jobs)
    finally:
        report(args, jobs, truth)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument(
        "--max-calls", type=int, default=0, help="该目录累计上限，含中断和失败"
    )
    p.add_argument("--model", type=io.model_id_arg, default="GLM-5.3-Flash")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--out", type=Path, default=Path("results/final_llm_v1"))
    a = p.parse_args(argv)
    if (
        a.max_tokens <= 0
        or a.timeout <= 0
        or a.max_calls < 0
        or a.live != (a.max_calls > 0)
    ):
        p.error("真实请求需同时设置 --live 和正数 --max-calls，超时和输出上限必须为正")
    try:
        run(a)
    except (ValueError, KeyError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
