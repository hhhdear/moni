"""Collect paired S11 reasoning-budget trials. Default mode only checks the schedule."""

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
from pathlib import Path
from statistics import mean

from s11_llm_paths import LEVELS, MODEL, model_id_arg, parse_paths, query, save

SOURCE = Path("results/s11_eval_1001_1030")
SEEDS = tuple(range(1001, 1031))
SOFT = {
    "B0": None,
    "B1": None,
    "B2": None,
    "B3": 1000,
    "B4": 2000,
    "B5": 4000,
    "B6": 8000,
}
PROMPT_SHA = "ebd78548f7c39f52f668c63aa8e843a1a8d25aa456275453a1abf7e6c08557a6"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def prompts():
    data = {s: read(SOURCE / str(s) / "low.json")["body"]["messages"] for s in SEEDS}
    if digest(list(data.values())) != PROMPT_SHA:
        raise ValueError("原始提示已变动，请核对 1001–1030 档案")
    return data


def payload(messages, model, group, level, large):
    # B2 vs B3-B6 changes the reasoning instruction only.
    body = {
        "model": model,
        "reasoning_effort": level,
        "messages": deepcopy(messages),
        "temperature": 0.2,
    }
    if group != "B1":
        body["max_tokens"] = 8192 if group == "B0" else large
    if SOFT[group]:
        body["messages"][0]["content"] += (
            f"\nTarget at most {SOFT[group]} reasoning tokens before returning the JSON."
        )
    return body


def schedule(cfg):
    rng = random.Random(cfg["order_seed"])
    tasks = []
    for rep in range(1, cfg["repeats"] + 1):
        for seed in cfg["seeds"]:
            block = [(rep, seed, g, l) for g in cfg["groups"] for l in cfg["levels"]]
            rng.shuffle(block)
            tasks.extend(block)
    return tasks


def filename(root, task):
    rep, seed, g, l = task
    return root / str(seed) / f"r{rep}_{g}_{l}.json"


def csv_file(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        tmp.replace(path)
    except PermissionError:
        alt = path.with_suffix(".latest.csv")
        tmp.replace(alt)
        print("文件被占用，已另存", alt)


def item(task, body, result):
    rep, seed, g, l = task
    if result["request_sha"] != digest(body):
        raise ValueError("请求与缓存不一致")
    m = result["meta"]
    paths = result["paths"]
    if parse_paths(paths, 8) != paths or bool(paths) != (m["status"] == "ok"):
        raise ValueError("无效结果缓存")
    target = SOFT[g]
    tokens = m.get("reasoning_tokens")
    return {
        "repeat": rep,
        "seed": seed,
        "group": g,
        "level": l,
        "hard": body.get("max_tokens", "default"),
        "soft": target,
        "start": result["start"],
        "status": m["status"],
        "seconds": m.get("seconds"),
        "paths": len(paths),
        "reasoning_tokens": tokens,
        "within_soft": int(tokens <= target) if target and tokens is not None else None,
        "prompt_tokens": m.get("prompt_tokens"),
        "completion_tokens": m.get("completion_tokens"),
        "total_tokens": m.get("total_tokens"),
    }


def average(rows, k):
    vals = [r[k] for r in rows if r[k] is not None]
    return mean(vals) if vals else None


def summarize(rows):
    groups = []
    for g, l in sorted({(r["group"], r["level"]) for r in rows}):
        sub = [r for r in rows if (r["group"], r["level"]) == (g, l)]
        ok = [r for r in sub if r["status"] == "ok"]
        known = [r for r in sub if r["total_tokens"] is not None]
        groups.append(
            {
                "group": g,
                "level": l,
                "n": len(sub),
                "ok": len(ok),
                "ok_rate": len(ok) / len(sub),
                "truncated": sum(r["status"] == "truncated" for r in sub),
                "mean_seconds": average(sub, "seconds"),
                "mean_ok_seconds": average(ok, "seconds"),
                "mean_reasoning": average(sub, "reasoning_tokens"),
                "reasoning_n": sum(r["reasoning_tokens"] is not None for r in sub),
                "soft_n": sum(r["within_soft"] is not None for r in sub),
                "soft_rate": average(sub, "within_soft"),
                "ok_soft_rate": average(ok, "within_soft"),
                "tokens_known_n": len(known),
                "tokens_known_sum": sum(r["total_tokens"] for r in known),
            }
        )
    return groups


def collect(root, cfg, data, cap, pause):
    jobs = schedule(cfg)
    rows = []
    remaining = cap - sum(
        path.exists() or path.with_suffix(".reserved").exists()
        for path in (filename(root, job) for job in jobs)
    )
    used = 0
    halt = False
    for i, task in enumerate(jobs, 1):
        _, s, g, l = task
        body = payload(data[s], cfg["model"], g, l, cfg["large"])
        path = filename(root, task)
        lock = path.with_suffix(".reserved")
        if path.exists():
            result = read(path)
        elif lock.exists():
            # A prior process may have sent this request. Never send it again.
            result = {
                "request_sha": digest(body),
                "start": None,
                "meta": {"status": "unknown"},
                "paths": [],
            }
            print("状态未知，保留预算并跳过", path)
        elif remaining <= 0 or halt:
            continue
        else:
            if used and pause:
                time.sleep(pause)
            path.parent.mkdir(exist_ok=True)
            lock.touch(exist_ok=False)
            remaining -= 1
            start = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"[{i}/{len(jobs)}] {s} {g} {l}", flush=True)
            paths, meta = query(
                body, 8, cfg["timeout"], parse=parse_paths, invalid="bad_path"
            )
            result = {
                "request_sha": digest(body),
                "start": start,
                "meta": meta,
                "paths": paths,
            }
            save(path, result)
            print(
                meta["status"],
                round(meta["seconds"], 2),
                "s, reasoning",
                meta.get("reasoning_tokens"),
                flush=True,
            )
            status = meta["status"]
            halt = status.startswith("http_") or status == "transport_error"
        rows.append(item(task, body, result))
        used += 1
        if used % 10 == 0:
            csv_file(root / "requests.csv", rows)
    csv_file(root / "requests.csv", rows)
    csv_file(root / "summary.csv", summarize(rows))
    print("累计记录", used, "计划", len(jobs), "结果目录", root.resolve())
    if halt:
        raise SystemExit(
            "HTTP 或网络错误，已停止。请检查 requests.csv、平台参数及额度；失败样本不自动重试。"
        )
    if used < len(jobs):
        print("达到本次上限；可在同一目录提高 --max-calls 接着跑。")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=model_id_arg, default=MODEL)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    p.add_argument("--levels", nargs="+", choices=LEVELS, default=list(LEVELS))
    p.add_argument("--groups", nargs="+", choices=list(SOFT), default=list(SOFT))
    p.add_argument("--large", type=int, default=32768)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--interval", type=float, default=1)
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--order-seed", type=int, default=11)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/s11_budget_v1"))
    a = p.parse_args(argv)
    if any(len(set(v)) != len(v) for v in (a.groups, a.levels, a.seeds)):
        p.error("种子、组别及档位不能重复")
    if (
        min(a.timeout, a.repeats, a.large) <= 0
        or not math.isfinite(a.interval)
        or a.interval < 0
    ):
        p.error("检查超时、间隔、输出上限和重复数")
    if a.max_calls < 0 or a.live != (a.max_calls > 0):
        p.error("真实调用必须同时提供 --live 和正数 --max-calls")
    data = prompts()
    cfg = {
        k: vars(a)[k]
        for k in (
            "model",
            "seeds",
            "groups",
            "levels",
            "large",
            "timeout",
            "repeats",
            "order_seed",
        )
    }
    cfg.update(
        prompt_sha=PROMPT_SHA,
        design=1,
        requests_sha=digest(
            [
                payload(data[a.seeds[0]], a.model, g, l, a.large)
                for g in a.groups
                for l in a.levels
            ]
        ),
    )
    jobs = schedule(cfg)
    print("计划", len(jobs), "次；目录累计请求上限", min(a.max_calls, len(jobs)))
    if not a.live:
        print("仅检查计划，未请求 API。")
        return
    key = os.getenv("TONGJI_API_KEY", "").strip()
    if (
        not key
        or not key.isascii()
        or not key.isprintable()
        or any(ch.isspace() for ch in key)
    ):
        p.error("请检查本机 TONGJI_API_KEY")
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    if settings.exists():
        if read(settings) != cfg:
            p.error("已有目录参数不同，请保留原参数或更换目录")
    elif any(root.iterdir()):
        p.error("请选择空目录")
    else:
        save(settings, cfg)
    collect(root, cfg, data, a.max_calls, a.interval)


if __name__ == "__main__":
    main()
