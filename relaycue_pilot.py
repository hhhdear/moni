"""RelayCue-PPO / T7: paired duty-notice diagnostic, no network by default."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean

import relief_scene as scene
import s11_budget as io

SYSTEM = """You coordinate maritime multi-hop relays. A survey order requires one mid-chain bridge to stop relaying during bridge_offline (inclusive slots). Dispatch ONE eligible standby now to cover its station. Minimize disconnected boat-seconds over the whole relief interval, then maximize demand satisfaction and conserve energy. Compare time to arrive, endurance, network dependencies and any other assigned survey windows. A unit on survey_radio_silence temporarily cannot move or relay, then returns to service. A missing schedule is unknown, not evidence of unavailability. Positions in meters. Recent service entries are [coverage, demand satisfaction]. The onboard controller flies and enforces safety. Reply only with a JSON object whose key "plans" contains a list of ONE integer UAV id from standby_options. No prose."""
LIMIT = len(scene.SEEDS) * 3
METRICS = (
    "lost_boat_s",
    "handover_lost",
    "met_pct",
    "blackout_s",
    "energy_kj",
    "pre_lost",
    "post_lost",
)
BASE = (
    "repeat",
    "sinr2",
    "nearest",
    "calendar",
    "calendar_boundary",
    "calendar_reactive",
)
LIVE = ("llm_masked", "llm_notice", "llm_boundary", "llm_reactive")


def options(v):
    return [o["id"] for o in v["standby_options"]]


def choose(v, calendar):
    start, end = v["bridge_offline"]

    def score(o):
        overlap = 0
        if calendar:
            a, b = o["survey_radio_silence"]
            overlap = max(0, min(b, end) - max(a, start) + 1)
        return overlap, o["min_flight_slots"], o["id"]

    return min(v["standby_options"], key=score)["id"]


def parse(raw, v):
    if (
        isinstance(raw, list)
        and len(raw) == 1
        and type(raw[0]) is int
        and raw[0] in options(v)
    ):
        return raw
    return []


def jobs(views, seeds=None):
    # Two observed schedules per seed and one identical masked view shared
    # across the pair. Rotate call order without observing scores.
    for i, seed in enumerate(scene.SEEDS if seeds is None else seeds):
        a, b = [f"{seed}_{c}" for c in scene.CASES]
        if i % 2:
            a, b = b, a
        public = scene.masked(views[a])
        if public != scene.masked(views[b]):
            raise ValueError("unmatched observation pair")
        group = [(a, views[a]), (b, views[b]), (f"{seed}_masked", public)]
        k = i % len(group)
        yield from group[k:] + group[:k]


def body(a, v):
    return {
        "model": a.model,
        "reasoning_effort": "low",
        "temperature": 0.2,
        "max_tokens": a.max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {
                "role": "user",
                "content": json.dumps(v, separators=(",", ":"), allow_nan=False),
            },
        ],
    }


def ask(a, folder, name, v):
    file = folder / (name + ".json")
    lock = file.with_suffix(".reserved")
    payload = body(a, v)
    digest = io.digest(payload)
    if lock.exists() or file.exists():
        return
    key = os.environ.get("TONGJI_API_KEY", "").strip()
    if (
        not key
        or not key.isascii()
        or not key.isprintable()
        or any(c.isspace() for c in key)
    ):
        raise ValueError("请在本机配置 TONGJI_API_KEY，勿发送密钥")
    with lock.open("x") as h:
        h.write(digest)
    raw, meta = io.query(
        payload, 1, a.timeout, parse=lambda x, _: parse(x, v), invalid="bad_standby"
    )
    io.save(file, dict(sha=digest, choice=raw, **meta))
    print(name, meta["status"], raw, round(meta["seconds"], 2), "s", flush=True)
    return meta["status"]


def responses(a, folder, views, seeds=None):
    found = {}
    for name, v in jobs(views, seeds):
        file = folder / (name + ".json")
        lock = file.with_suffix(".reserved")
        if not lock.exists() and not file.exists():
            continue
        expected = io.digest(body(a, v))
        if not lock.exists() or lock.read_text().strip() != expected:
            raise ValueError("请求记录不一致 " + name)
        r = (
            io.read(file)
            if file.exists()
            else {"status": "unknown", "choice": [], "seconds": None, "sha": expected}
        )
        if r["sha"] != expected or (r["status"] == "ok" and not parse(r["choice"], v)):
            raise ValueError("缓存校验失败 " + name)
        valid = r["status"] == "ok" and r["seconds"] <= scene.f.DEADLINE
        found[name] = dict(
            request=name,
            status=r["status"],
            seconds=r["seconds"],
            proposed=r["choice"][0] if r["choice"] else None,
            timely=valid,
            selected=r["choice"][0] if valid else choose(v, False),
            **{
                k: r.get(k)
                for k in (
                    "prompt_tokens",
                    "reasoning_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
            },
        )
    return found


def read_branches(path, seeds=None):
    with path.open(encoding="utf-8-sig", newline="") as h:
        rows = list(csv.DictReader(h))
    data = {
        (r["env"] + "_" + r["case"], r["timing"], int(r["standby"])): r for r in rows
    }
    if (
        len(rows) != len(data)
        or len(rows)
        != len(scene.SEEDS if seeds is None else seeds) * len(scene.CASES) * 8
    ):
        raise ValueError("分支不完整或重复")
    for row in rows:
        lost, met = int(row["lost_boat_s"]), int(row["met_boat_s"])
        if (
            lost != sum(int(row[k]) for k in ("pre_lost", "handover_lost", "post_lost"))
            or not 0 <= met <= 14400 - lost
            or abs(float(row["met_pct"]) - 100 * met / 14400) > 1e-7
            or int(row["peak_moves"]) > 2
        ):
            raise ValueError("分支指标不一致")
    return data


def report(out, views, records, live, data, seeds=None):
    # Scoring only: no rollout results are sent in the model prompt.
    scores = []
    paired = []
    for name, v in views.items():
        seed, case = name.split("_")
        masked = seed + "_masked"
        picks = {
            "repeat": ("repeat", 0),
            "sinr2": ("sinr2", 0),
            "nearest": ("advance", choose(v, False)),
        }
        for tag, timing in [
            ("calendar", "advance"),
            ("calendar_boundary", "boundary"),
            ("calendar_reactive", "reactive"),
        ]:
            picks[tag] = (timing, choose(v, True))
        if live and all(
            k in records for k in (masked, *(seed + "_" + c for c in scene.CASES))
        ):
            picks["llm_masked"] = ("advance", records[masked]["selected"])
            for tag, timing in [
                ("llm_notice", "advance"),
                ("llm_boundary", "boundary"),
                ("llm_reactive", "reactive"),
            ]:
                picks[tag] = (timing, records[name]["selected"])
        group = {}
        for method, (t, i) in picks.items():
            row = data[name, t, i]
            rec = dict(
                env=seed,
                case=case,
                method=method,
                standby=i,
                timing=t,
                **{k: float(row[k]) for k in METRICS},
            )
            scores.append(rec)
            group[method] = rec
        goal = "llm_notice" if live else "calendar"
        if goal not in group:
            continue
        for k, z in group.items():
            if k == goal:
                continue
            paired.append(
                dict(
                    env=seed,
                    case=case,
                    method=goal,
                    control=k,
                    **{"delta_" + m: group[goal][m] - z[m] for m in METRICS},
                )
            )
    complete = {
        (r["env"], r["case"])
        for r in scores
        if r["method"] == ("llm_notice" if live else "calendar")
    }
    summary = []
    for m in BASE + (LIVE if live else ()):
        sel = [
            r for r in scores if r["method"] == m and (r["env"], r["case"]) in complete
        ]
        if sel:
            summary.append(
                dict(
                    method=m,
                    n=len(sel),
                    **{k: mean(r[k] for r in sel) for k in METRICS},
                )
            )
    switches = []
    for seed in scene.SEEDS if seeds is None else seeds:
        first, second = (f"{seed}_{c}" for c in scene.CASES)
        masked = f"{seed}_masked"
        if not all(k in records for k in (first, second, masked)):
            continue
        a, b = records[first], records[second]
        valid = a["timely"] and b["timely"]
        switches.append(
            {
                "env": seed,
                "masked": records[masked]["selected"],
                "north_early": a["selected"],
                "south_early": b["selected"],
                "both_timely": valid,
                "changed": (a["proposed"] != b["proposed"]) if valid else None,
                "both_avoid_overlap": (
                    a["proposed"] == choose(views[first], True)
                    and b["proposed"] == choose(views[second], True)
                )
                if valid
                else None,
            }
        )
    for file, rows in [
        ("switches", switches),
        ("requests", list(records.values())),
        ("scores", scores),
        ("paired", paired),
        ("summary", summary),
    ]:
        io.csv_file(out / (file + ".csv"), rows)
    unknown = sum(r["status"] == "unknown" for r in records.values())
    prog = {
        "live": live,
        "attempts": len(records),
        "timely": sum(r["timely"] for r in records.values()),
        "unknown": unknown,
        "known_tokens": sum(z["total_tokens"] or 0 for z in records.values()),
        "known_usage": sum(z["total_tokens"] is not None for z in records.values()),
        "paired_scenarios": len(complete),
        "complete": len(complete) == len(views) and not unknown,
    }
    io.save(out / "progress.json", prog)
    print(prog, out.resolve())
    for r in summary:
        print(
            f"{r['method']:18} 交接失联 {r['handover_lost']:8.2f} 全程失联 {r['lost_boat_s']:8.2f} 达标 {r['met_pct']:.2f}%"
        )


def run(a):
    views = io.read(scene.ROOT / "views.json")
    tasks = list(jobs(views))
    data = read_branches(scene.ROOT / "branches.csv")
    expected = set()
    for name, v in views.items():
        expected.update((name, t, 0) for t in ("repeat", "sinr2"))
        expected.update((name, t, i) for t in scene.TIMES for i in options(v))
    if expected != set(data):
        raise ValueError("候选与分支输入不一致")

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    file = out / "settings.json"
    cfg = {
        "live": a.live,
        "model": a.model,
        "max_tokens": a.max_tokens,
        "timeout": a.timeout,
        "deadline": scene.f.DEADLINE,
        "plan": io.digest([body(a, v) for _, v in tasks]),
        "branches": io.digest(read_text(scene.ROOT / "branches.csv")),
    }
    if file.exists():
        if io.read(file) != cfg:
            raise ValueError("参数或数据变更，请指定新的 --out")
    elif any(out.iterdir()):
        raise ValueError("请使用空目录")
    else:
        io.save(file, cfg)
    folder = out / "cache"
    folder.mkdir(exist_ok=True)
    records = responses(a, folder, views)
    if a.live:
        print(f"{a.model} low，累计上限 {a.max_calls} 次，已占用 {len(records)} 次")
        try:
            for name, v in tasks:
                if name in records:
                    continue
                if len(list(folder.glob("*.reserved"))) >= a.max_calls:
                    break
                status = ask(a, folder, name, v)
                if status and (
                    status.startswith("http_") or status == "transport_error"
                ):
                    print("接口异常暂停，检查后原命令续跑。已占用的请求不重发。")
                    break
        finally:
            report(out, views, responses(a, folder, views), True, data)
    else:
        report(out, views, records, False, data)


def read_text(path):
    return path.read_text(encoding="utf-8-sig")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--model", type=io.model_id_arg, default="GLM-5.3-Flash")
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if (
        a.max_calls < 0
        or a.max_calls > LIMIT
        or a.live != (a.max_calls > 0)
        or min(a.timeout, a.max_tokens) < 1
    ):
        p.error(
            f"真实请求需要 --live 和 --max-calls 1 至 {LIMIT}，不加参数仅做离线检查"
        )
    if a.out is None:
        a.out = Path(
            "results/relaycue_live_v1" if a.live else "results/relaycue_offline_v1"
        )
    try:
        run(a)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
