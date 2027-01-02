"""T7 notice diagnostic followed by independent, paired T5/T6 fleet runs."""

import argparse
import os
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import fleet_controls as c
import relaycue_pilot as cue

u, f, io = c.u, c.f, c.io
JOBS = c.jobs(c.PILOT)
METHODS = c.CONTROLS + u.LIVE
LIMIT = cue.LIMIT + len(JOBS) * (2 * f.CAP - 1)
KEYS = (
    "lost_boat_s",
    "met_pct",
    "blackout_s",
    "energy_kj",
    "calls",
    "tokens",
    "seconds",
    "applied",
)
CONTROLS = tuple(m for m in METHODS if m != "llm_event")


def index(rows):
    expected = {(*j, m) for j in JOBS for m in c.CONTROLS}
    result = {(r["env"], r["case"], r["train"], r["method"]): r for r in rows}
    if set(result) != expected or len(rows) != len(expected):
        raise ValueError("离线对照缺失、重复或种子不匹配")
    return result


def paired(rows):
    """All comparisons are event minus control, weighting seed pairs equally."""
    diffs = []
    stats = []
    for m in CONTROLS:
        per_seed = []
        for s in c.PILOT:
            block = [j for j in JOBS if j[0] == s]
            for j in block:
                a, b = rows[(*j, "llm_event")], rows[(*j, m)]
                diffs.append(
                    dict(
                        env=s,
                        case=j[1],
                        train=j[2],
                        control=m,
                        **{"delta_" + k: a[k] - b[k] for k in KEYS},
                    )
                )
            per_seed.append(mean(r["delta_lost_boat_s"] for r in diffs[-len(block) :]))
        leave = [mean(per_seed[:i] + per_seed[i + 1 :]) for i in range(len(per_seed))]
        stats.append(
            {
                "control": m,
                "seeds": len(per_seed),
                "delta_lost_boat_s": mean(per_seed),
                "wins": sum(x < 0 for x in per_seed),
                "ties": per_seed.count(0),
                "losses": sum(x > 0 for x in per_seed),
                "leave_one_out_min": min(leave),
                "leave_one_out_max": max(leave),
                "delta_met_pct": mean(
                    r["delta_met_pct"] for r in diffs if r["control"] == m
                ),
            }
        )
    return diffs, stats


def report(root, controls):
    data = index(controls)
    updates = []
    for j in JOBS:
        for m in u.LIVE:
            path = u.path(root, j, m)
            if not path.exists():
                continue
            rec = io.read(path)
            if u.prefix(rec) != {"env": j[0], "case": j[1], "train": j[2], "method": m}:
                raise ValueError(str(path))
            data[(*j, m)] = u.metrics(rec)
            for e in rec["events"]:
                updates.append(
                    dict(
                        **u.prefix(rec),
                        slot=e["slot"],
                        cause=e["cause"],
                        request=e["request"],
                        status=e["status"],
                        seconds=e["seconds"],
                        roles="".join(e["roles"]),
                        applied=e["applied"],
                        changed=e["changed"],
                    )
                )
    requests = []
    for p in sorted((root / "requests").glob("*.reserved")):
        cache = p.with_suffix(".json")
        r = io.read(cache)["result"] if cache.exists() else {"status": "unknown"}
        requests.append(
            dict(
                request=p.stem,
                status=r["status"],
                seconds=r.get("seconds"),
                **{k: r.get(k) for k in u.TOTAL_KEYS},
            )
        )
    names = {r["request"] for r in requests}
    if any(r["request"] not in names for r in updates):
        raise ValueError("请求缓存不完整，不能核对用量")
    unknown = sum(r["status"] == "unknown" for r in requests)
    done = len(data) == len(JOBS) * len(METHODS)
    progress = {
        "episodes": len(data),
        "expected": len(JOBS) * len(METHODS),
        "unique_attempts": len(requests),
        "unknown": unknown,
        "ok": sum(r["status"] == "ok" for r in requests),
        "timely": sum(
            r["status"] == "ok" and r["seconds"] <= f.DEADLINE for r in requests
        ),
        "known_tokens": sum(r["total_tokens"] or 0 for r in requests),
        "complete": done and not unknown,
    }
    for file, rows in [
        ("episodes", list(data.values())),
        ("updates", updates),
        ("requests", requests),
    ]:
        io.csv_file(root / (file + ".csv"), rows)
    if done:
        diffs, stats = paired(data)
        summary = []
        for case in ("all", "T5", "T6"):
            for m in METHODS:
                sub = [data[(*j, m)] for j in JOBS if case in ("all", j[1])]
                summary.append(
                    dict(
                        case=case,
                        method=m,
                        n=len(sub),
                        **{k: mean(r[k] for r in sub) for k in KEYS},
                    )
                )
        for file, rows in [
            ("paired", diffs),
            ("sensitivity", stats),
            ("summary", summary),
        ]:
            io.csv_file(root / (file + ".csv"), rows)
        for r in stats:
            print(
                r["control"],
                "事件组减对照，失联艇秒",
                round(r["delta_lost_boat_s"], 2),
                "按种子胜/平/负",
                r["wins"],
                r["ties"],
                r["losses"],
            )
    io.save(root / "progress.json", progress)
    print(progress, flush=True)
    return progress


def run(a):
    controls = io.read(c.TABLE)
    index(controls)
    print(f"T7 最多 {cue.LIMIT} 次，T5/T6 最多 {LIMIT - cue.LIMIT} 次，合计 {LIMIT} 次")
    if not a.live and not a.report:
        cue.run(SimpleNamespace(**{**vars(a), "out": a.out / "offline_check"}))
        return
    root = a.out / "fleet"
    notice = a.out / "t7"
    if a.report:
        cue.report(
            notice,
            io.read(cue.scene.ROOT / "views.json"),
            cue.responses(a, notice / "cache", io.read(cue.scene.ROOT / "views.json")),
            True,
            cue.read_branches(cue.scene.ROOT / "branches.csv"),
        )
        return report(root, controls)
    if not os.getenv("TONGJI_API_KEY", "").strip():
        raise ValueError("本机未配置 TONGJI_API_KEY")
    root.mkdir(parents=True, exist_ok=True)
    settings = root / "settings.json"
    sources = [
        Path(__file__),
        Path(f.__file__),
        Path(u.__file__),
        Path(c.__file__),
        f.ACTORS,
        *[
            u.ROOT / name
            for name in (
                "maritime.json",
                "topology_check.py",
                "full_baselines.py",
                "study_eval.py",
                "s11_expand.py",
                "s11_budget.py",
                "s11_llm_paths.py",
            )
        ],
        *sorted((u.ROOT / "relay").glob("*.py")),
    ]
    cfg = {
        "model": a.model,
        "effort": a.effort,
        "max_tokens": a.max_tokens,
        "timeout": a.timeout,
        "inputs": {p.name: f.sim.sha(p) for p in sources},
        "controls": io.digest(controls),
        "torch": str(u.torch.__version__),
        "numpy": f.np.__version__,
    }
    if settings.exists():
        if io.read(settings) != cfg:
            raise ValueError("配置或代码变化，不能混用目录")
    elif any(root.iterdir()):
        raise ValueError("缺少配置文件，请检查结果目录")
    else:
        io.save(settings, cfg)
    used = len(list((root / "requests").glob("*.reserved")))
    budget = min(cue.LIMIT, a.max_calls - used)
    if budget < 1:
        raise u.Pause("已达到累计上限")
    cue.run(SimpleNamespace(**{**vars(a), "out": notice, "max_calls": budget}))
    prog = io.read(notice / "progress.json")
    if prog["attempts"] != cue.LIMIT:
        raise u.Pause("T7 暂停，请检查网络或累计预算")
    if not prog["timely"]:
        raise u.Pause("T7 没有按时有效的回复，请先检查服务")
    if a.max_calls == cue.LIMIT:
        print("T7 已占用 9 次。保持相同目录，增加上限可继续 T5/T6。")
        return
    provider = u.Remote(
        SimpleNamespace(
            **{**vars(a), "out": root, "max_calls": a.max_calls - prog["attempts"]}
        )
    )
    try:
        for i, j in enumerate(JOBS):
            order = [
                u.LIVE[0],
                *(u.LIVE[1:] if (i // 2 + i) % 2 == 0 else reversed(u.LIVE[1:])),
            ]
            for m in order:
                print(j, m, flush=True)
                u.execute(root, j, m, lambda v, j=j, m=m: provider.ask(j, m, v))
    finally:
        status = report(root, controls)
    if not (status["complete"] and prog["complete"]):
        raise u.Pause("存在未核实请求，保留全部记录，不自动重发")
    print(
        "两项已跑完，实际占用次数",
        prog["attempts"] + status["unique_attempts"],
        a.out.resolve(),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--report", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/role_replication_v1"))
    p.set_defaults(model="GLM-5.3-Flash", effort="low", max_tokens=4096, timeout=120)
    a = p.parse_args(argv)
    if not 0 <= a.max_calls <= LIMIT or a.live != (a.max_calls > 0):
        p.error(f"真实调用需 --live --max-calls 1 至 {LIMIT}")
    try:
        run(a)
    except (ValueError, OSError, u.Pause) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
