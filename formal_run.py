"""Frozen formal study. Defaults to zero requests. See FORMAL.md."""

import argparse
import csv
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import formal_inputs as plan
import relaycue_pilot as cue

c = plan.c
u, f, io = c.u, c.f, c.io
JOBS = c.jobs(plan.FLEET)
T7_LIMIT = len(plan.T7) * 3
LIMIT = T7_LIMIT + len(JOBS) * (2 * f.CAP - 1)
OUT = Path("results/formal_v1")


@contextmanager
def exclusive(out):
    # OS releases the lock after crashes, including Ctrl+C.
    with (out / ".running").open("a+b") as h:
        if os.name == "nt":
            import msvcrt

            h.seek(0)
            msvcrt.locking(h.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def table(file, rows):
    if not rows:
        return
    tmp = file.with_suffix(".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def manifest(a, views):
    names = [
        "formal_run",
        "formal_inputs",
        "fleet_roles",
        "fleet_update",
        "fleet_controls",
        "relief_scene",
        "relaycue_pilot",
        "s11_effort_pilot",
        "s11_llm_paths",
        "s11_budget",
        "s11_mission",
        "s11_expand",
        "topology_check",
        "full_baselines",
        "study_eval",
    ]
    files = [u.ROOT / (x + ".py") for x in names] + [
        f.ACTORS,
        u.ROOT / "maritime.json",
        *sorted((u.ROOT / "relay").glob("*.py")),
    ]
    return {
        "model": a.model,
        "effort": a.effort,
        "max_tokens": a.max_tokens,
        "timeout": a.timeout,
        "t7": list(plan.T7),
        "jobs": [list(j) for j in JOBS],
        "views": io.digest(views),
        "numpy": f.np.__version__,
        "torch": str(u.torch.__version__),
        "files": {str(p.relative_to(u.ROOT).as_posix()): f.sim.sha(p) for p in files},
    }


def collect(a, views):
    out = a.out
    fleet = out / "fleet"
    records = cue.responses(a, out / "t7/cache", views, plan.T7)
    t7 = list(records.values())
    requests = []
    for p in sorted((fleet / "requests").glob("*.reserved")):
        file = p.with_suffix(".json")
        if file.exists():
            rec = io.read(file)
            if rec["sha"] != p.read_text().strip() or rec["sha"] != io.digest(
                rec["body"]
            ):
                raise ValueError("请求校验不一致 " + p.stem)
            r = rec["result"]
        else:
            r = {"status": "unknown"}
        requests.append(
            {
                "request": p.stem,
                "status": r["status"],
                "seconds": r.get("seconds"),
                "timely": r["status"] == "ok" and r["seconds"] <= f.DEADLINE,
                **{k: r.get(k) for k in u.TOTAL_KEYS},
            }
        )
    episodes, updates = [], []
    for j in JOBS:
        for m in u.LIVE:
            path = u.path(fleet, j, m)
            if not path.exists():
                continue
            rec = io.read(path)
            if u.prefix(rec) != {"env": j[0], "case": j[1], "train": j[2], "method": m}:
                raise ValueError(str(path))
            episodes.append(u.metrics(rec))
            for e in rec["events"]:
                updates.append(
                    {
                        **u.prefix(rec),
                        **{
                            k: e[k]
                            for k in (
                                "slot",
                                "cause",
                                "request",
                                "status",
                                "seconds",
                                "applied",
                                "changed",
                            )
                        },
                        "roles": "".join(e["roles"]),
                    }
                )
    used = {x["request"] for x in updates}
    saved = {x["request"] for x in requests}
    if not used <= saved:
        raise ValueError("缺少请求缓存")
    all_calls = t7 + requests
    unknown = sum(r["status"] == "unknown" for r in all_calls)
    complete = (
        len(t7) == T7_LIMIT
        and len(episodes) == len(JOBS) * len(u.LIVE)
        and not unknown
        and used == saved
    )
    progress = {
        "complete": complete,
        "attempts": len(all_calls),
        "unknown": unknown,
        "t7_attempts": len(t7),
        "t7_timely": sum(r["timely"] for r in t7),
        "fleet_attempts": len(requests),
        "fleet_timely": sum(r["timely"] for r in requests),
        "fleet_live_episodes": len(episodes),
        "expected_live": len(JOBS) * len(u.LIVE),
        "known_tokens": sum(r["total_tokens"] or 0 for r in all_calls),
    }
    for name, rows in [
        ("notices", t7),
        ("requests", requests),
        ("online", episodes),
        ("updates", updates),
    ]:
        table(out / (name + ".csv"), rows)
    io.save(out / "progress.json", progress)
    print(progress, flush=True)
    return complete


def live(a, views):
    out = a.out
    cache = out / "t7/cache"
    fleet = out / "fleet"
    cache.mkdir(parents=True, exist_ok=True)
    fleet.mkdir(exist_ok=True)
    prior = cue.responses(a, cache, views, plan.T7)
    used = len(list((fleet / "requests").glob("*.reserved"))) + len(prior)
    if used > a.max_calls:
        raise u.Pause("当前累计用量已经高于指定上限")
    for name, v in cue.jobs(views, plan.T7):
        if name in prior:
            continue
        if used >= a.max_calls:
            return
        used += 1
        print(f"T7 [{used}/{a.max_calls}]", flush=True)
        status = cue.ask(a, cache, name, v)
        if status and (status.startswith("http_") or status == "transport_error"):
            raise u.Pause("接口异常，检查后续跑")
    if a.max_calls == T7_LIMIT:
        return
    if not any(r["timely"] for r in cue.responses(a, cache, views, plan.T7).values()):
        raise u.Pause("T7 没有按时有效的回复，请先检查服务")
    provider = u.Remote(
        SimpleNamespace(
            **{**vars(a), "out": fleet, "max_calls": a.max_calls - T7_LIMIT}
        )
    )
    for i, j in enumerate(JOBS):
        order = [
            u.LIVE[0],
            *(u.LIVE[1:] if (i // 2 + i) % 2 == 0 else reversed(u.LIVE[1:])),
        ]
        for m in order:
            if u.path(fleet, j, m).exists():
                continue
            print(f"轨迹组 {i + 1}/{len(JOBS)}", j, m, flush=True)
            u.execute(fleet, j, m, lambda v, j=j, m=m: provider.ask(j, m, v))
        if i % 2:
            collect(a, views)


def run(a):
    views = io.read(plan.ROOT / "views.json")
    if set(views) != {f"{s}_{case}" for s in plan.T7 for case in plan.scene.CASES}:
        raise ValueError("T7 观测不完整")
    if len(list(cue.jobs(views, plan.T7))) != T7_LIMIT:
        raise ValueError("T7 计划不匹配")
    print("T7", T7_LIMIT, "次，机群最多", LIMIT - T7_LIMIT, "次。累计上限", a.max_calls)
    if not a.live and not a.report:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    with exclusive(a.out):
        settings = a.out / "settings.json"
        cfg = manifest(a, views)
        if settings.exists():
            if cfg != io.read(settings):
                raise ValueError("代码、输入或环境已变化，禁止混跑")
        elif a.report or any(p.name != ".running" for p in a.out.iterdir()):
            raise ValueError("缺少原始配置")
        else:
            io.save(settings, cfg)
        try:
            if a.live:
                live(a, views)
        finally:
            done = collect(a, views)
        if done:
            if all(
                (plan.ROOT / x).exists()
                for x in ("branches.csv", "controls.json", "learned.json")
            ):
                from formal_analysis import analyze

                analyze(a.out)
            else:
                print(
                    "在线采集完成。离线对照发布后可用 python formal_analysis.py 合并。"
                )
        elif a.max_calls == LIMIT:
            raise u.Pause("记录不完整，请检查 progress.json。未知请求不会自动重发。")
        else:
            print("尚未全部完成，保留目录续跑。")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--live", action="store_true")
    g.add_argument("--report", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--max-calls", type=int, default=0)
    p.set_defaults(model="GLM-5.3-Flash", effort="low", max_tokens=4096, timeout=120)
    a = p.parse_args(argv)
    if not 0 <= a.max_calls <= LIMIT or a.live != (a.max_calls > 0):
        p.error(f"真实请求需 --live --max-calls 1 到 {LIMIT}")
    try:
        run(a)
    except PermissionError:
        p.error("关闭占用结果文件的程序，确保仅一个进程运行后续跑。")
    except (ValueError, OSError, u.Pause) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
