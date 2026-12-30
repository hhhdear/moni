"""Matched online fleet study. Real requests require --live and an explicit directory budget."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch

import fleet_roles as f
import s11_budget as io

ROOT = Path(__file__).resolve().parent
RULES = (*f.BASES, *("rule_" + m for m in f.POLICIES))
LIVE = tuple("llm_" + m for m in f.POLICIES)
LIMIT = len(f.SCENARIOS) * (2 * f.CAP - 1)
TOTAL_KEYS = ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens")


class Pause(Exception):
    pass


def rule_answer(view):
    return {"status": "ok", "seconds": 0.0, "roles": f.rule(view)}


def stem(job):
    s, t, _ = job
    return f"{s}_{t}"


def path(root, job, method):
    return root / f"{stem(job)}_{method}.json"


def execute(root, job, method, callback):
    target = path(root, job, method)
    if target.exists():
        return
    torch.set_num_threads(1)
    seed, case, train = job
    mode = method.split("_")[-1] if method not in f.BASES else method
    result = f.episode(seed, case, f.actor(train), mode, callback)
    io.save(target, dict(env=seed, case=case, train=train, method=method, **result))


def offline(task):
    root, job, method = task
    execute(root, job, method, rule_answer)
    return stem(job), method


def make_body(view, a):
    return {
        "model": a.model,
        "reasoning_effort": a.effort,
        "temperature": 0.2,
        "max_tokens": a.max_tokens,
        "messages": [
            {"role": "system", "content": f.SYSTEM},
            {
                "role": "user",
                "content": json.dumps(view, separators=(",", ":"), allow_nan=False),
            },
        ],
    }


class Remote:
    def __init__(self, args):
        self.a = args
        self.root = args.out / "requests"
        self.root.mkdir(exist_ok=True)
        self.used = len(list(self.root.glob("*.reserved")))

    def ask(self, job, method, view):
        body = make_body(view, self.a)
        slot = view["slot"]
        arm = "common" if slot == f.FIRST else method
        name = f"{stem(job)}_{arm}_{slot}"
        file = self.root / (name + ".json")
        lock = file.with_suffix(".reserved")
        sha = io.digest(body)
        if file.exists():
            cached = io.read(file)
            if cached["sha"] != sha or not lock.exists():
                raise ValueError(f"缓存与当前状态不匹配 {name}，请使用新目录")
            result = cached["result"]
            if result["status"] == "ok" and not f.parse(result["roles"], view):
                raise ValueError("缓存角色无效")
            return result
        if lock.exists():
            if lock.read_text().strip() != sha:
                raise ValueError(f"无法核对占位请求 {name}")
            return {"status": "unknown", "roles": [], "seconds": None, "request": name}
        if self.used >= self.a.max_calls:
            raise Pause("已到目录累计上限。增加 --max-calls 可续跑。")
        key = os.getenv("TONGJI_API_KEY", "").strip()
        if (
            not key
            or not key.isascii()
            or not key.isprintable()
            or any(c.isspace() for c in key)
        ):
            raise ValueError("请在本机配置 TONGJI_API_KEY，勿发送密钥")
        with lock.open("x") as h:
            h.write(sha)
        self.used += 1
        print(f"[{self.used}/{self.a.max_calls}] {name}", flush=True)
        roles, meta = io.query(
            body,
            8,
            self.a.timeout,
            parse=lambda raw, _: f.parse(raw, view),
            invalid="bad_roles",
        )
        result = dict(**meta, roles=roles, request=name)
        io.save(file, {"sha": sha, "body": body, "result": result})
        print(
            meta["status"], round(meta["seconds"], 2), "s", "".join(roles), flush=True
        )
        if meta["status"].startswith("http_") or meta["status"] == "transport_error":
            raise Pause(
                "接口异常暂停，请检查网络或配置后用原命令继续；已记录的调用不重发。"
            )
        return result


def prefix(rec):
    return {k: rec[k] for k in ("env", "case", "train", "method")}


def metrics(rec):
    ev = rec["events"]
    live = rec["method"] in LIVE
    return dict(
        **prefix(rec),
        **rec["metrics"],
        decisions=len(ev),
        calls=len(ev) if live else 0,
        applied=sum(e["applied"] for e in ev),
        changes_after_initial=sum(e["changed"] for e in ev[1:]),
        not_applied=sum(not e["applied"] for e in ev),
        known_usage=sum("total_tokens" in e for e in ev),
        tokens=sum(e.get("total_tokens", 0) for e in ev),
        seconds=sum(e["seconds"] or 0 for e in ev),
        rescue_changes=sum(
            r["sinr2"] is not None and set(r["ids"]) != set(r["sinr2"])
            for r in rec["rescues"]
        ),
        guided_steps=rec["guided_steps"],
        dual_steps=rec["dual_steps"],
        role_steps=rec["role_steps"],
    )


def report(root, methods):
    requests = []
    for lock in sorted((root / "requests").glob("*.reserved")):
        actual = lock.with_suffix(".json")
        r = io.read(actual)["result"] if actual.exists() else {"status": "unknown"}
        requests.append(
            dict(
                request=lock.stem,
                status=r["status"],
                seconds=r.get("seconds"),
                roles="".join(r.get("roles", [])),
                **{k: r.get(k) for k in TOTAL_KEYS},
            )
        )
    all_rows, events, pairs, effects = [], [], [], []
    complete = []
    for job in f.SCENARIOS:
        records = {}
        for method in methods:
            file = path(root, job, method)
            if not file.exists():
                continue
            rec = io.read(file)
            if (rec["env"], rec["case"], rec["train"]) != job or rec[
                "method"
            ] != method:
                raise ValueError(file)
            records[method] = metrics(rec)
            all_rows.append(records[method])
            for e in rec["events"]:
                events.append(
                    dict(
                        **prefix(rec),
                        slot=e["slot"],
                        cause=e["cause"],
                        status=e["status"],
                        request=e.get("request"),
                        seconds=e["seconds"],
                        roles="".join(e["roles"]),
                        applied=e["applied"],
                        changed=e["changed"],
                        total_tokens=e.get("total_tokens"),
                    )
                )
        if len(records) == len(methods):
            complete.append(records)
            for m in LIVE:
                if m not in records:
                    continue
                controls = ["rule_" + m.split("_")[1], "sinr2", "repeat"]
                if m != "llm_once":
                    controls.append("llm_once")
                for control in controls:
                    effects.append(
                        dict(
                            **prefix(records[m]),
                            control=control,
                            **{
                                "delta_" + k: records[m][k] - records[control][k]
                                for k in (
                                    "lost_boat_s",
                                    "met_pct",
                                    "blackout_s",
                                    "energy_kj",
                                    "decisions",
                                    "calls",
                                )
                            },
                        )
                    )
            for family in ("rule", "llm") if "llm_event" in methods else ("rule",):
                a, b = (records[family + "_" + k] for k in ("periodic", "event"))
                pairs.append(
                    dict(
                        env=job[0],
                        case=job[1],
                        family=family,
                        **{
                            "event_minus_periodic_" + k: b[k] - a[k]
                            for k in (
                                "lost_boat_s",
                                "met_pct",
                                "energy_kj",
                                "decisions",
                                "calls",
                                "tokens",
                                "seconds",
                            )
                        },
                    )
                )
    summary = []
    if complete:
        for method in methods:
            rows = [r[method] for r in complete]
            summary.append(
                dict(
                    method=method,
                    n=len(rows),
                    **{
                        k: mean(x[k] for x in rows)
                        for k in (
                            "met_pct",
                            "lost_boat_s",
                            "blackout_s",
                            "energy_kj",
                            "rescue_changes",
                            "dual_steps",
                            "guided_steps",
                            "role_steps",
                        )
                    },
                    **{
                        k: sum(x[k] for x in rows)
                        for k in (
                            "decisions",
                            "applied",
                            "changes_after_initial",
                            "not_applied",
                            "calls",
                            "known_usage",
                            "tokens",
                            "seconds",
                        )
                    },
                )
            )
    for filename, rows in [
        ("requests", requests),
        ("episodes", all_rows),
        ("updates", events),
        ("paired", pairs),
        ("effects", effects),
        ("summary", summary),
    ]:
        io.csv_file(root / (filename + ".csv"), rows)
    unknown = sum(r["status"] == "unknown" for r in requests)
    progress = {
        "completed_episodes": len(all_rows),
        "total_episodes": len(methods) * len(f.SCENARIOS),
        "paired": len(complete),
        "complete": len(complete) == len(f.SCENARIOS) and not unknown,
        "unique_attempts": len(requests),
        "unknown": unknown,
        "unique_ok": sum(r["status"] == "ok" for r in requests),
        "known_tokens": sum(r["total_tokens"] or 0 for r in requests),
        "known_usage": sum(r["total_tokens"] is not None for r in requests),
    }
    io.save(root / "progress.json", progress)
    print(progress, root.resolve())
    for x in summary:
        print(
            f"{x['method']:15} 失联 {x['lost_boat_s']:.2f} 艇秒  达标 {x['met_pct']:.2f}%  决策 {x['decisions']}  生效 {x['applied']}"
        )


def run(a):
    torch.set_num_threads(1)
    root = a.out
    settings = root / "settings.json"
    if a.report:
        saved = io.read(settings)
        report(root, RULES + LIVE if saved["live"] else RULES)
        return
    cfg = {
        "live": a.live,
        "model": a.model,
        "effort": a.effort,
        "max_tokens": a.max_tokens,
        "timeout": a.timeout,
        "schedule": io.digest(f.SCENARIOS),
        "deadline": f.DEADLINE,
        "period": f.PERIOD,
        "cap": f.CAP,
        "torch": str(torch.__version__),
        "numpy": f.np.__version__,
        "inputs": {
            p.name: f.sim.sha(p)
            for p in [
                f.ACTORS,
                ROOT / "maritime.json",
                ROOT / "fleet_roles.py",
                Path(__file__),
                ROOT / "topology_check.py",
                ROOT / "full_baselines.py",
                ROOT / "s11_expand.py",
                *sorted((ROOT / "relay").glob("*.py")),
            ]
        },
    }
    root.mkdir(parents=True, exist_ok=True)
    if settings.exists():
        if io.read(settings) != cfg:
            raise ValueError("目录配置、环境或源码已变更，请换 --out")
    elif any(root.iterdir()):
        raise ValueError("请使用空目录")
    else:
        io.save(settings, cfg)
    methods = RULES + LIVE if a.live else RULES
    try:
        tasks = [
            (root, j, m)
            for j in f.SCENARIOS
            for m in RULES
            if not path(root, j, m).exists()
        ]
        if tasks:
            with ProcessPoolExecutor(a.workers) as pool:
                for i, tag in enumerate(pool.map(offline, tasks), 1):
                    print(f"本地对照 {i}/{len(tasks)}", *tag, flush=True)
        if a.live:
            provider = Remote(a)
            for i, job in enumerate(f.SCENARIOS):
                order = [LIVE[0], *(LIVE[1:] if i % 2 == 0 else reversed(LIVE[1:]))]
                for method in order:
                    execute(
                        root,
                        job,
                        method,
                        lambda view, j=job, m=method: provider.ask(j, m, view),
                    )
                report(root, methods)
    except Pause as exc:
        print(exc)
    finally:
        report(root, methods)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--live", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--max-calls", type=int, default=0)
    p.add_argument("--effort", choices=("low", "high", "max"), default="low")
    p.add_argument("--model", type=io.model_id_arg, default="GLM-5.3-Flash")
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if a.out is None:
        a.out = Path("results/fleet_live_v1" if a.live else "results/fleet_rules_v1")
    if (
        min(a.max_tokens, a.timeout, a.workers) <= 0
        or a.max_calls < 0
        or a.live != (a.max_calls > 0)
        or (a.live and a.report)
    ):
        p.error("真实调用需 --live 和正数 --max-calls。--report 只用于离线汇总")
    if a.live:
        print(
            a.model,
            a.effort,
            "累计调用上限",
            min(a.max_calls, LIMIT),
            "次，不自动重试",
            flush=True,
        )
    try:
        run(a)
    except (OSError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
