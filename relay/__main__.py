"""CLI: python -m relay --help"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .experiment import episode, metrics
from .learning import IPPO, Selector
from .online import ONLINE, validate
from .provider import Provider
from .scenarios import NAMES, Trace, config
from .world import World

LOW = ("ippo", "mrlmn", "energy")
METHODS = ("hover", "greedy", *LOW, *ONLINE)


def convert(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(type(x).__name__)


def dump(data):
    return json.dumps(data, default=convert, allow_nan=False, ensure_ascii=False)


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: dump(v) if isinstance(v, (list, dict, np.ndarray)) else v
                    for k, v in row.items()
                }
            )


def append(path, items):
    with path.open("a", encoding="utf8") as f:
        for item in items:
            f.write(dump(item) + "\n")


def output(args, c):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("输出目录非空，请为本次运行指定新的 --out")
    (out / "settings.json").write_text(
        dump(
            {
                "config": c,
                "args": vars(args),
                "torch": str(torch.__version__),
                "numpy": np.__version__,
                "python": sys.version,
            }
        ),
        encoding="utf8",
    )
    return out


def scenario(args, c, name, seed):
    trace = Trace(c, name, seed, args.randomize, args.trace)
    if args.outage:
        a, b = args.outage
        if not (1 <= a <= b <= c["slots"]):
            raise ValueError("--outage 使用从 1 开始的闭区间")
        trace.outage[a - 1 : b] = True
    return trace


def static(c):
    for wave in (0.2, 0.6):
        tr = Trace(c, "S0", 0)
        tr.wave[:] = wave
        w = World(c, tr)
        print(
            dump(
                {
                    "wave": wave,
                    "snr_db": (10 * np.log10(w.net.ship.max(1))).round(3),
                    "hops": w.net.hops,
                    "coverage": w.net.coverage,
                    "removed_coverage": w.net.removed,
                    "impact": w.net.impact,
                }
            )
        )


def load_model(path, model, expected):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["kind"] != expected:
        raise ValueError(f"需要 {expected} 检查点")
    model.load_state_dict(data["state"])
    return data["origin"]


def train(args, c, provider):
    if args.kind != "ippo" and provider.mode == "none":
        raise ValueError("教师或高层训练必须显式指定 --provider")
    out = output(args, c)
    high = args.kind == "selector"
    world = World(c, scenario(args, c, args.scenarios[0], args.seed))
    low = IPPO(world, "energy" if high else args.kind)
    origin = {
        "seed": args.seed,
        "backend": provider.mode,
        "model": provider.model,
        "fused": args.fused,
    }
    if args.fused and args.kind != "energy":
        raise ValueError("--fused 仅供 energy 训练")
    if high:
        if not args.low:
            raise ValueError("训练选择器需要 --low energy.pt")
        origin["low"] = load_model(args.low, low, "energy")
        origin["low_sha"] = sha(args.low)
    selector = Selector(c) if high else None
    learner = selector or low
    log = []
    sum_valid = 0
    for i in range(args.episodes):
        name = args.scenarios[i % len(args.scenarios)]
        trace = scenario(args, c, name, args.seed + i)
        rows, events = episode(
            c,
            trace,
            "online" if high else args.kind,
            low,
            selector,
            provider,
            not high,
            args.measured,
            args.fused,
        )
        append(out / "events.jsonl", ({"episode": i + 1, **event} for event in events))
        sum_valid += sum(e.get("valid", 0) for e in events)
        report = dict(episode=i + 1, scenario=name, seed=args.seed + i, **metrics(rows, events, c))
        update = high or (i + 1) % c["learning"]["rollouts"] == 0 or i + 1 == args.episodes
        if not high and update:
            report.update(low.update(i / max(1, args.episodes - 1)))
        if high:
            report["total_decisions"] = selector.decisions
        log.append(report)
        append(out / "training.jsonl", [report])
        if update and (i + 1 == args.episodes or (i + 1) % 100 == 0):
            write_csv(out / "training.csv", log)
            origin.update(
                episodes=i + 1,
                teacher_valid=sum_valid,
                updates=selector.decisions if high else None,
            )
            if (high and not selector.decisions) or (
                not high and args.kind != "ippo" and not sum_valid
            ):
                if i + 1 == args.episodes:
                    raise ValueError("无有效候选，检查 events.jsonl，未生成本次检查点")
                continue
            file = out / (args.kind + ".pt")
            torch.save(
                {"kind": args.kind, "state": learner.state_dict(), "origin": origin},
                file.with_suffix(".tmp"),
            )
            file.with_suffix(".tmp").replace(file)
        if update:
            print(
                f"{args.kind} {i + 1}/{args.episodes} P2={report['objective']:.4f} API={provider.used}",
                flush=True,
            )


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest() if file else None


def run(args, c, provider):
    if any(m in ONLINE for m in args.methods) and (provider.mode == "none" or not args.selector):
        raise ValueError("在线组需要 --provider 和 --selector")
    if set(args.methods) & (set(LOW) | set(ONLINE)) and not args.models:
        raise ValueError("学习组需要 --models 检查点目录")
    if args.trace and (args.repeats != 1 or len(args.scenarios) != 1):
        raise ValueError("外部轨迹每次只评估一个场景和一条输入")
    out = output(args, c)
    result = []
    for name in args.scenarios:
        for seed in range(args.seed, args.seed + args.repeats):
            trace = scenario(args, c, name, seed)
            trace_id = hashlib.sha256(
                b"".join(
                    a.tobytes()
                    for a in (trace.boats, trace.wave, trace.failed, trace.energy, trace.outage)
                )
            ).hexdigest()
            for method in args.methods:
                low = selector = None
                low_id = origin = high_origin = None
                if method in LOW or method in ONLINE:
                    kind = "energy" if method in ONLINE else method
                    low = IPPO(World(c, trace), kind)
                    file = args.models / (kind + ".pt")
                    if not file.exists():
                        file = args.models / kind / (kind + ".pt")
                    low_id = sha(file)
                    origin = load_model(file, low, kind)
                if method in ONLINE:
                    selector = Selector(c)
                    high_origin = load_model(args.selector, selector, "selector")
                    if high_origin["low_sha"] != low_id:
                        raise ValueError("选择器训练时的低层检查点不一致")
                torch.manual_seed(seed)
                if selector:
                    selector.rng.manual_seed(seed)
                rows, events = episode(
                    c, trace, method, low, selector, provider, False, args.measured
                )
                path = out / name / str(seed) / method
                path.mkdir(parents=True)
                write_csv(path / "slots.csv", rows)
                append(path / "events.jsonl", events)
                s = dict(
                    scenario=name,
                    seed=seed,
                    method=method,
                    source=trace.source,
                    trace=trace_id,
                    backend=provider.mode if selector else "none",
                    model=provider.model if selector else None,
                    train_seed=origin["seed"] if origin else None,
                    low_sha=low_id,
                    teacher=origin["backend"] if origin else None,
                    teacher_model=origin["model"] if origin else None,
                    battery_trigger=args.battery_trigger,
                    selector_sha=sha(args.selector) if selector else None,
                    selector_backend=high_origin["backend"] if selector else None,
                    **metrics(rows, events, c),
                )
                result.append(s)
                print(
                    f"{name} seed={seed} {method} P2={s['objective']:.4f} loss={s['loss_boat_seconds']} boat-s",
                    flush=True,
                )
                write_csv(out / "summary.csv", result)


def parser():
    root = argparse.ArgumentParser(description="远海多跳网络实验，默认不访问任何模型服务")
    commands = root.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="仅发送一条真实 S0 部署请求")
    probe.add_argument("--model", required=True)
    probe.add_argument("--max-calls", type=int, choices=[1], required=True)
    for command in ("static", "train", "run"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", type=Path)
        if command == "static":
            continue
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--scenarios", nargs="+", choices=NAMES, default=["S6"])
        sub.add_argument("--seed", type=int, required=True)
        sub.add_argument("--randomize", action="store_true")
        sub.add_argument("--trace", type=Path, help="外部 JSON 轨迹")
        sub.add_argument("--outage", nargs=2, type=int, metavar=("START", "END"))
        sub.add_argument("--provider", choices=("none", "rule", "tongji", "replay"), default="none")
        sub.add_argument("--model")
        sub.add_argument("--replay", type=Path)
        sub.add_argument("--max-calls", type=int, default=0, help="整个进程的真实请求硬上限")
        sub.add_argument("--measured", action="store_true", help="在线组按实测接口耗时排队")
        if command == "train":
            sub.add_argument("kind", choices=(*LOW, "selector"))
            sub.add_argument("--episodes", type=int, required=True)
            sub.add_argument("--low", type=Path)
            sub.add_argument(
                "--fused", action="store_true", help="在能量感知训练阶段使用教师混合行为策略"
            )
        else:
            sub.add_argument("--methods", nargs="+", choices=METHODS, required=True)
            sub.add_argument(
                "--battery-trigger",
                action="store_true",
                help="消融：只对触发器用电量紧迫度替代节点失效风险",
            )
            sub.add_argument("--repeats", type=int, default=1)
            sub.add_argument("--models", type=Path)
            sub.add_argument("--selector", type=Path)
    return root


def main():
    args = parser().parse_args()
    if args.command == "probe":
        c = config()
        w = World(c, Trace(c, "S0", 0))
        response, meta = Provider("tongji", args.model, args.max_calls).query(w, [])
        print(
            dump(
                {
                    "status": meta["status"],
                    "tokens": meta["tokens"],
                    "proposals": len(response),
                    "valid": len(validate(w, response)),
                }
            )
        )
        if meta["status"] != "ok":
            raise SystemExit(1)
        return
    c = config(args.config)
    if args.command == "static":
        return static(c)
    if getattr(args, "battery_trigger", False):
        c["planner"]["trigger_battery_only"] = True
    if args.measured and args.provider != "tongji":
        raise ValueError("--measured 只用于真实同济接口")
    if getattr(args, "repeats", 1) < 1 or getattr(args, "episodes", 1) < 1:
        raise ValueError("回合数应为正整数")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    provider = Provider(args.provider, args.model, args.max_calls, args.replay)
    if args.command == "train":
        train(args, c, provider)
    else:
        run(args, c, provider)


if __name__ == "__main__":
    main()
