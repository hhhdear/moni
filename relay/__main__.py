"""CLI: python -m relay --help"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .cfppo import CounterfactualPPO
from .experiment import episode, metrics
from .learning import IPPO, Selector
from .online import ONLINE, validate
from .progress import Progress
from .provider import Provider, model_id_arg
from .qos import CF_EXECUTORS, QOS_POLICIES, qos_planning
from .scenarios import NAMES, Trace, config
from .world import World

AUTONOMOUS = ("ippo", *QOS_POLICIES)
LOW = (*AUTONOMOUS, "mrlmn", "energy")
METHODS = ("hover", "greedy", "qos_greedy", "uniform", *LOW, *ONLINE)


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
    settings_path = out / "settings.json"
    if any(out.iterdir()):
        if not getattr(args, "resume", False):
            raise ValueError("输出目录非空，请为本次运行指定新的 --out，或加 --resume 续跑")
        if not settings_path.exists():
            raise ValueError("无法续跑：输出目录缺少 settings.json")
        old = json.loads(settings_path.read_text(encoding="utf8"))
        saved_args = old.get("args", {})
        ignore = {"resume", "progress"}
        current_args = json.loads(dump(vars(args)))
        current_args = {k: v for k, v in current_args.items() if k not in ignore}
        saved_args = {k: v for k, v in saved_args.items() if k not in ignore}
        path_keys = ("config", "out", "trace", "replay", "models", "selector", "low")
        for key in path_keys:
            for value in (saved_args, current_args):
                if value.get(key) is not None:
                    value[key] = str(Path(value[key]).resolve())
        if old.get("config") != c or saved_args != current_args:
            raise ValueError(
                "无法续跑：当前配置或命令行参数与 settings.json 不一致，"
                "请使用与上次完全相同的参数并加 --resume"
            )
        return out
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


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def truncate_jsonl(path, max_episode):
    if not path.exists():
        return
    keep = []
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if "episode" not in item or int(item["episode"]) <= max_episode:
            keep.append(line)
    path.write_text("".join(line + "\n" for line in keep), encoding="utf8")


def run_key(row):
    return (row["scenario"], str(row["seed"]), row["method"])


def remove_path(path):
    if path.is_dir():
        for child in sorted(path.iterdir(), key=lambda p: p.is_dir(), reverse=True):
            remove_path(child)
        path.rmdir()
    elif path.exists():
        path.unlink()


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


def load_selector(path, c, kind, low_id):
    selector = Selector(c, kind)
    try:
        origin = load_model(path, selector, "selector")
    except RuntimeError as exc:
        raise ValueError("选择器维度不匹配，请检查 --qos-planning 和配套选择器") from exc
    if origin["low_sha"] != low_id or origin.get("low_kind", kind) != kind:
        raise ValueError(f"{kind} 选择器训练时的低层检查点不一致")
    if origin.get("cf_executor") != c.get("cf_executor"):
        raise ValueError("选择器训练时的 CFPPO 执行方式与当前实验不一致，请使用配套选择器")
    return selector, origin


def make_policy(world, kind):
    return CounterfactualPPO(world) if kind == "cfppo" else IPPO(world, kind)


def train(args, c, provider):
    if args.kind not in AUTONOMOUS and provider.mode == "none":
        raise ValueError("教师或高层训练必须显式指定 --provider")
    out = output(args, c)
    high = args.kind == "selector"
    world = World(c, scenario(args, c, args.scenarios[0], args.seed))
    low_kind = getattr(args, "low_kind", "energy")
    low = make_policy(world, low_kind if high else args.kind)
    origin = {
        "seed": args.seed,
        "backend": provider.mode,
        "model": provider.model,
        "fused": args.fused,
        "low_kind": low_kind if high else args.kind,
        "kd_schedule": c["learning"].get("kd_schedule", "linear")
        if args.kind in ("mrlmn", "energy")
        else None,
        "mix_schedule": c["planner"].get("mix_schedule", "exp") if high or args.fused else None,
    }
    if args.fused and args.kind != "energy":
        raise ValueError("--fused 仅供 energy 训练")
    if high:
        if not args.low:
            raise ValueError(f"训练选择器需要 --low {low_kind}.pt")
        origin["low"] = load_model(args.low, low, low_kind)
        origin["low_sha"] = sha(args.low)
        low.action_mode = getattr(args, "action_mode", "sample")
        origin["low_action_mode"] = low.action_mode
        origin["selector_reward"] = "qos_score" if qos_planning(c, low_kind) else "objective"
    if high and c.get("cf_executor"):
        origin.update(cf_executor=c["cf_executor"], selector_reward="planning_score")
    selector = Selector(c, low_kind) if high else None
    learner = selector or low
    log = []
    sum_valid = 0
    start = 0
    progress = Progress(args.episodes, args.kind, enabled=getattr(args, "progress", True))
    if getattr(args, "resume", False):
        checkpoint = out / (args.kind + ".pt")
        csv_log = read_rows(out / "training.csv")
        if not checkpoint.exists():
            if csv_log or (out / "training.jsonl").exists() or (out / "events.jsonl").exists():
                raise ValueError(
                    "无法续跑训练：缺少检查点 .pt 文件，请换新的 --out 重新训练"
                )
            print(f"续跑训练 {args.kind}：尚无进度，从头开始", flush=True)
        else:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            origin_saved = state.get("origin", {})
            if high and origin_saved.get("low_sha") != origin["low_sha"]:
                raise ValueError("续训选择器时低层检查点已改变")
            start = int(
                origin_saved.get("episodes")
                or (int(float(csv_log[-1]["episode"])) if csv_log else 0)
            )
            log = [row for row in csv_log if int(float(row["episode"])) <= start]
            if not log and (out / "training.jsonl").exists():
                entries = [
                    json.loads(line)
                    for line in (out / "training.jsonl").read_text(encoding="utf8").splitlines()
                    if line.strip()
                ]
                log = [entry for entry in entries if int(entry.get("episode", 0)) <= start]
            if log:
                write_csv(out / "training.csv", log)
            truncate_jsonl(out / "training.jsonl", start)
            truncate_jsonl(out / "events.jsonl", start)
            lines = (
                (out / "events.jsonl").read_text(encoding="utf8").splitlines()
                if (out / "events.jsonl").exists()
                else []
            )
            for line in lines:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("episode", 0) <= start:
                    sum_valid += int(event.get("valid", 0))
            learner.load_state_dict(state["state"])
            if "optimizer" in state:
                learner.optimizer.load_state_dict(state["optimizer"])
            if "rng" in state:
                torch.set_rng_state(state["rng"])
            if high:
                selector.decisions = int(origin_saved.get("updates") or 0)
                if state.get("selector_rng") is not None:
                    selector.rng.set_state(state["selector_rng"])
            progress.done = min(args.episodes, start)
            if start >= args.episodes:
                progress.finish("already complete")
                return
            if start:
                print(f"续跑训练 {args.kind}：从第 {start + 1}/{args.episodes} 回合继续", flush=True)
    for i in range(start, args.episodes):
        name = args.scenarios[i % len(args.scenarios)]
        trace = scenario(args, c, name, args.seed + i)
        progress.begin(f"episode {i + 1}/{args.episodes} {name}")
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
        if update:
            write_csv(out / "training.csv", log)
            origin.update(
                episodes=i + 1,
                teacher_valid=sum_valid,
                updates=selector.decisions if high else None,
            )
            if (high and not selector.decisions) or (
                not high and args.kind not in AUTONOMOUS and not sum_valid
            ):
                if i + 1 == args.episodes:
                    raise ValueError("无有效候选，检查 events.jsonl，未生成本次检查点")
                continue
            file = out / (args.kind + ".pt")
            torch.save(
                {
                    "kind": args.kind,
                    "state": learner.state_dict(),
                    "origin": origin,
                    "optimizer": learner.optimizer.state_dict(),
                    "rng": torch.get_rng_state(),
                    "selector_rng": selector.rng.get_state() if selector else None,
                },
                file.with_suffix(".tmp"),
            )
            if i + 1 in getattr(args, "snapshots", ()):
                import shutil
                snapshot = out / f"ep{i + 1}.pt"
                shutil.copyfile(file.with_suffix(".tmp"), snapshot.with_suffix(".part"))
                snapshot.with_suffix(".part").replace(snapshot)
            file.with_suffix(".tmp").replace(file)
        if update:
            progress.advance(
                f"episode {i + 1}/{args.episodes} {name}",
                detail=f"P2={report['objective']:.4f} API={provider.used}",
            )
        else:
            progress.done = min(args.episodes, i + 1)
    progress.finish()


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest() if file else None


def run(args, c, provider):
    if any(m in ONLINE for m in args.methods) and (provider.mode == "none" or not args.selector):
        raise ValueError("在线组需要 --provider 和 --selector")
    if set(args.methods) & (set(LOW) | set(ONLINE)) and not args.models:
        raise ValueError("学习组需要 --models 检查点目录")
    if args.trace and (args.repeats != 1 or len(args.scenarios) != 1):
        raise ValueError("外部轨迹每次只评估一个场景和一条输入")
    if getattr(args, "resume", False) and args.provider == "tongji":
        print(
            "注意：--max-calls 是本进程上限；续跑时会重新计数，"
            "请根据平台剩余额度自行设置。",
            flush=True,
        )
    out = output(args, c)
    existing = {}
    if getattr(args, "resume", False):
        existing = {run_key(row): row for row in read_rows(out / "summary.csv")}
        print(f"续跑：已有 {len(existing)} 个已完成结果，将跳过并继续剩余任务", flush=True)
    total = len(args.scenarios) * args.repeats * len(args.methods)
    progress = Progress(total, "run", enabled=getattr(args, "progress", True))
    progress.done = sum(
        1
        for name in args.scenarios
        for seed in range(args.seed, args.seed + args.repeats)
        for method in args.methods
        if (name, str(seed), method) in existing
    )
    result = list(existing.values())
    for name in args.scenarios:
        for seed in range(args.seed, args.seed + args.repeats):
            trace = scenario(args, c, name, seed)
            trace_id = trace.fingerprint()
            for method in args.methods:
                key = (name, str(seed), method)
                if key in existing:
                    continue
                progress.begin(f"{name} seed={seed} {method}")
                low = selector = None
                low_id = origin = high_origin = None
                if method in LOW or method in ONLINE:
                    kind = getattr(args, "low_kind", "energy") if method in ONLINE else method
                    world = World(c, trace)
                    low = make_policy(world, kind)
                    file = args.models / (kind + ".pt")
                    if not file.exists():
                        file = args.models / kind / (kind + ".pt")
                    low_id = sha(file)
                    origin = load_model(file, low, kind)
                    low.action_mode = getattr(args, "action_mode", "sample")
                if method in ONLINE:
                    selector, high_origin = load_selector(args.selector, c, kind, low_id)
                torch.manual_seed(seed)
                if selector:
                    selector.rng.manual_seed(seed)
                rows, events = episode(
                    c, trace, method, low, selector, provider, False, args.measured
                )
                path = out / name / str(seed) / method
                if path.exists():
                    remove_path(path)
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
                    train_episodes=origin.get("episodes") if origin else None,
                    action_mode=low.action_mode if low else None,
                    measured=args.measured if selector else None,
                    selector_train_episodes=high_origin.get("episodes") if selector else None,
                    selector_train_updates=high_origin.get("updates") if selector else None,
                    selector_reward=high_origin.get("selector_reward", "objective")
                    if selector
                    else None,
                    selector_train_action_mode=high_origin.get("low_action_mode", "sample")
                    if selector
                    else None,
                    low_kind=kind if origin else None,
                    cf_executor=c.get("cf_executor") if origin and kind == "cfppo" else None,
                    kd_schedule=origin.get("kd_schedule", "linear")
                    if origin and kind in ("mrlmn", "energy")
                    else None,
                    mix_schedule=c["planner"].get("mix_schedule", "exp") if selector else None,
                    low_sha=low_id,
                    teacher=origin["backend"] if origin else None,
                    teacher_model=origin["model"] if origin else None,
                    battery_trigger=args.battery_trigger,
                    selector_sha=sha(args.selector) if selector else None,
                    selector_backend=high_origin["backend"] if selector else None,
                    **metrics(rows, events, c),
                )
                result.append(s)
                write_csv(out / "summary.csv", result)
                progress.advance(
                    f"{name} seed={seed} {method}",
                    detail=(
                        f"P2={s['objective']:.4f} loss={s['loss_boat_seconds']} boat-s "
                        f"met={s['qos_met']:.2%}"
                    ),
                )
    progress.finish()


def parser():
    root = argparse.ArgumentParser(description="远海多跳网络实验，默认不访问任何模型服务")
    commands = root.add_subparsers(dest="command", required=True)
    probe = commands.add_parser("probe", help="仅发送一条真实 S0 部署请求")
    probe.add_argument("--model", required=True, type=model_id_arg)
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
        sub.add_argument(
            "--demand-mbps", type=float, default=argparse.SUPPRESS, help="每艇需求，0 仅考核连通"
        )
        sub.add_argument(
            "--ship-loss-db", type=float, default=argparse.SUPPRESS, help="仅机到舰链路附加损耗 dB"
        )
        sub.add_argument("--trace", type=Path, help="外部 JSON 轨迹")
        sub.add_argument("--outage", nargs=2, type=int, metavar=("START", "END"))
        sub.add_argument("--provider", choices=("none", "rule", "tongji", "replay"), default="none")
        sub.add_argument("--model", type=model_id_arg)
        sub.add_argument("--cf-executor", choices=CF_EXECUTORS, default=argparse.SUPPRESS)
        sub.add_argument(
            "--qos-planning",
            action="store_true",
            default=argparse.SUPPRESS,
            help="MRLMN/Energy 高层加入共享吞吐信息，按 qos_score 选择方案",
        )
        sub.add_argument(
            "--low-kind",
            choices=("energy", "mrlmn", *QOS_POLICIES),
            default=argparse.SUPPRESS,
            help="选择器训练或在线评估所绑定的低层模型，默认 energy",
        )
        sub.add_argument(
            "--mix-schedule",
            choices=("constant", "exp"),
            default=argparse.SUPPRESS,
            help="有效指导的动作混合系数，默认 exp",
        )
        sub.add_argument("--replay", type=Path)
        sub.add_argument("--max-calls", type=int, default=0, help="整个进程的真实请求硬上限")
        sub.add_argument("--measured", action="store_true", help="在线组按实测接口耗时排队")
        sub.add_argument(
            "--resume",
            action="store_true",
            help="输出目录已有结果时，校验 settings.json 一致后跳过已完成项继续运行",
        )
        sub.add_argument(
            "--no-progress",
            dest="progress",
            action="store_false",
            help="关闭终端进度条",
        )
        sub.set_defaults(progress=True)
        if command == "train":
            sub.add_argument("kind", choices=(*LOW, "selector"))
            sub.add_argument("--episodes", type=int, required=True)
            sub.add_argument("--snapshots", type=int, nargs="+", default=argparse.SUPPRESS)
            sub.add_argument("--low", type=Path)
            sub.add_argument(
                "--action-mode",
                choices=("sample", "argmax"),
                default=argparse.SUPPRESS,
                help="仅训练选择器时设置冻结低层的动作模式，默认 sample",
            )
            sub.add_argument(
                "--kd-schedule",
                choices=("constant", "linear"),
                default=argparse.SUPPRESS,
                help="离线蒸馏系数，constant 始终使用 learning.kd[0]",
            )
            sub.add_argument(
                "--fused", action="store_true", help="在能量感知训练阶段使用教师混合行为策略"
            )
        else:
            sub.add_argument("--methods", nargs="+", choices=METHODS, required=True)
            sub.add_argument(
                "--episode-budget",
                type=int,
                default=argparse.SUPPRESS,
                help="进一步限制每种在线方法每条轨迹的请求次数",
            )
            sub.add_argument(
                "--battery-trigger",
                action="store_true",
                help="消融：只对触发器用电量紧迫度替代节点失效风险",
            )
            sub.add_argument(
                "--action-mode",
                choices=("sample", "argmax"),
                default=argparse.SUPPRESS,
                help="评估低层动作，默认从策略采样，argmax 仅用于消融",
            )
            sub.add_argument("--repeats", type=int, default=1)
            sub.add_argument("--models", type=Path)
            sub.add_argument("--selector", type=Path)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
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
    for key in ("demand_mbps", "ship_loss_db"):
        if hasattr(args, key):
            value = getattr(args, key)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{key} 必须是非负有限数")
            c[key] = value
    if getattr(args, "qos_planning", False):
        if getattr(args, "low_kind", None) not in ("mrlmn", "energy") or (
            args.command == "train" and args.kind != "selector"
        ):
            raise ValueError("--qos-planning 仅用于 MRLMN/Energy 的选择器训练和在线评估")
        c["qos_planning"] = True
    if hasattr(args, "episode_budget"):
        if not 0 <= args.episode_budget <= c["planner"]["budget"]:
            raise ValueError("--episode-budget 需在 0 到配置的单回合预算之间")
        c["planner"]["budget"] = args.episode_budget
    if hasattr(args, "cf_executor"):
        c["cf_executor"] = args.cf_executor
    if c.get("cf_executor"):
        if (
            c["cf_executor"] not in CF_EXECUTORS
            or getattr(args, "low_kind", None) != "cfppo"
            or getattr(args, "action_mode", "sample") != "argmax"
            or (args.command == "train" and args.kind != "selector")
        ):
            raise ValueError(
                "--cf-executor 仅可用于 --low-kind cfppo --action-mode argmax 的选择器训练和评估"
            )
    if hasattr(args, "kd_schedule"):
        if args.kind not in ("mrlmn", "energy"):
            raise ValueError("--kd-schedule 仅用于 mrlmn 或 energy 的离线训练")
        c["learning"]["kd_schedule"] = args.kd_schedule
    if hasattr(args, "mix_schedule"):
        c["planner"]["mix_schedule"] = args.mix_schedule
    if args.command == "train" and args.kind != "selector" and (
        hasattr(args, "low_kind") or hasattr(args, "action_mode")
    ):
        raise ValueError("训练时 --low-kind 和 --action-mode 仅用于 selector")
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
