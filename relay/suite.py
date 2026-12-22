"""在同一场景配对各低层和四个在线组，全部本地准备完成后才允许网络调用。"""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from . import __main__ as cli
from .ablation import trial
from .online import ONLINE
from .qos import CF_EXECUTORS
from .report import plot, read, summary
from .scenarios import Trace, config
from .world import World

# 标识、低层文件类型、CFPPO 执行方式。增强组共享同一份 CFPPO 权重。
CONTROLLERS = {
    "mrlmn": ("mrlmn", None),
    "energy": ("energy", None),
    "qippo": ("qippo", None),
    "cfppo": ("cfppo", None),
    **{f"cfppo-{x}": ("cfppo", x) for x in CF_EXECUTORS},
}
BASELINES = ("hover", "greedy", "qos_greedy", "uniform", "ippo")
EXTRA = (("A2", 3), ("A5", 1), ("A5", 3))
METRICS = (
    "qos_met",
    "coverage",
    "qos_fill",
    "objective",
    "loss_boat_seconds",
    "shortfall_mbit",
    "cost_j",
    "requests",
    "api_attempts",
    "requests_ok",
    "adopted",
    "guide_changed_slots",
    "updates",
)


def quota(budget, max_calls, repeats, controllers, paid):
    """按底层、在线方法、轨迹均分预算，重试也占对应回合的配额。"""
    count = controllers * len(ONLINE) * repeats
    if type(budget) is not int or budget < 0 or max_calls < 0 or count <= 0:
        raise ValueError("请求预算必须为非负整数，重复次数必须为正")
    if paid or max_calls:
        budget = min(budget, max_calls // count)
        if not budget:
            raise ValueError(f"每个在线回合至少一次请求需要 --max-calls {count}，请核对配置")
    return budget


def checkpoint(models, kind):
    flat = models / f"{kind}.pt"
    return flat if flat.exists() else models / kind / f"{kind}.pt"


def selector_file(models, label):
    suffix = "-qos" if label in ("mrlmn", "energy") else ""
    return models / f"selector-{label}{suffix}" / "selector.pt"


def planning(kind, executor):
    if executor:
        return ["--cf-executor", executor]
    return ["--qos-planning"] if kind in ("mrlmn", "energy") else []


def invoke(*args):
    # 每个任务使用独立解析的配置并重新设置随机种子，训练始终显式指定本地后端。
    cli.main(list(map(str, args)))


def prepare(a, c, models, labels, common):
    kinds = list(dict.fromkeys(CONTROLLERS[k][0] for k in labels))
    if a.low_kind == "all":
        kinds.append("ippo")
    world = World(c, Trace(c, a.scenario, a.seed, a.randomize))
    eval_seeds = range(a.seed, a.seed + a.repeats)
    ids = {}

    def check(origin, seed, path):
        trained = range(origin["seed"], origin["seed"] + origin["episodes"])
        if origin["seed"] != seed or set(eval_seeds).intersection(trained):
            raise ValueError(f"{path} 训练种子不匹配或与评估种子重叠")
        ids[str(path)] = cli.sha(path)

    for kind in kinds:
        path = checkpoint(models, kind)
        if path.exists() and a.train and not a.resume:
            raise ValueError(f"已有 {path}，复用时去掉 --train")
        if not path.exists():
            if a.train_selector:
                raise ValueError(f"缺少 {path}，去掉 --train-selector 可自动补训")
            teacher = kind in ("mrlmn", "energy")
            print(f"训练低层 {kind} -> {path}", flush=True)
            invoke(
                "train",
                kind,
                "--scenarios",
                "S1",
                "S9",
                "S10",
                "S6",
                "--provider",
                "rule" if teacher else "none",
                "--seed",
                a.train_seed,
                "--episodes",
                a.train_episodes,
                "--out",
                path.parent,
                "--randomize",
                *common,
                *(["--kd-schedule", a.kd_schedule or "constant"] if teacher else []),
                *(["--fused", "--mix-schedule", a.mix_schedule] if kind == "energy" else []),
            )
        origin = cli.load_model(path, cli.make_policy(world, kind), kind)
        check(origin, a.train_seed, path)
        if (
            a.kd_schedule
            and kind in ("mrlmn", "energy")
            and origin.get("kd_schedule") != a.kd_schedule
        ):
            raise ValueError(f"{path} 的蒸馏计划与 --kd-schedule 不符")
        print(
            f"{kind} 低层 {origin['episodes']} 回合，教师 {origin['backend']}，"
            f"蒸馏 {origin.get('kd_schedule') or '-'}",
            flush=True,
        )

    for label in labels:
        kind, executor = CONTROLLERS[label]
        low, path = checkpoint(models, kind), selector_file(models, label)
        if not path.exists():
            print(f"训练选择器 {label} -> {path}", flush=True)
            invoke(
                "train",
                "selector",
                "--low-kind",
                kind,
                "--low",
                low,
                "--seed",
                a.selector_seed,
                "--episodes",
                a.selector_episodes,
                "--scenarios",
                "S9",
                "S10",
                "S6",
                "S3",
                "--provider",
                "rule",
                "--action-mode",
                "argmax",
                "--mix-schedule",
                a.mix_schedule,
                "--out",
                path.parent,
                "--randomize",
                *planning(kind, executor),
                *common,
            )
        cfg = dict(c, cf_executor=executor, qos_planning=True)
        _, origin = cli.load_selector(path, cfg, kind, ids[str(low)])
        check(origin, a.selector_seed, path)
        if (
            origin.get("low_action_mode") != "argmax"
            or origin.get("mix_schedule") != a.mix_schedule
        ):
            raise ValueError(f"{path} 的动作模式或混合策略不同，请使用匹配的模型目录")
        print(f"{label} 选择器 {origin['episodes']} 回合，教师 {origin['backend']}", flush=True)
    return ids


def additional_controls(a, c, models, out):
    """补齐在线组自主基线未涵盖的 A2、A5，避免重复计入 A1/A3/A4/A6。"""
    rows = []
    file = checkpoint(models, "cfppo")
    for seed in range(a.seed, a.seed + a.repeats):
        trace = Trace(c, a.scenario, seed, a.randomize)
        policy = cli.make_policy(World(c, trace), "cfppo")
        policy.action_mode = "argmax"
        origin = cli.load_model(file, policy, "cfppo")
        for group, depth in EXTRA:
            name = f"{group}-H{depth}"
            log, metrics = trial(c, trace, policy, group, depth, 6, 10, 0.5)
            folder = out / a.scenario / str(seed) / name
            folder.mkdir(parents=True, exist_ok=True)
            cli.write_csv(folder / "slots.csv", log)
            row = dict(
                scenario=a.scenario,
                seed=seed,
                trace=trace.fingerprint(),
                source=trace.source,
                method=name,
                backend="none",
                action_mode="argmax",
                **metrics,
            )
            if group == "A2":
                row.update(
                    low_kind="cfppo",
                    low_sha=cli.sha(file),
                    train_seed=origin["seed"],
                    train_episodes=origin["episodes"],
                    teacher=origin["backend"],
                )
            rows.append(row)
    cli.write_csv(out / "summary.csv", rows)


def aggregate(out, folders, repeats):
    """顶层表按控制器区分同名 online，增益只与配套自主基线比较。"""
    rows, pairs, traces = [], [], {}
    groups = defaultdict(list)
    for label, methods in folders.items():
        folder = out / label
        seen = set()
        for row in read(folder / "summary.csv"):
            key = (row["scenario"], row["seed"])
            if traces.setdefault(key, row["trace"]) != row["trace"]:
                raise ValueError("各组外生轨迹不一致")
            method = row["method"]
            if (key, method) in seen or method not in methods:
                raise ValueError(f"{label} 的方法重复或与计划不符")
            seen.add((key, method))
            rows.append(dict(controller=label, **row))
            groups[label, method].append(row)
        if len(seen) != repeats * len(methods) or len(traces) != repeats:
            raise ValueError(f"{label} 的配对数据不完整")
        if label in CONTROLLERS:
            for pair in read(folder / "report" / "paired.csv"):
                pairs.append(dict(controller=label, **pair))
    comparison = []
    for (label, method), runs in groups.items():
        means = {k: mean(float(r[k]) for r in runs) for k in METRICS}
        gain = None
        if method in ONLINE:
            base = groups[label, CONTROLLERS[label][0]]
            gain = 100 * (means["qos_met"] - mean(float(r["qos_met"]) for r in base))
        comparison.append(
            dict(controller=label, method=method, runs=len(runs), delta_met_pp=gain, **means)
        )
    cli.write_csv(out / "summary.csv", rows)
    cli.write_csv(out / "comparison.csv", comparison)
    if pairs:
        cli.write_csv(out / "paired.csv", pairs)
    return comparison


def run_suite(a, out):
    full = a.low_kind == "all"
    labels = list(CONTROLLERS) if full else [a.low_kind]
    models = (a.models or out.with_name(out.name + "-models")).resolve()
    if out == models or out in models.parents:
        raise ValueError("请将模型目录放在评估目录之外")
    c = config(a.config)
    if c.get("cf_executor"):
        raise ValueError("统一实验按组指定执行方式，请去掉配置中的 cf_executor")
    paid = a.provider == "tongji"
    limit = quota(c["planner"]["budget"], a.max_calls, a.repeats, len(labels), paid)
    group_limit = len(ONLINE) * a.repeats * limit
    cost = group_limit * len(labels) if paid else 0
    per_trace = len(labels) * (1 + len(ONLINE)) + (len(BASELINES) + len(EXTRA) if full else 0)
    print(
        f"{a.scenario} 轨迹 {a.repeats} 条，每条 {per_trace} 组，底层 {', '.join(labels)}\n"
        f"每种在线方法每条轨迹最多 {limit} 次，整批真实请求最多 {cost} 次。"
        f"\n模型目录 {models}\n结果目录 {out}",
        flush=True,
    )
    if a.dry_run:
        return
    if paid and not a.model:
        raise ValueError("--provider tongji 需要 --model")
    # 在训练前检查接口参数，不发请求。
    cli.Provider(a.provider, a.model, group_limit if paid else 0, a.replay)
    torch.set_num_threads(1)
    common = ["--config", a.config.resolve()] if a.config else []
    manifest = out / "suite.json"
    args = {k: v for k, v in vars(a).items() if k not in ("resume", "plot", "dry_run")}
    settings = json.loads(
        cli.dump(dict(args=args, config=c, models=models, controllers=labels, budget=limit))
    )
    if a.resume:
        if not manifest.is_file():
            raise ValueError("--resume 请指向已有的统一实验目录")
        saved = json.loads(manifest.read_text(encoding="utf8"))
        # 首次省略 --out 时，续跑需要补上自动生成的目录，不改变实验参数。
        if saved["settings"]["args"]["out"] is None:
            settings["args"]["out"] = None
        if saved["settings"] != settings:
            raise ValueError("统一实验参数或配置已改变，请使用原参数继续运行")
        if any(not Path(path).is_file() for path in saved["checkpoints"]):
            raise ValueError("续跑缺少原检查点，请保留原模型目录")
    ids = prepare(a, c, models, labels, common)
    if a.resume and saved["checkpoints"] != ids:
        raise ValueError("低层或选择器权重已改变，禁止混合续跑结果")
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        manifest.write_text(cli.dump(dict(settings=settings, checkpoints=ids)), encoding="utf8")
    shared = [
        "--scenarios",
        a.scenario,
        "--seed",
        a.seed,
        "--repeats",
        a.repeats,
        "--action-mode",
        "argmax",
        "--models",
        models,
        *common,
    ]
    if a.randomize:
        shared.append("--randomize")
    folders = {}

    def resume(folder):
        return ["--resume"] if a.resume and (folder / "settings.json").exists() else []

    if full:
        folder = out / "baselines"
        invoke("run", *shared, "--methods", *BASELINES, "--out", folder, *resume(folder))
        folders["baselines"] = BASELINES
        extra = out / "ablation"
        if not a.resume or not (extra / "summary.csv").is_file():
            additional_controls(a, c, models, extra)
        folders["ablation"] = [f"{g}-H{h}" for g, h in EXTRA]
        aggregate(out, folders, a.repeats)
    for label in labels:
        kind, executor = CONTROLLERS[label]
        folder = out / label
        methods = (kind, *ONLINE)
        print(f"评估 {label} -> {folder}", flush=True)
        invoke(
            "run",
            *shared,
            "--methods",
            *methods,
            "--low-kind",
            kind,
            "--selector",
            selector_file(models, label),
            "--mix-schedule",
            a.mix_schedule,
            "--provider",
            a.provider,
            "--episode-budget",
            limit,
            "--out",
            folder,
            *planning(kind, executor),
            *resume(folder),
            *(["--model", a.model] if a.model else []),
            *(["--max-calls", group_limit] if paid else []),
            *(["--replay", a.replay] if a.replay else []),
            *(["--measured"] if a.measured else []),
            *(["--battery-trigger"] if a.battery_trigger else []),
        )
        report = folder / "report"
        report.mkdir(exist_ok=True)
        summary([folder], report / "paired.csv")
        folders[label] = methods
        table = aggregate(out, folders, a.repeats)
    for row in table:
        print(
            f"{row['controller']:15} {row['method']:12} 达标 {row['qos_met']:.2%} "
            f"覆盖 {row['coverage']:.2%}  P2 {row['objective']:.4f}"
        )
    if a.plot:
        for label in labels:
            plot(out / label, out / label / "report")
    attempts = sum(int(r["api_attempts"]) for r in read(out / "summary.csv"))
    print(f"已完成记录中的真实请求 {attempts} 次，总表 {out / 'comparison.csv'}")
