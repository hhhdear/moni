"""在一个场景中配对评估低层基线和四种在线策略。

默认 energy/mrlmn 使用原九组。qippo/cfppo 每种仅跑本身和四个在线组。
--low-kind both 分开评估 qippo 和 cfppo，平分真实调用总上限。
--low-kind all 统一运行全部对照和八种在线配置，自动补训缺失模型。
--low-kind mrlmn --qos-planning 单独运行 MRLMN 的吞吐感知在线组。
--train-selector 复用已有低层，仅用本地规则训练配套选择器。
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from relay.provider import model_id_arg
from relay.qos import CF_EXECUTORS, QOS_POLICIES
from relay.scenarios import NAMES

ROOT = Path(__file__).resolve().parent
LOW = ("ippo", "mrlmn", "energy")
ONLINE = ("periodic", "event", "memory", "online")
METHODS = ("hover", "greedy", *LOW, *ONLINE)


def run(*args):
    cmd = [sys.executable, "-m", *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def checkpoint(models, kind):
    flat = models / f"{kind}.pt"
    return flat if flat.is_file() else models / kind / f"{kind}.pt"


def low_models(kind):
    return (kind,) if kind in QOS_POLICIES else LOW


def methods(kind):
    return (kind, *ONLINE) if kind in QOS_POLICIES else METHODS


def check_pairs(args, models, selectors):
    """在第一组真实请求开始前验证两组旧权重，避免第二组不匹配而浪费预算。"""
    from relay.__main__ import load_model, load_selector, make_policy, sha
    from relay.scenarios import Trace, config
    from relay.world import World

    c = config(args.config)
    world = World(c, Trace(c, args.scenario, args.seed, args.randomize))
    for kind, selector in selectors.items():
        file = checkpoint(models, kind)
        load_model(file, make_policy(world, kind), kind)
        load_selector(selector, c, kind, sha(file))


def train_stage(args, kind, models, selector):
    """底座和配套选择器的训练均不访问模型服务。"""
    qos = kind in QOS_POLICIES
    common = ["--episodes", args.train_episodes, "--randomize"]
    if args.config:
        common += ["--config", args.config]
    if args.train:
        scenes = ("S1", "S9", "S10", "S6") if qos else ("S1", "S3", "S6", "S4")
        for low in low_models(kind):
            extra = ["--provider", "rule"] if low in ("energy", "mrlmn") else []
            if not qos and low == kind:
                extra += ["--kd-schedule", args.kd_schedule or "constant"]
            if low == "energy":
                extra += ["--fused", "--mix-schedule", args.mix_schedule]
            run(
                "relay",
                "train",
                low,
                "--seed",
                args.train_seed,
                "--scenarios",
                *scenes,
                "--out",
                models / low,
                *common,
                *extra,
            )
    scenes = ("S9", "S10", "S6", "S3") if qos else ("S3", "S6")
    run(
        "relay",
        "train",
        "selector",
        "--seed",
        args.selector_seed,
        "--scenarios",
        *scenes,
        "--provider",
        "rule",
        "--low",
        checkpoint(models, kind),
        "--low-kind",
        kind,
        "--mix-schedule",
        args.mix_schedule,
        "--action-mode",
        args.action_mode,
        "--out",
        selector.parent,
        *(["--cf-executor", args.cf_executor] if args.cf_executor else []),
        *common,
    )


def print_summary(path: Path):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    order = {m: i for i, m in enumerate((*QOS_POLICIES, *METHODS))}
    rows.sort(key=lambda r: order.get(r["method"], len(order)))
    cols = (
        "scenario",
        "seed",
        "method",
        "low_kind",
        "train_episodes",
        "qos_met",
        "qos_score",
        "guide_changed_slots",
        "move_fraction",
        "coverage",
        "mbps",
        "objective",
        "loss_boat_seconds",
        "requests",
        "api_attempts",
        "requests_ok",
        "selections",
        "adopted",
        "updates",
        "tokens",
    )

    def fmt(value):
        if value in (None, ""):
            return "-"
        try:
            return str(value) if str(value).isdigit() else f"{float(value):.4f}"
        except ValueError:
            return str(value)

    table = [[c for c in cols]] + [[fmt(r.get(c)) for c in cols] for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(cols))]
    print("\n方法对比（每个种子共用同一条外生轨迹）")
    if any(r.get("train_episodes") and int(r["train_episodes"]) <= 4 for r in rows):
        print("注意：检测到仅训练 4 回合或更少的检查点。短训练用于联调，请另做验证集收敛检查。")
    for idx, row in enumerate(table):
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
        if idx == 0:
            print("  ".join("-" * w for w in widths))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        help="评估输出目录（必须不存在或为空），默认 results/<场景>-all-<时间戳>",
    )
    parser.add_argument(
        "--models",
        type=Path,
        help="检查点目录，默认 results/demo；配合 --train 时默认 <out>-models",
    )
    parser.add_argument(
        "--selector",
        type=Path,
        help="单组评估时可指定已有选择器，默认按低层模型分别查找",
    )
    parser.add_argument(
        "--low-kind",
        choices=("energy", "mrlmn", *QOS_POLICIES, "both", "all"),
        default="energy",
        help="both 运行 qippo 和 cfppo，all 运行统一实验",
    )
    parser.add_argument(
        "--kd-schedule",
        choices=("constant", "linear"),
        help="仅在 --train 时设置所选底座的蒸馏系数，默认 constant",
    )
    parser.add_argument(
        "--mix-schedule",
        choices=("exp", "constant"),
        default=None,
        help="有效指导的动作混合权重，统一实验默认 constant，旧入口默认 exp",
    )
    parser.add_argument("--scenario", choices=NAMES, default="S0", help="评估场景，默认 S0")
    parser.add_argument("--randomize", action="store_true", help="扰动评估场景，S0 始终固定")
    parser.add_argument(
        "--action-mode",
        choices=("sample", "argmax"),
        help="低层动作模式，QIPPO/CFPPO 默认 argmax，其余默认 sample",
    )
    parser.add_argument("--config", type=Path, help="可选配置文件，默认 maritime.json")
    parser.add_argument("--seed", type=int, default=300, help="评估种子，默认 300")
    parser.add_argument("--repeats", type=int, default=1, help="重复次数（种子依次 +1），默认 1")
    parser.add_argument(
        "--provider",
        choices=("rule", "tongji", "replay"),
        default="rule",
        help="在线方法使用的教师后端，默认 rule（不发网络请求）",
    )
    parser.add_argument(
        "--model", type=model_id_arg, help="平台模型 ID，密钥只通过 TONGJI_API_KEY 设置"
    )
    parser.add_argument(
        "--cf-executor", choices=CF_EXECUTORS, help="CFPPO 自主组和在线组启用相同的增强策略"
    )
    parser.add_argument("--replay", type=Path, help="replay 后端的事件文件")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=0,
        help="真实请求总上限，all 按在线回合均分，both 按两个底层均分",
    )
    parser.add_argument(
        "--measured",
        action="store_true",
        help="在线方法按实测接口耗时排队（仅 tongji 可用）",
    )
    parser.add_argument(
        "--battery-trigger",
        action="store_true",
        help="消融：触发信号改用剩余电量紧迫度",
    )
    parser.add_argument("--plot", action="store_true", help="生成 paired.csv 与图")
    train = parser.add_mutually_exclusive_group()
    train.add_argument(
        "--train-selector",
        action="store_true",
        help="仅用本地规则为 --models 下的既有模型训练选择器",
    )
    train.add_argument(
        "--train",
        action="store_true",
        help="评估前训练所需低层模型及本地规则选择器",
    )
    parser.add_argument(
        "--train-episodes",
        type=int,
        default=None,
        help="训练回合数，统一实验低层默认 8，旧入口默认 4",
    )
    parser.add_argument("--train-seed", type=int, default=11, help="低层训练种子，默认 11")
    parser.add_argument("--selector-seed", type=int, default=25, help="选择器训练种子，默认 25")
    parser.add_argument(
        "--qos-planning", action="store_true", help="单独运行 MRLMN 或 Energy 的吞吐感知在线对照"
    )
    parser.add_argument("--selector-episodes", type=int, help="统一实验补训选择器的回合数，默认 4")
    parser.add_argument("--dry-run", action="store_true", help="统一实验只显示计划和预算")
    parser.add_argument("--resume", action="store_true", help="按 --out 续跑统一实验")
    args = parser.parse_args()
    suite = args.low_kind == "all" or args.qos_planning
    if args.mix_schedule is None:
        args.mix_schedule = "constant" if suite else "exp"
    if args.train_episodes is None:
        args.train_episodes = 8 if suite else 4
    if not suite and (args.resume or args.dry_run or args.selector_episodes is not None):
        parser.error("--resume、--dry-run 和 --selector-episodes 仅用于统一实验")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "results" / f"{args.scenario.lower()}-all-{stamp}"
    if not args.resume and out.exists() and any(out.iterdir()):
        parser.error(f"输出目录 {out} 非空。去掉 --out 可自动新建带时间戳的目录，保留原 --models。")

    if suite:
        if args.qos_planning and args.low_kind not in ("mrlmn", "energy", "all"):
            parser.error("--qos-planning 仅用于 mrlmn、energy 或 all")
        if args.selector or args.cf_executor or args.action_mode == "sample":
            parser.error("统一实验自动配对选择器和执行方式，低层使用 argmax")
        if args.resume and not args.out:
            parser.error("--resume 需指定原来的 --out")
        if args.selector_episodes is None:
            args.selector_episodes = 4
        if min(args.repeats, args.train_episodes, args.selector_episodes) < 1:
            parser.error("训练、选择器和评估回合数须为正")
        if args.measured and args.provider != "tongji":
            parser.error("--measured 仅用于 --provider tongji")
        from relay.suite import run_suite

        try:
            return run_suite(args, out.resolve())
        except ValueError as exc:
            parser.error(str(exc))

    kinds = QOS_POLICIES if args.low_kind == "both" else (args.low_kind,)
    qos = kinds[0] in QOS_POLICIES
    if args.action_mode is None:
        args.action_mode = "argmax" if qos else "sample"
    if args.cf_executor and (args.low_kind != "cfppo" or args.action_mode != "argmax"):
        parser.error("--cf-executor 需要 --low-kind cfppo 和 argmax 动作")
    if args.kd_schedule and qos:
        parser.error("QIPPO 和 CFPPO 无离线蒸馏，在线指导请用 --mix-schedule")
    if args.selector and (len(kinds) > 1 or args.train or args.train_selector):
        parser.error("--selector 仅用于单个底座复用已有选择器")
    if args.models is None:
        models = out.parent / f"{out.name}-models" if args.train else ROOT / "results" / "demo"
    else:
        models = args.models
    models = models.resolve()
    out = out.resolve()
    if out == models or out in models.parents:
        parser.error("--models 不能位于 --out 目录内部（relay run 要求输出目录为空）")
    selector_suffix = f"-{args.cf_executor}" if args.cf_executor else ""
    selectors = {
        k: (
            args.selector
            or models / (f"selector-{k}{selector_suffix}" if qos else "selector") / "selector.pt"
        ).resolve()
        for k in kinds
    }

    if args.repeats < 1 or args.train_episodes < 1:
        parser.error("--repeats 与 --train-episodes 必须为正整数")
    if args.provider == "tongji":
        if not args.model or args.max_calls < len(kinds):
            parser.error("--provider tongji 需要 --model 和足以覆盖每个底座的正数 --max-calls")
        if not os.getenv("TONGJI_API_KEY"):
            parser.error("--provider tongji 需要环境变量 TONGJI_API_KEY")
    if args.provider == "replay" and (not args.model or not args.replay):
        parser.error("--provider replay 需要 --model 和 --replay")
    if args.measured and args.provider != "tongji":
        parser.error("--measured 仅用于 --provider tongji")

    if args.kd_schedule and not args.train:
        parser.error("蒸馏只在训练时生效，--kd-schedule 需要配合 --train")
    if args.scenario == "S0":
        print("S0 为静态校验，--randomize 不改变它。如需接替和持续分簇测试，使用 --scenario S8。")
    if args.config:
        args.config = args.config.resolve()
    # 任何付费请求前先检查所有底座，训练也在评估前全部完成。
    training = args.train or args.train_selector
    for kind in kinds:
        selector = selectors[kind]
        if training and selector.parent.exists() and any(selector.parent.iterdir()):
            parser.error(
                f"选择器目录 {selector.parent} 已存在。复用已有权重时保留原 --models，"
                "去掉 --train-selector 和 --train。"
            )
        if not args.train:
            for low in low_models(kind):
                file = checkpoint(models, low)
                if not file.is_file():
                    parser.error(
                        f"缺少低层模型 {file}。请用 --models 指向原模型目录，重新训练才用 --train。"
                    )
            if not training and not selector.is_file():
                parser.error(f"缺少选择器 {selector}。首次使用已有低层时可加 --train-selector。")
        elif any(checkpoint(models, low).exists() for low in low_models(kind)):
            parser.error("低层检查点已存在，请改用 --train-selector 或另选新目录")
    if training:
        for kind in kinds:
            train_stage(args, kind, models, selectors[kind])
    elif len(kinds) > 1 and args.provider == "tongji":
        check_pairs(args, models, selectors)
    for kind in kinds:
        dest = out / kind if len(kinds) > 1 else out
        evaluate(args, kind, models, selectors[kind], dest, args.max_calls // len(kinds))


def evaluate(args, kind, models, selector, out, limit):
    selected = methods(kind)
    print(f"在 {args.scenario} 上评估 {kind} 和对照组 -> {out}", flush=True)
    run_args = [
        "relay",
        "run",
        "--scenarios",
        args.scenario,
        "--low-kind",
        kind,
        "--mix-schedule",
        args.mix_schedule,
        "--action-mode",
        args.action_mode,
        "--methods",
        *selected,
        "--seed",
        args.seed,
        "--repeats",
        args.repeats,
        "--models",
        models,
        "--selector",
        selector,
        "--provider",
        args.provider,
        "--out",
        out,
    ]
    if args.cf_executor:
        run_args += ["--cf-executor", args.cf_executor]
    if args.randomize:
        run_args.append("--randomize")
    if args.config:
        run_args += ["--config", args.config]
    if args.model:
        run_args += ["--model", args.model]
    if args.replay:
        run_args += ["--replay", args.replay]
    if limit > 0:
        run_args += ["--max-calls", limit]
    if args.measured:
        run_args.append("--measured")
    if args.battery_trigger:
        run_args.append("--battery-trigger")
    run(*run_args)

    report = args.plot or kind in QOS_POLICIES
    if report:
        print(f"生成配对统计 -> {out / 'report'}", flush=True)
        run("relay.report", out, "--out", out / "report", *(["--plot"] if args.plot else []))

    print_summary(out / "summary.csv")
    print(f"\n结果目录: {out}")
    if report:
        print(f"报告目录: {out / 'report'}")


if __name__ == "__main__":
    main()
