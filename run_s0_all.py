"""在同一场景中对比全部 9 种方法。默认 S0，可用 --scenario S8 测试动态接替。

用法（在项目根目录 moni/ 下）：
    python run_s0_all.py --seed 300 --models results/demo --provider rule --plot
    python run_s0_all.py --seed 300 --provider rule --train --plot

流程：
  1. 可选 --train：用本地 rule 教师训练 ippo / mrlmn / energy / selector
     （训练场景固定为 S1 S3 S6 S4 + --randomize，与 relay.demo 一致；
      S0 与 S8 均不参加训练）。
  2. 只调用一次 `python -m relay run`，每次重复的 9 种方法共用同一
     seed、同一条外生轨迹、同一 provider 与同一组检查点。
  3. 可选 --plot：调用 `python -m relay.report` 生成 paired.csv 与图片。
  4. 打印方法对比表。
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from relay.scenarios import NAMES

ROOT = Path(__file__).resolve().parent
METHODS = (
    "hover",
    "greedy",
    "ippo",
    "mrlmn",
    "energy",
    "periodic",
    "event",
    "memory",
    "online",
)
LOW = ("ippo", "mrlmn", "energy")


def run(*args):
    cmd = [sys.executable, "-m", *map(str, args)]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def missing_checkpoints(models: Path, selector: Path) -> list[str]:
    missing = []
    for kind in LOW:
        if not ((models / f"{kind}.pt").exists() or (models / kind / f"{kind}.pt").exists()):
            missing.append(str(models / kind / f"{kind}.pt"))
    if not selector.exists():
        missing.append(str(selector))
    return missing


def train_stage(
    models: Path,
    episodes: int,
    seed: int,
    selector_seed: int,
    config=None,
    low_kind="energy",
    kd_schedule="constant",
    mix_schedule="exp",
):
    """用本地 rule 教师按标准分组流程训练全部学习型检查点（零 API 调用）。"""
    common = ["--config", config] if config else []
    for kind in LOW:
        extra = [] if kind == "ippo" else ["--provider", "rule"]
        if kind == low_kind:
            extra += ["--kd-schedule", kd_schedule]
        if kind == "energy":
            extra += ["--fused", "--mix-schedule", mix_schedule]
        run(
            "relay",
            "train",
            kind,
            "--episodes",
            episodes,
            "--seed",
            seed,
            "--randomize",
            "--scenarios",
            "S1",
            "S3",
            "S6",
            "S4",
            "--out",
            models / kind,
            *common,
            *extra,
        )
    run(
        "relay",
        "train",
        "selector",
        "--episodes",
        episodes,
        "--seed",
        selector_seed,
        "--randomize",
        "--scenarios",
        "S3",
        "S6",
        "--provider",
        "rule",
        "--low",
        models / low_kind / f"{low_kind}.pt",
        "--low-kind",
        low_kind,
        "--mix-schedule",
        mix_schedule,
        "--out",
        models / "selector",
        *common,
    )


def print_summary(path: Path):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    order = {m: i for i, m in enumerate(METHODS)}
    rows.sort(key=lambda r: order.get(r["method"], len(order)))
    cols = (
        "scenario",
        "seed",
        "method",
        "train_episodes",
        "move_fraction",
        "coverage",
        "mbps",
        "objective",
        "loss_boat_seconds",
        "requests",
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
        help="选择器检查点，默认 <models>/selector/selector.pt",
    )
    parser.add_argument(
        "--low-kind",
        choices=("energy", "mrlmn"),
        default="energy",
        help="选择器训练和在线组共用的低层检查点",
    )
    parser.add_argument(
        "--kd-schedule",
        choices=("constant", "linear"),
        help="仅在 --train 时设置所选底座的蒸馏系数，默认 constant",
    )
    parser.add_argument(
        "--mix-schedule",
        choices=("exp", "constant"),
        default="exp",
        help="有效指导的动作混合权重，默认 exp",
    )
    parser.add_argument("--scenario", choices=NAMES, default="S0", help="评估场景，默认 S0")
    parser.add_argument("--randomize", action="store_true", help="扰动评估场景，S0 始终固定")
    parser.add_argument(
        "--action-mode",
        choices=("sample", "argmax"),
        default="sample",
        help="低层评估动作模式，默认采样",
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
    parser.add_argument("--model", help="真实/回放后端所需的模型 ID")
    parser.add_argument("--replay", type=Path, help="replay 后端的事件文件")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=0,
        help="tongji 后端的进程级请求硬上限（tongji 时必填正数）",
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
    parser.add_argument(
        "--train",
        action="store_true",
        help="评估前先用本地 rule 教师训练 ippo/mrlmn/energy/selector",
    )
    parser.add_argument(
        "--train-episodes",
        type=int,
        default=4,
        help="训练回合数（与 relay.demo 一致，默认 4）",
    )
    parser.add_argument("--train-seed", type=int, default=11, help="低层训练种子，默认 11")
    parser.add_argument("--selector-seed", type=int, default=25, help="选择器训练种子，默认 25")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or ROOT / "results" / f"{args.scenario.lower()}-all-{stamp}"
    if out.exists() and any(out.iterdir()):
        parser.error(f"输出目录非空，请指定新的 --out: {out}")

    if args.models is None:
        models = out.parent / f"{out.name}-models" if args.train else ROOT / "results" / "demo"
    else:
        models = args.models
    models = models.resolve()
    out = out.resolve()
    if out == models or models in out.parents:
        parser.error("--models 不能位于 --out 目录内部（relay run 要求输出目录为空）")
    selector = (args.selector or models / "selector" / "selector.pt").resolve()

    if args.repeats < 1 or args.train_episodes < 1:
        parser.error("--repeats 与 --train-episodes 必须为正整数")
    if args.provider == "tongji":
        if not args.model or args.max_calls <= 0:
            parser.error("--provider tongji 需要 --model 和正数 --max-calls")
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
    if args.train:
        print(f"[1/3] 训练检查点 -> {models}", flush=True)
        train_stage(
            models,
            args.train_episodes,
            args.train_seed,
            args.selector_seed,
            args.config,
            args.low_kind,
            args.kd_schedule or "constant",
            args.mix_schedule,
        )

    missing = missing_checkpoints(models, selector)
    if missing:
        parser.error(
            "缺少检查点：" + "、".join(missing) + "；可指定已有 --models，或加 --train 现场训练"
        )

    print(f"[2/3] 在 {args.scenario} 上运行全部 {len(METHODS)} 种方法 -> {out}", flush=True)
    run_args = [
        "relay",
        "run",
        "--scenarios",
        args.scenario,
        "--low-kind",
        args.low_kind,
        "--mix-schedule",
        args.mix_schedule,
        "--action-mode",
        args.action_mode,
        "--methods",
        *METHODS,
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
    if args.randomize:
        run_args.append("--randomize")
    if args.config:
        run_args += ["--config", args.config]
    if args.model:
        run_args += ["--model", args.model]
    if args.replay:
        run_args += ["--replay", args.replay]
    if args.max_calls > 0:
        run_args += ["--max-calls", args.max_calls]
    if args.measured:
        run_args.append("--measured")
    if args.battery_trigger:
        run_args.append("--battery-trigger")
    run(*run_args)

    if args.plot:
        print(f"[3/3] 生成配对统计与图 -> {out / 'report'}", flush=True)
        run("relay.report", out, "--out", out / "report", "--plot")

    print_summary(out / "summary.csv")
    print(f"\n结果目录: {out}")
    if args.plot:
        print(f"报告目录: {out / 'report'}")


if __name__ == "__main__":
    main()
