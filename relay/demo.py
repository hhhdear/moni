"""一条命令核验所有分组。全部调用使用显式 rule 对照，不请求网络。"""

import argparse
import subprocess
import sys
from pathlib import Path


def run(*args):
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/demo"))
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    d = args.out
    if d.exists() and any(d.iterdir()):
        parser.error("目录非空，请用 --out 指定新目录")
    run("relay", "static")
    for kind in ("ippo", "mrlmn", "energy"):
        flags = [] if kind == "ippo" else ["--provider", "rule"]
        if kind == "energy":
            flags.append("--fused")
        run(
            "relay",
            "train",
            kind,
            "--episodes",
            4,
            "--seed",
            11,
            "--scenarios",
            "S1",
            "S3",
            "S6",
            "S4",
            "--randomize",
            "--out",
            d / kind,
            *flags,
        )
    run(
        "relay",
        "train",
        "selector",
        "--low",
        d / "energy/energy.pt",
        "--provider",
        "rule",
        "--episodes",
        4,
        "--seed",
        25,
        "--scenarios",
        "S3",
        "S6",
        "--randomize",
        "--out",
        d / "selector",
    )
    run(
        "relay",
        "run",
        "--methods",
        "hover",
        "greedy",
        "ippo",
        "mrlmn",
        "energy",
        "periodic",
        "event",
        "memory",
        "online",
        "--models",
        d,
        "--selector",
        d / "selector/selector.pt",
        "--provider",
        "rule",
        "--seed",
        300,
        "--scenarios",
        "S1",
        "S3",
        "S4",
        "S6",
        "--out",
        d / "eval",
    )
    run(
        "relay.report",
        d / "eval",
        d / "energy",
        "--out",
        d / "report",
        *(["--plot"] if args.plot else []),
    )
    print(
        f"仅验证流程（rule，零 API 调用）。逐组结果 {d / 'eval/summary.csv'}，配对差值 {d / 'report/paired.csv'}"
    )


if __name__ == "__main__":
    main()
