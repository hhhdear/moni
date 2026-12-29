"""Offline checkpoint study, one uninterrupted training trajectory per seed and policy."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("results/study_v1")
EP = (8, 16, 32, 64)
SEEDS = (11, 31, 51)
KINDS = ("cfppo", "ippo", "qippo", "mrlmn")


def train(pair):
    kind, seed = pair
    folder = ROOT / kind / str(seed)
    args = [
        sys.executable,
        "-m",
        "relay",
        "train",
        kind,
        "--seed",
        str(seed),
        "--scenarios",
        "S1",
        "S9",
        "S10",
        "S6",
        "--randomize",
        "--episodes",
        "64",
        "--snapshots",
        *map(str, EP),
        "--out",
        str(folder),
    ]
    if kind == "mrlmn":
        args.extend(["--provider", "rule", "--kd-schedule", "constant"])
    if (folder / "settings.json").exists():
        args.append("--resume")
    subprocess.run(args, check=True)
    for ep in EP:
        if not (folder / f"ep{ep}.pt").is_file():
            raise RuntimeError((pair, ep))


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(train, [(k, s) for k in KINDS for s in SEEDS]))
