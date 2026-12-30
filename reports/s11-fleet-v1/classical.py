"""Run existing reference controllers on fleet_v1 inputs. No remote providers."""

import argparse
import csv
import json
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fleet_roles as f
import full_baselines as fb
import study_eval as se


def run(models, path):
    torch.set_num_threads(1)
    se.ROOT = Path(models)
    if not se.ROOT.is_dir():
        raise FileNotFoundError(
            "请先准备 study_v1 的 12 个 ep64.pt 检查点，详见本目录 README.md"
        )
    data = []
    snapshots = {}
    for seed, case, train in f.SCENARIOS:
        w, _geo = f.setup(seed, case)
        for method in fb.STATIC + fb.LEARNED:
            a = None
            if method in fb.LEARNED:
                a = se.model(method, train, 64)
                snapshots[f"{method}/{train}"] = f.sim.sha(
                    se.ROOT / method / str(train) / "ep64.pt"
                )
                if method == "cfppo":
                    assert torch.equal(f.actor(train).actor.weight, a.actor.weight)
            with torch.no_grad():
                rec = fb.base(deepcopy(w), method, a)
            data.append(
                dict(
                    env=seed,
                    case=case,
                    train=train,
                    method=method,
                    met_pct=100
                    * rec["met_boat_s"]
                    / (w.c["dt"] * w.c["slots"] * len(w.boats)),
                    **rec,
                )
            )
            print(
                seed,
                case,
                method,
                rec["lost_boat_s"],
                round(data[-1]["met_pct"], 3),
                flush=True,
            )
    assert len(data) == 42
    path.mkdir(exist_ok=True, parents=True)
    with (path / "classical.csv").open("w", encoding="utf-8-sig", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    (path / "checkpoints.json").write_text(json.dumps(snapshots, indent=2))
    for m in fb.STATIC + fb.LEARNED:
        print(
            m,
            *[
                round(mean(z[k] for z in data if z["method"] == m), 4)
                for k in [
                    "lost_boat_s",
                    "met_pct",
                    "blackout_s",
                    "energy_kj",
                    "mean_fill",
                ]
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("results/study_v1"))
    p.add_argument("--out", type=Path, default=Path("results/classical_fleet_v1"))
    a = p.parse_args()
    run(a.models, a.out)
