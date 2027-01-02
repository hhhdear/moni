"""Offline CTDE MAPPO training and paired evaluation of frozen PPO baselines."""

import argparse
from pathlib import Path

import torch
from torch import nn

import formal_inputs as plan
from relay.experiment import episode
from relay.learning import IPPO

c = plan.c
f = c.f
sim = f.sim
KINDS = ("ippo", "qippo", "mrlmn", "mappo")
TRAIN = (11, 31, 51)
SCENARIOS = ("S1", "S9", "S10", "S6")


class CentralValue(nn.Module):
    """One team value from concatenated UAV observations, broadcast for GAE."""

    def __init__(self, n, d, h):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n * d, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1)
        )

    def forward(self, x):
        v = self.net(x.transpose(0, 1).flatten(1))
        return v.unsqueeze(0).expand(x.shape[0], -1, -1)


class MAPPO(IPPO):
    def __init__(self, w):
        super().__init__(w, "ippo")
        self.critic = CentralValue(w.n, w.observation().shape[1], self.l["hidden"])
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.l["lr"][0])


def train(seed, out):
    target = out / "mappo" / str(seed) / "ep64.pt"
    if target.exists():
        return
    torch.manual_seed(seed)
    cfg = sim.config()
    policy = MAPPO(f.st.world(cfg, 0))
    target.parent.mkdir(parents=True, exist_ok=True)
    log = []
    for i in range(64):
        name = SCENARIOS[i % 4]
        trace = sim.Trace(cfg, name, seed + i, True)
        _rows, _events = episode(cfg, trace, "ippo", agent=policy, training=True)
        if (i + 1) % cfg["learning"]["rollouts"] == 0:
            update = policy.update(i / 63)
            log.append({"seed": seed, "episode": i + 1, **update})
            c.io.csv_file(target.with_suffix(".csv"), log)
            print("MAPPO", seed, i + 1, flush=True)
    torch.save(
        {
            "state": policy.state_dict(),
            "kind": "mappo",
            "origin": {"seed": seed, "episodes": 64},
        },
        target.with_suffix(".tmp"),
    )
    target.with_suffix(".tmp").replace(target)


def evaluate(models, out):
    out.mkdir(parents=True, exist_ok=True)
    scores = []
    checkpoints = {}
    cfg = sim.config()
    for seed in TRAIN:
        for kind in KINDS:
            file = models / kind / str(seed) / "ep64.pt"
            w = f.st.world(cfg, 0)
            agent = MAPPO(w) if kind == "mappo" else sim.make_policy(w, kind)
            meta = sim.load_model(file, agent, kind)
            if meta["seed"] != seed or meta["episodes"] != 64:
                raise ValueError(file)
            checkpoints[f"{kind}_{seed}"] = sim.sha(file)
            agent.eval().requires_grad_(False)
            agent.action_mode = "argmax"
            for env, case, train_seed in c.jobs(plan.FLEET):
                if train_seed != seed:
                    continue
                world, _ = f.setup(env, case)
                metrics = c.fb.base(world, kind, agent)
                scores.append(
                    c.u.metrics(
                        {
                            "env": env,
                            "case": case,
                            "train": seed,
                            "method": kind,
                            "metrics": dict(
                                **metrics, met_pct=metrics["met_boat_s"] / 144
                            ),
                            "events": [],
                            "rescues": [],
                            "guided_steps": 0,
                            "dual_steps": 0,
                            "role_steps": 0,
                        }
                    )
                )
            print(seed, kind, len(scores), flush=True)
    c.io.save(out / "learned.json", scores)
    c.io.save(out / "checkpoints.json", checkpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/study_v1"))
    parser.add_argument("--out", type=Path, default=plan.ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in TRAIN:
        train(seed, args.models)
    evaluate(args.models, args.out)
