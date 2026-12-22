"""Independent PPO on masked actions and an online SMDP actor-critic."""

import math

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .qos import qos_planning


class IndependentLinear(nn.Module):
    """Batch independent networks in one operation. No shared weights."""

    def __init__(self, n, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n, inputs, outputs))
        self.bias = nn.Parameter(torch.zeros(n, 1, outputs))
        nn.init.uniform_(self.weight, -1 / math.sqrt(inputs), 1 / math.sqrt(inputs))

    def forward(self, x):
        return x.bmm(self.weight) + self.bias


def tower(n, d, h, out):
    return nn.Sequential(
        IndependentLinear(n, d, h),
        nn.Tanh(),
        IndependentLinear(n, h, h),
        nn.Tanh(),
        IndependentLinear(n, h, out),
    )


def gae(rewards, values, done, gamma, lam):
    advantage = torch.zeros_like(values)
    carry = next_value = 0.0
    for i in reversed(range(len(rewards))):
        discount = gamma * (1.0 - done[i])
        delta = rewards[i] + discount * next_value - values[i]
        carry = advantage[i] = delta + discount * lam * carry
        next_value = values[i]
    return advantage


def kd_weight(learning, progress):
    start, end = learning["kd"]
    if learning.get("kd_schedule", "linear") == "constant":
        return float(start)
    return float(np.interp(progress, [0, 1], [start, end]))


def blend(logits, mask, guide, mix):
    p = logits.masked_fill(~mask, -torch.inf).softmax(-1)
    weight = mix * (guide.sum(-1, keepdim=True) > 0)
    return (1 - weight) * p + weight * guide


def distribution_stats(dist, mask):
    count = mask.sum(-1)
    return {
        "policy_entropy": (dist.entropy() / count.clamp_min(2).log()).numpy(),
        "hover_prob": dist.probs[:, 0].numpy(),
    }


def uniform_action(mask):
    """从当前合法动作均匀采样，作为低层策略的随机对照。"""
    valid = torch.as_tensor(mask)
    dist = Categorical(probs=valid.float())
    return dist.sample().numpy(), distribution_stats(dist, valid)


class IPPO(nn.Module):
    def __init__(self, world, kind):
        super().__init__()
        self.kind = kind
        self.l = world.c["learning"]
        n = world.n
        dim = world.observation(kind == "mrlmn").shape[1]
        self.actor = tower(n, dim, self.l["hidden"], len(world.moves))
        self.critic = tower(n, dim, self.l["hidden"], 1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.l["lr"][0])
        self.buffer = []
        self.action_mode = "sample"
        self.diagnostics = {}

    @torch.no_grad()
    def act(self, w, guide, mix, train=False):
        obs = torch.as_tensor(w.observation(self.kind == "mrlmn"))
        mask = torch.as_tensor(w.mask)
        guide = torch.as_tensor(guide, dtype=torch.float32)
        logits = self.actor(obs[:, None])[:, 0]
        probs = blend(logits, mask, guide, mix)
        dist = Categorical(probs=probs)
        # 训练始终采样。评估可另做确定性执行消融，不影响高层选择器。
        a = probs.argmax(-1) if not train and self.action_mode == "argmax" else dist.sample()
        if not train:
            self.diagnostics = distribution_stats(dist, mask)
            autonomous = logits.masked_fill(~mask, -torch.inf).argmax(-1)
            self.diagnostics["guide_changed_top"] = bool((probs.argmax(-1) != autonomous).any())
        if train:
            value = self.critic(obs[:, None])[:, 0, 0]
            labels = (
                w.labels(self.kind == "mrlmn")
                if self.kind not in ("ippo", "qippo")
                else np.full((w.n, 2), -1)
            )
            self.buffer.append(
                {
                    "obs": obs,
                    "mask": mask,
                    "guide": guide,
                    "mix": torch.tensor(float(mix)),
                    "a": a,
                    "logp": dist.log_prob(a),
                    "value": value,
                    "live": torch.as_tensor(w.alive),
                    "labels": torch.as_tensor(labels),
                }
            )
        return a.numpy()

    def record(self, reward, done):
        self.buffer[-1].update(
            reward=torch.as_tensor(reward, dtype=torch.float32), done=torch.tensor(float(done))
        )

    def update(self, progress):
        l = self.l
        lr = np.interp(progress, [0, 1], l["lr"])
        for group in self.optimizer.param_groups:
            group["lr"] = float(lr)
        kd = kd_weight(l, progress)
        data = {k: torch.stack([row[k] for row in self.buffer]) for k in self.buffer[0]}
        self.buffer.clear()
        adv = gae(data["reward"], data["value"], data["done"], l["gamma"], l["gae"])
        data["target"] = adv + data["value"]
        valid = data["live"].float()
        count = valid.sum(0).clamp_min(1)
        centered = adv - (adv * valid).sum(0) / count
        data["adv"] = centered / ((centered.square() * valid).sum(0) / count + 1e-8).sqrt()
        stats = []
        for _ in range(l["epochs"]):
            for batch in torch.randperm(len(adv)).split(l["batch"]):
                sample = {k: v[batch].transpose(0, 1) for k, v in data.items() if v.ndim > 1}
                logits = self.actor(sample["obs"])
                mask = sample["mask"]
                probs = blend(logits, mask, sample["guide"], data["mix"][batch][None, :, None])
                policy = Categorical(probs=probs)
                ratio = (policy.log_prob(sample["a"]) - sample["logp"]).exp()
                clipped = ratio.clamp(1 - l["clip"], 1 + l["clip"])
                gain = torch.minimum(ratio * sample["adv"], clipped * sample["adv"])
                val = (self.critic(sample["obs"]).squeeze(-1) - sample["target"]).square()
                logp = logits.masked_fill(~mask, -1e9).log_softmax(-1)
                distill = -(sample["guide"] * logp).sum(-1)
                labels = sample["labels"]
                bc = -(
                    logp.gather(-1, labels.clamp_min(0)) * (labels >= 0) * logp.new_tensor(l["bc"])
                ).sum(-1)
                loss = (
                    -gain + l["value"] * val - l["entropy"] * policy.entropy() + kd * distill + bc
                )
                live = sample["live"]
                obj = ((loss * live).sum(1) / live.sum(1).clamp_min(1)).sum()
                self.optimizer.zero_grad()
                obj.backward()
                nn.utils.clip_grad_norm_(self.parameters(), l["grad"], error_if_nonfinite=True)
                self.optimizer.step()
                stats.append(
                    [
                        obj.item(),
                        gain.mean().item(),
                        val.mean().item(),
                        distill.mean().item(),
                        bc.mean().item(),
                    ]
                )
        result = dict(
            zip(("loss", "gain", "value_mse", "kd", "bc"), np.mean(stats, axis=0), strict=True)
        )
        if self.kind in ("energy", "mrlmn"):
            result["kd_weight"] = kd
        return result


def summary(w):
    q = np.quantile(w.energy / w.c["capacity"], [0, 0.25, 0.5, 0.75, 1])
    stats = np.r_[
        q,
        w.wave,
        w.risk.max(),
        w.net.coverage,
        w.net.eta,
        w.slot / w.c["slots"],
        np.mean(w.boats[:, :2], 0) / np.asarray(w.c["upper"][:2]),
        np.std(w.boats[:, :2], 0) / np.asarray(w.c["upper"][:2]),
    ]
    if w.qos_planning:
        stats = np.r_[stats, w.demand / w.c["learning"]["ref_bps"], w.met, w.fill]
    return stats.astype("float32")


class Selector(nn.Module):
    """在线学习仅更新这两个网络。模型输出和低层网络均无反向传播。"""

    def __init__(self, c, low_kind="energy"):
        super().__init__()
        self.low_kind = low_kind
        self.qos = qos_planning(c, low_kind)
        l = c["learning"]
        h = l["high_hidden"]

        def mlp(d):
            return nn.Sequential(
                nn.Linear(d, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1)
            )

        state_dim, plan_dim = (17, 8) if self.qos else (14, 6)
        self.actor = mlp(state_dim + plan_dim)
        self.critic = mlp(state_dim)
        self.temp = l["temperature"]
        self.gamma = l["gamma"]
        self.grad = l["grad"]
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": l["actor_lr"]},
                {"params": self.critic.parameters(), "lr": l["critic_lr"]},
            ]
        )
        self.decisions = 0
        self.rng = torch.Generator().manual_seed(torch.initial_seed())

    def choose(self, w, plans):
        state = torch.as_tensor(summary(w))
        features = torch.as_tensor(np.stack([p.features for p in plans]), dtype=torch.float32)
        inp = torch.cat([state.expand(len(plans), -1), features], dim=1)
        dist = Categorical(logits=self.actor(inp).flatten() / self.temp)
        index = torch.multinomial(dist.probs, 1, generator=self.rng).squeeze(0)
        return (
            int(index),
            dist.log_prob(index),
            self.critic(state).squeeze(),
            dist.probs.detach().tolist(),
        )

    def update(self, decision, w, terminal):
        self.decisions += 1
        with torch.no_grad():
            v = 0.0 if terminal else self.critic(torch.as_tensor(summary(w))).squeeze()
            td = decision["total"] + self.gamma ** decision["steps"] * v - decision["value"]
        loss = -decision["logp"] * td - decision["value"] * td
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.grad, error_if_nonfinite=True)
        self.optimizer.step()
        return float(td)
