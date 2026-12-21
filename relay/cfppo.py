"""带单步动作反事实的集中式 PPO。只使用当前状态和已知物理模型。"""

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .learning import gae
from .qos import candidates


class CounterfactualPPO(nn.Module):
    def __init__(self, world):
        super().__init__()
        self.l = world.c["learning"]
        self.kind = "cfppo"
        self.action_mode = "sample"
        self.diagnostics = {}
        self.actor = nn.Linear(6, 1, bias=False)
        nn.init.zeros_(self.actor.weight)
        self.critic = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 1))
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": self.l.get("cf_lr", 0.01)},
                {"params": self.critic.parameters(), "lr": self.l["lr"][0]},
            ]
        )
        self.buffer = []

    @torch.no_grad()
    def act(self, w, guide, mix, train=False):
        actions, values = candidates(w)
        # asinh 在零附近保留小差别，在远端压缩断链造成的跳变。
        delta = torch.as_tensor(values - values[0], dtype=torch.float32)
        x = torch.asinh(1000 * delta)
        dist = Categorical(logits=self.actor(x).flatten())
        idx = dist.sample() if train or self.action_mode == "sample" else dist.logits.argmax()
        if train:
            state = torch.as_tensor(values[0], dtype=torch.float32)
            self.buffer.append(
                dict(
                    x=x,
                    state=state,
                    a=idx,
                    old=dist.logits,
                    value=self.critic(state).squeeze(),
                    gain=torch.asinh(1000 * delta.sum(-1)),
                )
            )
        else:
            self.diagnostics = {
                "joint_entropy": float(dist.entropy() / np.log(len(actions)))
                if len(actions) > 1
                else None,
                "hover_prob": dist.probs.numpy() @ (actions == 0),
            }
        return actions[int(idx)]

    def record(self, reward, done):
        self.buffer[-1].update(reward=torch.tensor(float(reward)), done=torch.tensor(float(done)))

    def update(self, progress):
        from torch.nn.utils.rnn import pad_sequence

        l = self.l
        data = self.buffer
        self.buffer = []

        def stack(key):
            return torch.stack([r[key] for r in data])

        def pad(key, fill=0.0):
            return pad_sequence([r[key] for r in data], batch_first=True, padding_value=fill)

        old = pad("old", -1e9)
        valid = old > -1e9
        x, state, a = pad("x"), stack("state"), stack("a")
        gain = pad("gain")
        prob = old.exp()
        # 额外的全动作期望梯度，以旧策略期望增益为基线。
        local = gain - (gain * prob).sum(-1, keepdim=True)
        value = stack("value")
        adv = gae(stack("reward"), value, stack("done"), l["gamma"], l["gae"])
        target = adv + value
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
        stats = []
        for _ in range(l["epochs"]):
            for b in torch.randperm(len(data)).split(l["batch"]):
                logits = self.actor(x[b]).squeeze(-1).masked_fill(~valid[b], -1e9)
                dist = Categorical(logits=logits)
                ratio = (dist.logits - old[b]).exp()
                clip = ratio.clamp(1 - l["clip"], 1 + l["clip"])

                def surrogate(weight):
                    return torch.minimum(ratio * weight, clip * weight)

                sampled = surrogate(adv[b, None]).gather(1, a[b, None]).squeeze(-1)
                exact = (prob[b] * surrogate(local[b])).sum(-1)
                vloss = (self.critic(state[b]).squeeze(-1) - target[b]).square()
                loss = (l["value"] * vloss - sampled - exact - l["entropy"] * dist.entropy()).mean()
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), l["grad"], error_if_nonfinite=True)
                self.optimizer.step()
                # 每个特征均已统一为越大越好，用投影避免学到奖励失联的符号。
                with torch.no_grad():
                    self.actor.weight.clamp_(min=0)
                stats.append(loss.item())
        return {
            "loss": float(np.mean(stats)),
            "action_weights": self.actor.weight.detach().flatten().tolist(),
        }
