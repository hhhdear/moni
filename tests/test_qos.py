"""压力场景、共享链路容量、训练奖励和无教师控制的回归测试。"""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from relay.cfppo import CounterfactualPPO
from relay.experiment import episode, metrics
from relay.learning import IPPO
from relay.qos import candidates, difference, fair_rates, service
from relay.scenarios import Trace, config, reference
from relay.stress import summarize
from relay.world import World


class TestQoS(unittest.TestCase):
    def setUp(self):
        self.c = config()
        torch.manual_seed(11)
        torch.set_num_threads(1)

    def world(self, scenario):
        return World(self.c, Trace(self.c, scenario, 300))

    def test_equal_share_and_disconnected(self):
        # 两个源在节点 2 汇合，第三条流的接入先受限，第四条流无路径。
        rates = fair_rates(
            np.array([[0, 0, 1, -1]]),
            np.array([[2, 2, 3]]),
            np.array([[10.0, 10.0, 1.0, 0.0]]),
            np.array([[8.0, 10.0, 9.0]]),
        )
        np.testing.assert_array_equal(rates, [[3.0, 3.0, 1.0, 0.0]])
        hit, fill = service(rates, 3.0)
        self.assertEqual(hit[0], 0.5)
        self.assertAlmostEqual(fill[0], 7 / 12)
        self.assertEqual(service(rates, 0.0)[0][0], 0.75)

    def test_no_cross_scenario_leakage(self):
        base = self.world("S0")
        d, loss = reference(self.c)
        self.assertGreater(d, base.shared.max())
        np.testing.assert_allclose(base.shared, base.net.bottleneck / 12)
        for scenario, parent in [("S9", "S5"), ("S10", "S7"), ("S11", "S8")]:
            tr = Trace(self.c, scenario, 300, True)
            old = Trace(self.c, parent, 300, True)
            for field in ("energy", "boats", "wave", "failed", "outage"):
                np.testing.assert_array_equal(getattr(tr, field), getattr(old, field))
        severe = self.world("S10")
        self.assertEqual(severe.net.coverage, 0)
        self.assertEqual(severe.trace.ship_loss_db, loss)
        self.assertNotIn("ship_loss_db", self.c)
        self.assertEqual(self.world("S0").net.coverage, 1)
        self.c.update(demand_mbps=5.0, ship_loss_db=0.0)
        self.assertEqual(self.world("S10").demand, 5e6)
        self.assertEqual(self.world("S10").net.coverage, 1)

    def test_feasible_stress_and_predictions(self):
        for scenario in ["S9", "S10"]:
            w = self.world(scenario)
            self.assertEqual(w.met, 0)
            actions, score = candidates(w)
            move = actions[score.sum(-1).argmax()]
            self.assertEqual(np.count_nonzero(move), 1)
            self.assertTrue(w.mask[np.arange(w.n), move].all())
            # 冻结一个时隙的外部输入。实际执行必须重现批量试算的服务与费用。
            w.trace.boats[1] = w.boats
            row = w.step(move)
            self.assertEqual(w.met, 1.0)
            value = (
                w.net.reward(self.c)
                - self.c["weights"][2] * row["used_j"].mean() / self.c["capacity"]
            )
            if w.demand:
                value += 0.5 * (w.met + w.fill)
            self.assertAlmostEqual(value, score.sum(-1).max())

    def test_causal_differences(self):
        w = self.world("S9")
        a, x = candidates(w)
        w.trace.boats[1:, :] *= 0.5
        w.trace.wave[1:] = 1.0
        w.trace.failed[1:] = True
        np.testing.assert_array_equal(x, candidates(w)[1])
        move = a[x.sum(-1).argmax()]
        credit = difference(w, move)
        np.testing.assert_allclose(credit[move == 0], 0)
        self.assertGreater(credit[move != 0][0], 0)
        w.outage = True
        np.testing.assert_array_equal(candidates(w)[0], np.zeros((1, w.n)))

    def test_no_teacher_update_and_terminal(self):
        self.c["slots"] = 10
        for kind in ("cfppo", "qippo"):
            w = self.world("S9")
            agent = CounterfactualPPO(w) if kind == "cfppo" else IPPO(w, kind)
            before = [p.detach().clone() for p in agent.actor.parameters()]
            with patch("relay.experiment.Offline", side_effect=AssertionError("禁止教师调用")):
                rows, events = episode(self.c, w.trace, kind, agent, training=True)
                self.assertFalse(events)
                self.assertEqual(metrics(rows, events, self.c)["requests"], 0)
                np.testing.assert_array_equal(rows[-1]["actions"], 0)
                self.assertTrue(np.isfinite(agent.update(0)["loss"]))
            self.assertTrue(
                any(not torch.equal(a, b) for a, b in zip(before, agent.actor.parameters()))
            )
            agent.action_mode = "argmax"
            with patch.object(World, "greedy", side_effect=AssertionError("不可调用原贪心")):
                rows, _ = episode(self.c, w.trace, kind, agent)
            if kind == "cfppo":
                self.assertTrue(all(np.count_nonzero(r["actions"]) <= 1 for r in rows))
                self.assertTrue((agent.actor.weight >= 0).all())

    def test_pairing_rejects_mismatched_pressure(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with (root / "summary.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerows(
                    [
                        ["scenario", "seed", "train_seed", "method", "trace"],
                        ["S9", 300, "", "hover", "a"],
                        ["S9", 300, 11, "cfppo", "b"],
                    ]
                )
            with self.assertRaisesRegex(ValueError, "不同轨迹"):
                summarize([root], root / "comparison.csv")
