"""接口测试只使用由 S0 坐标生成的本地协议夹具，禁止联网。"""

import json
import os
import unittest
from unittest.mock import patch

import numpy as np
import torch

from relay.experiment import episode
from relay.learning import IPPO, Selector, blend, gae
from relay.online import Controller, Trigger
from relay.plans import eligible, teacher, verify
from relay.provider import ENDPOINT, Provider
from relay.scenarios import Trace, config
from relay.world import World

torch.set_num_threads(1)


class TestController(unittest.TestCase):
    def setUp(self):
        self.c = config()
        self.p = self.c["planner"]
        self.t = Trace(self.c, "S0", 1)
        self.w = World(self.c, self.t)
        self.raw = {"name": "test-current", "xyz": self.w.x.tolist()}
        torch.manual_seed(3)

    def test_matching_and_masked_targets(self):
        self.raw["xyz"].reverse()
        plan = verify(self.w, self.raw)
        self.assertIsNotNone(plan)
        np.testing.assert_equal(plan.target, self.w.x)
        np.testing.assert_equal(teacher(self.w, plan)[:, 0], np.ones(8))
        self.raw["xyz"][1] = self.raw["xyz"][2]
        self.assertIsNone(verify(self.w, self.raw))
        self.assertIsNone(verify(self.w, {"xyz": [[0, 0, float("nan")]] * 8}))
        self.assertIsNone(verify(self.w, {}))
        self.w.energy[0] = self.c["critical"] + 1
        self.w.refresh()
        self.assertFalse(eligible(self.w)[0])

    def test_masks_are_respected_in_sampling(self):
        mask = torch.as_tensor([[True, False, True]])
        policy = blend(torch.zeros((1, 3)), mask, torch.tensor([[0.0, 0.0, 1.0]]), 0.3)
        torch.testing.assert_close(policy, torch.tensor([[0.35, 0, 0.65]]))

    def test_gae_stops_at_terminal(self):
        v = torch.zeros((4, 1))
        ret = gae(torch.ones_like(v), v, torch.tensor([0, 1, 0, 1]), 1, 1)
        torch.testing.assert_close(ret[:, 0], torch.tensor([2.0, 1.0, 2.0, 1.0]))

    def test_trigger_and_cooldown(self):
        w = self.w
        trig = Trigger(self.c)
        self.assertEqual(trig.check(w, None), ["initial"])
        w.wave = 0.6
        w.slot = 5
        self.assertFalse(trig.check(w, 1.0))
        w.slot = 6
        self.assertIn("sea", trig.check(w, 1.0))
        w.slot = 7
        w.alive = w.alive.copy()
        w.alive[1] = False
        self.assertEqual(trig.check(w, 1.0), ["failure"])
        w.slot = 12
        w.risk[0] = 0.7
        self.assertIn("risk", trig.check(w, 1.0))
        w.slot = 18
        self.assertFalse(trig.check(w, 1.0))

    def test_timeout_and_budget(self):
        self.c["slots"] = 15
        self.p.update(delay=8, timeout=6, budget=1)
        agent = IPPO(self.w, "energy")
        rows, events = episode(self.c, self.t, "online", agent, Selector(self.c), Provider("rule"))
        self.assertEqual([e["kind"] for e in events], ["request", "response"])
        self.assertEqual(events[1]["status"], "timeout")
        self.assertTrue(all(row["mix"] == 0 for row in rows))

    def test_reward_attribution(self):
        self.c["slots"] = 19
        self.p.update(period=5, budget=2)
        rows, events = episode(
            self.c, self.t, "periodic", IPPO(self.w, "energy"), Selector(self.c), Provider("rule")
        )
        feedback = [e for e in events if e["kind"] == "feedback"]
        self.assertEqual([(e["start"], e["end"]) for e in feedback], [(3, 7), (8, 19)])
        self.assertAlmostEqual(feedback[0]["discounted"], sum(r["objective"] for r in rows[2:7]))
        self.assertTrue(all(e["td"] is None for e in feedback))

    def test_online_learning_and_memory(self):
        self.c["slots"] = 25
        self.p.update(max_gap=5)
        net = Selector(self.c)
        before = [p.clone() for p in net.actor.parameters()]
        rows, events = episode(
            self.c, self.t, "online", IPPO(self.w, "energy"), net, Provider("rule")
        )
        self.assertTrue(any(e.get("memories", 0) > 0 for e in events))
        self.assertTrue(
            any(not torch.equal(a, b) for a, b in zip(before, net.actor.parameters(), strict=True))
        )
        self.assertTrue(any(e.get("td") is not None for e in events))
        self.assertTrue(all(r["active_from"] is None for r in rows[:2]))

    def test_ippo_update_is_finite(self):
        self.c["slots"] = 10
        learner = IPPO(self.w, "energy")
        before = learner.actor[0].weight.detach().clone()
        episode(self.c, self.t, "energy", learner, provider=Provider("rule"), training=True)
        result = learner.update(0)
        self.assertTrue(all(np.isfinite(v) for v in result.values()))
        self.assertFalse(torch.equal(before, learner.actor[0].weight))
        self.assertEqual(len(learner.buffer), 0)

    @patch.dict(os.environ, {}, clear=True)
    def test_api_is_opt_in(self):
        with self.assertRaises(ValueError):
            Provider("tongji", "test", 1)
        with self.assertRaises(ValueError):
            Provider("tongji", "test", 0)

    @patch.dict(os.environ, {"TONGJI_API_KEY": "unit-test-only"})
    @patch("relay.provider.request.build_opener")
    def test_local_protocol_fixture_and_limit(self, opener):
        msg = {"content": json.dumps({"plans": [self.raw]})}
        opened = opener.return_value.open
        opened.return_value.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": msg}]}
        ).encode()
        api = Provider("tongji", "test-model", 1)
        plans, meta = api.query(self.w, [])
        req = opened.call_args.args[0]
        self.assertEqual(req.full_url, ENDPOINT)
        self.assertNotIn(os.environ["TONGJI_API_KEY"], json.dumps(meta))
        self.assertEqual(plans, [self.raw])
        with self.assertRaises(RuntimeError):
            api.query(self.w, [])
        self.assertEqual(opened.call_count, 1)

    def test_outage_prevents_requests(self):
        self.w.outage = True
        ctrl = Controller(self.c, "event", Provider("rule"), Selector(self.c))
        _, mix = ctrl.advise(self.w)
        self.assertEqual(mix, 0)
        self.assertFalse(ctrl.events)
