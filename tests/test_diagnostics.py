"""校验 S8 有可行接替方案。这里的定制路线仅用于测试，不参加算法对比。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from relay.experiment import episode, metrics
from relay.learning import IPPO
from relay.report import paired
from relay.scenarios import Trace, config
from relay.world import World


class FeasibilityCheck:
    def act(self, w, *args):
        # 仅针对默认合成布局的构造性例子。只读取当前可见信息。
        # U7、U8 跟随贪心动作，其余机保持位置，海况变差时 U5 补到骨干。
        a = np.zeros(w.n, int)
        a[6:8] = w.greedy()[6:8]
        if w.wave > 0.2:
            if w.x[4, 0] > 4300:
                a[4] = 2
            elif w.x[4, 1] < -1000:
                a[4] = 3
        return a


class DiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.c = config()

    def test_s8_trace(self):
        c = self.c
        tr = Trace(c, "S8", 300)
        np.testing.assert_equal(tr.wave, Trace(c, "S2", 300).wave)
        self.assertEqual(tr.energy[0], 0.6 * c["capacity"])
        self.assertFalse(tr.failed.any())
        np.testing.assert_equal(tr.boats[0], tr.boats[100])
        np.testing.assert_equal(np.diff(tr.boats[100:, :6, 1], axis=0), -25)
        np.testing.assert_equal(np.diff(tr.boats[100:, 6:, 1], axis=0), 25)
        c["slots"] = 500
        longer = Trace(c, "S8", 301, randomize=True)
        self.assertFalse(np.array_equal(tr.boats[0], longer.boats[0]))
        self.assertLessEqual(np.abs(longer.boats[:, :, 1]).max(), 6000)
        self.assertLessEqual(np.abs(np.diff(longer.boats[:, :, 1], axis=0)).max(), 25.00001)

    def test_s8_handover_is_possible(self):
        tr = Trace(self.c, "S8", 300)

        def run(method, agent=None):
            return metrics(*episode(self.c, tr, method, agent), self.c)

        hover = run("hover")
        greedy = run("greedy")
        check = run("feasibility", FeasibilityCheck())
        self.assertEqual(hover["first_loss_s"], 700)
        self.assertEqual(hover["u1_failure_s"], 700)
        self.assertFalse(hover["handover"])
        self.assertFalse(greedy["handover"])
        self.assertTrue(check["handover"])
        self.assertGreater(check["coverage"], 0.99)
        self.assertGreater(check["objective"], greedy["objective"])
        self.assertLess(check["loss_boat_seconds"], greedy["loss_boat_seconds"])

    def test_static_control_and_uniform(self):
        c = self.c
        c["slots"] = 20
        tr = Trace(c, "S0", 300, randomize=True)
        np.testing.assert_equal(tr.boats, Trace(c, "S0", 301).boats)
        r = metrics(*episode(c, tr, "greedy"), c)
        self.assertIsNone(r["first_loss_s"])
        self.assertEqual(r["move_count"], 25)
        self.assertEqual(r["last_move_slot"], 12)
        self.assertAlmostEqual(r["move_fraction"], 25 / (8 * 19))
        self.assertIsNone(r["policy_entropy"])
        torch.manual_seed(300)
        rows, events = episode(c, tr, "uniform")
        self.assertTrue((rows[-1]["actions"] == 0).all())
        r = metrics(rows, events, c)
        self.assertAlmostEqual(r["policy_entropy"], 1, places=5)
        self.assertEqual(r["guided_fraction"], 0)
        c["slots"] = 1
        single = metrics(*episode(c, Trace(c, "S0", 1), "hover"), c)
        self.assertIsNone(single["move_fraction"])

    def test_argmax_only_changes_evaluation(self):
        w = World(self.c, Trace(self.c, "S0", 300))
        p = IPPO(w, "ippo")
        p.action_mode = "argmax"
        guide = np.zeros(w.mask.shape)
        with torch.no_grad():
            for param in p.actor.parameters():
                param.zero_()
        torch.manual_seed(300)
        before = torch.get_rng_state()
        np.testing.assert_equal(p.act(w, guide, 0), 0)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        p.act(w, guide, 0, train=True)
        self.assertFalse(torch.equal(before, torch.get_rng_state()))

    def test_protocol_isolation(self):
        with TemporaryDirectory() as d:
            roots = []
            for mode in [None, "sample", "argmax"]:
                path = Path(d) / str(mode)
                path.mkdir()
                args = dict(randomize=False, measured=False)
                if mode:
                    args["action_mode"] = mode
                (path / "settings.json").write_text(json.dumps(dict(config=self.c, args=args)))
                (path / "summary.csv").write_text("scenario,seed,method\n")
                roots.append(path)
            self.assertFalse(paired(roots[:2]))
            with self.assertRaises(ValueError):
                paired(roots)
