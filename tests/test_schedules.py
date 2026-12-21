"""离线蒸馏、低层绑定与在线混合是独立的实验变量。"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from relay.__main__ import load_model, make_policy, write_csv
from relay.learning import Selector, kd_weight
from relay.online import Controller, guide_weight
from relay.plans import current, verify
from relay.provider import Provider
from relay.report import METRICS, paired
from relay.scenarios import Trace, config
from relay.world import World


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.c = config()
        self.w = World(self.c, Trace(self.c, "S0", 300))

    def test_constant_and_decay_are_independent(self):
        learning, p = self.c["learning"], self.c["planner"]
        self.assertEqual(kd_weight(learning, 1), 0.1)
        learning["kd_schedule"] = "constant"
        self.assertEqual([kd_weight(learning, t) for t in (0, 0.5, 1)], [0.5] * 3)
        self.assertAlmostEqual(guide_weight(p, 60), 0.3 / np.e)
        p["mix_schedule"] = "constant"
        self.assertEqual(guide_weight(p, 59), 0.3)

    def test_constant_mix_still_expires(self):
        p = self.c["planner"]
        p.update(mix_schedule="constant", budget=0)
        ctrl = Controller(self.c, "event", Provider("rule"), Selector(self.c))
        self.w.slot = 10
        ctrl.active = dict(start=1, steps=0, plan=current(self.w))
        self.assertEqual(ctrl.advise(self.w)[1], 0)
        ctrl.active["plan"] = verify(self.w, dict(xyz=self.w.x.tolist()))
        self.assertEqual(ctrl.advise(self.w)[1], 0.3)
        self.w.slot = 1 + p["horizon"]
        self.assertEqual(ctrl.advise(self.w)[1], 0)
        self.assertIsNone(ctrl.active)

    def test_binding_and_pairing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "mrlmn.pt"
            model = make_policy(self.w, "mrlmn")
            torch.save(dict(kind="mrlmn", state=model.state_dict(), origin={}), path)
            with self.assertRaisesRegex(ValueError, "energy"):
                load_model(path, make_policy(self.w, "energy"), "energy")
            args = dict(low_kind="mrlmn", randomize=False, measured=False)
            (root / "settings.json").write_text(json.dumps(dict(config=self.c, args=args)))
            common = dict.fromkeys(METRICS, 0)
            common.update(
                scenario="S0",
                seed=300,
                train_seed=11,
                trace="same",
                teacher="rule",
                low_sha="x",
                backend="rule",
                model="",
                selector_backend="rule",
                kd_schedule="constant",
            )
            rows = [
                dict(common, method="periodic"),
                dict(common, method="mrlmn"),
                dict(common, method="energy", low_sha="other"),
            ]
            write_csv(root / "summary.csv", rows)
            (key,) = paired([root])
            self.assertEqual(key[1], "periodic-mrlmn")
            rows[1]["low_sha"] = "other"
            write_csv(root / "summary.csv", rows)
            with self.assertRaises(ValueError):
                paired([root])
