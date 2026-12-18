import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from relay.__main__ import write_csv
from relay.experiment import episode
from relay.online import Trigger
from relay.report import METRICS, read, summary
from relay.scenarios import Trace, config
from relay.world import World


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        self.c = config()

    def test_battery_trigger_only(self):
        w = World(self.c, Trace(self.c, "S0", 0))
        normal = Trigger(self.c)
        self.c["planner"] = dict(self.c["planner"], trigger_battery_only=True)
        battery = Trigger(self.c)
        for t in (normal, battery):
            self.assertEqual(t.check(w, None), ["initial"])
        w.slot = 6
        w.energy[0] = self.c["critical"] + 10 * self.c["dt"] * self.c["hover_w"]
        w.refresh()
        self.assertEqual(w.net.impact[0], 0)
        self.assertEqual(normal.check(w, None), [])
        self.assertEqual(battery.check(w, None), ["risk"])

    def test_external_trace(self):
        tr = Trace(self.c, "S2", 2)
        tr.failed[1, 0] = True
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            data = {key: getattr(tr, key).tolist() for key in ("energy", "wave", "boats", "failed")}
            path.write_text(json.dumps(data), encoding="utf8")
            loaded = Trace(self.c, "S0", 0, trace=path)
            self.assertEqual(loaded.source, "external")
            np.testing.assert_equal(loaded.wave, tr.wave)
            self.assertTrue(loaded.failed[1:, 0].all())
            data["wave"].pop()
            path.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                Trace(self.c, "S0", 0, trace=path)

    def test_causal_greedy(self):
        a, b = Trace(self.c, "S0", 1), Trace(self.c, "S2", 2)
        b.wave[1:] = 0.6
        b.boats[1:, :, 0] += 1000
        np.testing.assert_equal(World(self.c, a).greedy(), World(self.c, b).greedy())

    def test_pairing_and_seeds(self):
        self.c["slots"] = 3
        rows, _ = episode(self.c, Trace(self.c, "S0", 3), "hover")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = {"config": self.c, "args": {"randomize": False, "measured": False}}
            (root / "settings.json").write_text(json.dumps(settings), encoding="utf8")
            from relay.experiment import metrics

            result = metrics(rows, [], self.c)
            sample = {key: result[key] for key in METRICS}
            sample.update(
                scenario="S0",
                seed=3,
                train_seed=1,
                teacher="rule",
                trace="same",
                low_sha="low",
                selector_sha="selector",
                backend="rule",
                model="",
                selector_backend="rule",
            )
            one, two = [dict(sample, method=m) for m in ["memory", "online"]]
            write_csv(root / "summary.csv", [one, two])
            target = root / "paired.csv"
            summary([root], target)
            self.assertEqual(read(target)[0]["ci_low"], "")
            self.assertEqual(float(read(target)[0]["mean_difference"]), 0.0)
            two["trace"] = "different"
            write_csv(root / "summary.csv", [one, two])
            with self.assertRaises(ValueError):
                summary([root], target)
