import csv
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import fleet_roles as f
import fleet_update as u


def view(slot=32):
    return {
        "slot": slot,
        "nodes": [{"id": i, "alive": True} for i in range(1, 9)],
        "rescue": [{"id": 1}],
    }


class FleetTest(unittest.TestCase):
    def test_valid_roles(self):
        v = view()
        for val in ("RRBNSHHH", "RHBNSHHH"):
            self.assertEqual(f.parse(list(val), v), list(val))
        for bad in (
            "RRRNSBHH",
            "XRBNSHHH",
            "RBHHHHHH",
            "RRBNNHHH",
            "RRBNSHH",
            "HRBNSHHH",
        ):
            self.assertFalse(f.parse(list(bad), v))
        v["nodes"][-1]["alive"] = False
        self.assertTrue(f.parse(list("RRBNSHHX"), v))
        self.assertFalse(f.parse(list("RRBNSHHH"), v))
        self.assertFalse(f.parse([None] * 8, v))

    def test_period_and_event(self):
        alive = (True,) * 8
        last = {"slot": 32, "service": [1.0, 0.5], "alive": alive}
        hist = [{"slot": 42, "service": [1, 0.5]}]
        self.assertIsNone(f.reason("event", 42, 1, last, hist, alive))
        for mode in f.POLICIES:
            self.assertIsNone(f.reason(mode, 31, 0, None, hist, alive))
            self.assertEqual(f.reason(mode, 32, 0, None, hist, alive), "initial")
            self.assertIsNone(f.reason(mode, 122, 7, last, hist, alive))
        self.assertEqual(f.reason("periodic", 62, 1, last, hist, alive), "period")
        self.assertIsNone(f.reason("once", 62, 1, last, hist, alive))
        hist[0]["service"] = [0, 0]
        self.assertIsNone(f.reason("event", 41, 1, last, hist, alive))
        self.assertEqual(f.reason("event", 42, 1, last, hist, alive), "blackout")
        self.assertEqual(
            f.reason("event", 42, 1, last, hist, (False,) * 8), "node_exit"
        )
        hist[0]["service"] = [1, 0]
        self.assertEqual(f.reason("event", 42, 1, last, hist, alive), "met_drop")
        self.assertEqual(u.LIMIT, 78)

    def test_joint_priority_and_standby(self):
        opts = [[np.eye(8, dtype=int)[k]] * (k + 1) for k in range(3)]
        moves, ids = f.joint(opts, list("HBRRNSHH"), "periodic", SimpleNamespace(n=8))
        self.assertEqual(ids, [3, 2])
        self.assertEqual([np.count_nonzero(a) for a in moves], [2, 2, 1])
        self.assertEqual(
            f.joint(opts, list("HBRHNSHH"), "event", SimpleNamespace(n=8))[1], [3]
        )

    def test_actor_and_observations(self):
        f.torch.set_num_threads(1)
        w, _ = f.setup(3501, "T5")
        history = [
            {"N": np.zeros(3), "S": np.zeros(3), "source": None, "service": [1.0, 1.0]}
        ]
        info = f.snapshot(w, history, None, [])
        self.assertTrue(f.parse(f.rule(info), info))
        self.assertEqual(info["interferer_recent_xyz"], [])
        for key in ("seed", "trace", "T5", "actual", "source_velocity", "future"):
            self.assertNotIn(key, json.dumps(info))
        self.assertEqual(list(f.actor(11).actor.weight.shape), [1, 6])

    def test_cache_budget(self):
        with (
            TemporaryDirectory() as temp,
            patch.dict(os.environ, {"TONGJI_API_KEY": "fake-test-key"}),
        ):
            a = SimpleNamespace(
                out=Path(temp),
                model="GLM-5.3-Flash",
                effort="low",
                max_tokens=4096,
                timeout=120,
                max_calls=1,
            )
            remote = u.Remote(a)
            j = f.SCENARIOS[0]
            with patch.object(
                u.io,
                "query",
                return_value=(list("RRBNSHHH"), {"status": "ok", "seconds": 1}),
            ) as post:
                for m in u.LIVE:
                    self.assertEqual(remote.ask(j, m, view())["status"], "ok")
                self.assertEqual(post.call_count, 1)
                with self.assertRaises(u.Pause):
                    remote.ask(j, "llm_event", view(50))
                self.assertNotIn(
                    "fake-test-key", next(remote.root.glob("*.json")).read_text()
                )
            a.max_calls = 2
            with (
                patch.object(u.io, "query", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                remote.ask(j, "llm_event", view(50))
            with patch.object(u.io, "query") as post:
                self.assertEqual(
                    u.Remote(a).ask(j, "llm_event", view(50))["status"], "unknown"
                )
                post.assert_not_called()

    def test_closed_loop_delay_and_fallback(self):
        f.torch.set_num_threads(1)
        a = f.actor(11)
        setup = f.setup

        def short(seed, case):
            w, g = setup(seed, case)
            w.c["slots"] = 42
            return w, g

        def reply(seconds):
            return lambda v: {"status": "ok", "seconds": seconds, "roles": f.rule(v)}

        with patch.object(f, "setup", side_effect=short):
            ontime = f.episode(3501, "T5", a, "once", reply(10))
            late = f.episode(3501, "T5", a, "once", reply(10.01))
            baseline = f.episode(3501, "T5", a, "sinr2")
            self.assertEqual(ontime["role_steps"], 9)
            self.assertEqual(late["role_steps"], 0)
            self.assertTrue(ontime["events"][0]["applied"])
            self.assertFalse(late["events"][0]["applied"])
            self.assertEqual(late["metrics"], baseline["metrics"])

    def test_complete_pairs_only(self):
        job = f.SCENARIOS[0]
        methods = u.RULES + u.LIVE
        with TemporaryDirectory() as temp, patch.object(f, "SCENARIOS", [job]):
            root = Path(temp)
            for i, m in enumerate(methods):
                u.io.save(
                    u.path(root, job, m),
                    {
                        "env": job[0],
                        "case": job[1],
                        "train": job[2],
                        "method": m,
                        "events": [],
                        "rescues": [],
                        "guided_steps": 0,
                        "dual_steps": 0,
                        "role_steps": 0,
                        "metrics": {
                            "met_pct": 10 * i,
                            "lost_boat_s": 100 - i,
                            "blackout_s": 0,
                            "energy_kj": 0,
                        },
                    },
                )
                if i == len(methods) - 2:
                    u.report(root, methods)
                    self.assertFalse((root / "summary.csv").exists())
            u.report(root, methods)

            def read(name):
                with (root / (name + ".csv")).open(
                    encoding="utf-8-sig", newline=""
                ) as fh:
                    return list(csv.DictReader(fh))

            self.assertEqual(len(read("effects")), 11)
            for row in read("paired"):
                self.assertEqual(int(row["event_minus_periodic_lost_boat_s"]), -1)
                self.assertEqual(int(row["event_minus_periodic_met_pct"]), 10)
            for row in read("effects"):
                if row["control"].startswith("rule_"):
                    self.assertEqual(int(row["delta_lost_boat_s"]), -3)
                    self.assertEqual(int(row["delta_met_pct"]), 30)
