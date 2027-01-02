import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import formal_analysis as a
import formal_run as r
from formal_learned import CentralValue


class FormalTest(unittest.TestCase):
    def test_design(self):
        with patch.object(r.io, "query") as q:
            r.main([])
            q.assert_not_called()
        self.assertEqual(len(r.JOBS), 60)
        self.assertEqual(r.LIMIT, 870)
        self.assertEqual(len({j[0] for j in r.JOBS}), 30)
        self.assertEqual(len(a.GROUPS), 13)
        self.assertFalse(set(r.plan.FLEET) & set(r.plan.T7))

    def test_stats(self):
        idx = a.draws([11, 31, 51] * 10)
        self.assertEqual(idx.shape, (10000, 30))
        self.assertTrue((idx[:, :10] % 3 == 0).all())
        x = a.contrast(np.zeros(30), idx, False)
        self.assertEqual((x["ties"], x["sign_p"]), (30, 1))
        x = a.contrast([-1] * 30, idx, False)
        self.assertEqual(x["wins"], 30)
        self.assertEqual(x["ci_high"], -1)
        tests = [
            {
                "study": s,
                "control": m,
                "case": "all",
                "metric": "lost_boat_s",
                "sign_p": p,
            }
            for (s, m), p in zip(a.PRIMARY, [0.001, 0.02, 0.03], strict=True)
        ]
        a.holm(tests)
        self.assertEqual([d["holm_p"] for d in tests], [0.003, 0.04, 0.04])

    def test_critic(self):
        x = torch.rand(8, 7, 5, requires_grad=True)
        y = CentralValue(8, 5, 16)(x)
        self.assertEqual(y.shape, (8, 7, 1))
        self.assertTrue(torch.equal(y[0], y[-1]))
        y[0].sum().backward()
        self.assertTrue(torch.all(x.grad.abs().sum((1, 2)) > 0))

    def test_mock_schedule(self):
        def mock(body, n, timeout, parse, invalid):
            v = json.loads(body["messages"][1]["content"])
            val = [r.cue.choose(v, False)] if n == 1 else list("RBNSHHHH")
            return parse(val, n), {"status": "ok", "seconds": 1}

        def flight(seed, case, agent, mode, planner):
            v = {"nodes": [{"id": i, "alive": True} for i in range(1, 9)], "rescue": []}
            events = []
            for slot in [32] if mode == "once" else [32, 62]:
                z = planner({**v, "slot": slot})
                events.append(
                    dict(**z, slot=slot, cause="test", changed=True, applied=True)
                )
            return {
                "events": events,
                "metrics": {
                    "lost_boat_s": 0,
                    "met_pct": 0,
                    "met_boat_s": 0,
                    "blackout_s": 0,
                    "energy_kj": 0,
                },
                "rescues": [],
                "dual_steps": 0,
                "guided_steps": 0,
                "role_steps": 0,
            }

        with (
            TemporaryDirectory() as tmp,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
            patch.dict(os.environ, {"TONGJI_API_KEY": "test-placeholder"}),
            patch.object(r.io, "query", side_effect=mock) as q,
            patch.object(r.f, "actor", return_value=None),
            patch.object(r.f, "episode", side_effect=flight),
        ):
            args = ["--live", "--out", tmp, "--max-calls"]
            r.main(args + ["3"])
            self.assertEqual(q.call_count, 3)
            r.main(args + ["90"])
            self.assertEqual(q.call_count, 90)
            with self.assertRaises(SystemExit):
                r.main(args + ["91"])
            self.assertEqual(q.call_count, 91)
            r.main(args + ["870"])
            r.main(["--report", "--out", tmp])
            self.assertEqual(q.call_count, 270)
            out = Path(tmp)
            self.assertTrue(r.io.read(out / "progress.json")["complete"])
            self.assertEqual(len(a.read(out / "online.csv")), 180)
            self.assertEqual(len(a.read(out / "requests.csv")), 180)
            self.assertEqual(len(a.read(out / "notices.csv")), 90)
            if (out / "analysis").exists():
                self.assertEqual(len(a.read(out / "analysis/fleet.csv")), 780)
