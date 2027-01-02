import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import replicate_roles as r


class ReplicationTest(unittest.TestCase):
    def test_controls(self):
        rows = r.io.read(r.c.TABLE)
        self.assertEqual(len(r.index(rows)), 36)
        with self.assertRaises(ValueError):
            r.index(rows[:-1] + rows[:1])
        for row in rows:
            self.assertAlmostEqual(row["met_pct"], row["met_boat_s"] / 144)
            self.assertLessEqual(row["lost_boat_s"] + row["met_boat_s"], 14400)
        self.assertEqual(r.LIMIT, 87)

    def test_seed_not_trajectory(self):
        data = {}
        for j in r.JOBS:
            for m in r.METHODS:
                data[(*j, m)] = dict.fromkeys(r.KEYS, 0)
            data[(*j, "llm_event")]["lost_boat_s"] = {3701: -60, 3702: 10, 3703: 0}[
                j[0]
            ]
        pairs, stats = r.paired(data)
        self.assertEqual(len(pairs), 48)
        for row in stats:
            self.assertEqual(row["leave_one_out_max"], 5)
            self.assertEqual(row["leave_one_out_min"], -30)
            self.assertEqual(row["wins"], 1)
            self.assertEqual(row["ties"], 1)

    def test_resume(self):
        def fake(body, n, timeout, parse, invalid):
            v = json.loads(body["messages"][1]["content"])
            raw = [r.cue.choose(v, False)] if n == 1 else list("RBNSHHHH")
            return parse(raw, n), {"status": "ok", "seconds": 1}

        def episode(seed, case, agent, mode, planner):
            v = {
                "slot": 32,
                "nodes": [{"id": i, "alive": True} for i in range(1, 9)],
                "rescue": [],
            }
            events = [
                dict(**planner(v), slot=32, cause="initial", applied=True, changed=True)
            ]
            return {
                "events": events,
                "rescues": [],
                "role_steps": 1,
                "dual_steps": 0,
                "guided_steps": 0,
                "metrics": {
                    "met_pct": 0,
                    "lost_boat_s": 0,
                    "blackout_s": 0,
                    "energy_kj": 0,
                },
            }

        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"TONGJI_API_KEY": "mock"}),
            patch.object(r.io, "query", side_effect=fake) as query,
            patch.object(r.f, "episode", side_effect=episode),
            patch.object(r.f, "actor", return_value=None),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            args = ["--out", tmp, "--live", "--max-calls"]
            r.main(["--out", tmp])
            query.assert_not_called()
            for limit in (3, 10):
                with self.assertRaises(SystemExit):
                    r.main(args + [str(limit)])
                self.assertEqual(query.call_count, limit)
            r.main(args + ["87"])
            r.main(args + ["87"])
            r.main(["--report", "--out", tmp])
            self.assertEqual(query.call_count, 15)
            progress = r.io.read(Path(tmp) / "fleet/progress.json")
            self.assertEqual(progress["episodes"], 54)
            self.assertTrue(progress["complete"])
