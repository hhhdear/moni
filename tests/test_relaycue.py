import csv
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import relaycue_pilot as p
import relief_scene as s


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as h:
        return list(csv.DictReader(h))


class TestRelayCue(unittest.TestCase):
    def setUp(self):
        self.v = p.io.read(s.ROOT / "views.json")

    def test_physical_twins(self):
        for seed in s.SEEDS:
            (x, j, ids, wx), (y, k, other, wy) = [s.setup(seed, c) for c in s.CASES]
            self.assertEqual((j, ids), (k, other))
            self.assertTrue(np.array_equal(x.x, y.x))
            for key in ("boats", "energy", "outage", "wave"):
                np.testing.assert_array_equal(
                    getattr(x.trace, key), getattr(y.trace, key)
                )
            np.testing.assert_array_equal(x.source[2], y.source[2])
            np.testing.assert_array_equal(
                x.trace.failed[: s.START - 1], y.trace.failed[: s.START - 1]
            )
            self.assertTrue(x.trace.failed[s.START - 1 : s.END - 1, j].all())
            self.assertFalse(x.trace.failed[s.END - 1, j])
            self.assertEqual(wx[ids[0]], wy[ids[1]])
            self.assertEqual(wx[ids[1]], wy[ids[0]])
            a, b = [self.v[f"{seed}_{c}"] for c in s.CASES]
            self.assertEqual(s.masked(a), s.masked(b))
            self.assertNotEqual(p.choose(a, True), p.choose(b, True))
            self.assertEqual(p.choose(a, False), p.choose(b, False))
            for key in [
                "T7N",
                "T7S",
                "lost_boat_s",
                "handover_lost",
                "actual",
                "seed",
                "future",
            ]:
                self.assertNotIn(key, json.dumps(a))

    def test_metrics(self):
        rows = p.read_branches(s.ROOT / "branches.csv")
        self.assertEqual(len(rows), 48)
        for (name, timing, ident), row in rows.items():
            self.assertLessEqual(int(row["handover_lost"]), 3600)
            self.assertLessEqual(int(row["peak_moves"]), 2)
            if ident:
                self.assertIn(ident, p.options(self.v[name]))
                if row["first_move"]:
                    self.assertGreaterEqual(
                        int(row["first_move"]), s.TIMES[timing] + s.f.DELAY
                    )
            else:
                self.assertIn(timing, ["repeat", "sinr2"])

    def test_ids(self):
        v = next(iter(self.v.values()))
        k = p.options(v)[0]
        self.assertEqual(p.parse([k], v), [k])
        for z in ([], [True], [None], ["a"], [k, k], [0], [k + 0.0], None):
            self.assertFalse(p.parse(z, v))

    def test_no_api(self):
        with (
            TemporaryDirectory() as root,
            patch.object(p.io, "query") as query,
            redirect_stdout(io.StringIO()),
        ):
            p.main(["--out", root])
            query.assert_not_called()
            self.assertEqual(len(table(Path(root) / "scores.csv")), 36)
            self.assertEqual(len(table(Path(root) / "summary.csv")), 6)

    def test_live_budget_resume_and_timeout(self):
        def fake(payload, count, timeout, parse, invalid):
            v = json.loads(payload["messages"][1]["content"])
            key = p.choose(v, "survey_radio_silence" in v["standby_options"][0])
            return parse([key], 1), {
                "status": "ok",
                "seconds": 10.01 if post.call_count == 1 else 1,
            }

        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, {"TONGJI_API_KEY": "unit-test-only"}),
            patch.object(p.io, "query", side_effect=fake) as post,
            redirect_stdout(io.StringIO()),
        ):
            args = ["--out", root, "--live", "--max-calls"]
            r = Path(root)
            p.main(args + ["3"])
            self.assertEqual(post.call_count, 3)
            self.assertEqual(len(table(r / "paired.csv")), 18)
            p.main(args + ["9"])
            p.main(args + ["9"])
            self.assertEqual(post.call_count, 9)
            prog = p.io.read(r / "progress.json")
            self.assertTrue(prog["complete"])
            self.assertEqual(prog["timely"], 8)
            self.assertEqual(len(table(r / "switches.csv")), 3)
            self.assertEqual(len(table(r / "paired.csv")), 54)
            self.assertEqual(len(table(r / "scores.csv")), 60)
            for file in r.rglob("*.json"):
                self.assertNotIn("unit-test-only", file.read_text(encoding="utf-8"))

    def test_unknown_never_retried(self):
        with (
            TemporaryDirectory() as root,
            patch.dict(os.environ, {"TONGJI_API_KEY": "test"}),
            patch.object(p.io, "query", side_effect=KeyboardInterrupt) as post,
            redirect_stdout(io.StringIO()),
        ):
            args = ["--out", root, "--live", "--max-calls", "1"]
            with self.assertRaises(KeyboardInterrupt):
                p.main(args)
            p.main(args)
            self.assertEqual(post.call_count, 1)
            self.assertEqual(p.io.read(Path(root) / "progress.json")["unknown"], 1)
