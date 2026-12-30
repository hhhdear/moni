import csv
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import final_llm as f


class FinalPilot(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "pilot"
        self.args = ["--out", str(self.out)]
        for ctx in (
            patch.dict(os.environ, {"TONGJI_API_KEY": "test-secret-key"}),
            redirect_stdout(StringIO()),
        ):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def rows(self, name):
        with (self.out / name).open(encoding="utf-8-sig") as h:
            return list(csv.DictReader(h))

    @staticmethod
    def answer(body, count, timeout, parse, invalid):
        data = json.loads(body["messages"][1]["content"])
        assert set(data) == {"slot", "options"}
        assert count == len(data["options"])
        assert "actual" not in json.dumps(data)
        effort = body["reasoning_effort"]
        if effort == "max":
            return [], {"status": "truncated", "seconds": 8, "total_tokens": 11}
        return parse([data["options"][1]["id"]], count), {
            "status": "ok",
            "seconds": 10 if effort == "low" else 11,
            "total_tokens": 5,
        }

    def live(self, n=45):
        f.main(self.args + ["--live", "--max-calls", str(n)])

    def test_offline(self):
        with patch.object(f.io, "query") as q:
            f.main(self.args)
            q.assert_not_called()
            self.assertFalse(self.out.exists())
        self.assertEqual(len(f.schedule()), 15)
        for raw in [[True], [1, 2], ["1"], 1, [3], []]:
            self.assertFalse(f.parse_role(raw, [1, 2]))

    def test_budget_and_scores(self):
        with patch.object(f.io, "query", side_effect=self.answer) as q:
            self.live(2)
            self.live(2)
            self.assertEqual(q.call_count, 2)
            self.live()
            self.live()
            f.main(self.args)
            self.assertEqual(q.call_count, 45)
        self.assertEqual(len(self.rows("paired.csv")), 105)
        self.assertEqual(len(self.rows("requests.csv")), 45)
        summary = {r["method"]: r for r in self.rows("summary.csv")}
        self.assertEqual(summary["low"]["timely"], "15")
        self.assertEqual(summary["high"]["fallback"], "15")
        self.assertEqual(summary["max"]["fallback"], "15")
        self.assertEqual(summary["adaptive"]["calls"], "9")
        self.assertEqual(
            summary["high"]["lost_boat_s"], summary["Repeat"]["lost_boat_s"]
        )
        for path in self.out.iterdir():
            self.assertNotIn("test-secret-key", path.read_text(encoding="utf8"))

    def test_interrupt(self):
        with (
            patch.object(f.io, "query", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.live()
        with patch.object(f.io, "query", side_effect=self.answer) as q:
            self.live(3)
            self.assertEqual(q.call_count, 2)
        progress = f.io.read(self.out / "progress.json")
        self.assertEqual(progress["unknown"], 1)
        self.assertFalse(progress["complete"])
        self.assertEqual(progress["paired_snapshots"], 1)

    def test_http_pause(self):
        with patch.object(
            f.io, "query", return_value=([], {"status": "http_429", "seconds": 1})
        ) as q:
            self.live()
            self.assertEqual(q.call_count, 1)
