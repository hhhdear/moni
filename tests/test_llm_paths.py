"""Synthetic replies only. No model credentials or checkpoints required."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import s11_llm_paths as exp


class PathTest(unittest.TestCase):
    def setUp(self):
        c = exp.config()
        c["slots"] = 12
        c["planner"]["horizon"] = 5
        self.w = exp.World(
            c, exp.Trace(c, "S11", 807, True), online_kind="cfppo", balance=True
        )
        self.p = exp.Planner.for_executor(None, "A6-H1")

    def test_path_encoding(self):
        good = [[1, 10, 3], [8, 2, 1]]
        bad = [
            [[True, 1, 1]],
            [[1, 1, 0]],
            [[1, 2, 50], [1, 2, 11]],
            [[9, 1, 1]],
            [[2, 11, 1]],
            [],
            [1, 2],
            {},
        ]
        for x in bad:
            self.assertEqual(exp.parse_paths([x, good, good], 8), [good])

    def test_delay_and_rejection(self):
        snap = self.w, self.p
        base = exp.finish(snap, [], [])[1]
        self.assertEqual(exp.execute(snap, [], [], 5, base)[1]["decision"], "late")
        with patch.object(exp, "rank", return_value=([[3, 1, 2]], [])):
            rows, info = exp.execute(snap, [], [[[3, 1, 2]]], 2, base)
        self.assertEqual(rows[:2], base[:2])
        self.assertEqual(json.loads(rows[2]["action"])[2], 1)
        self.assertEqual(info["executed"], 2)
        self.assertEqual(len(rows), 12)
        self.assertEqual(self.w.slot, 1)

    def test_forecast_has_no_future_observations(self):
        snap = self.w, self.p
        path = [[[3, 1, 2]], [[4, 2, 6]]]
        before = exp.rank(snap, path, 6)
        prompt = exp.message(self.w)
        self.w.trace.wave[1:] = 9
        self.w.trace.outage[1:] = True
        self.w.trace.boats[1:] *= 0.3
        self.assertEqual(before, exp.rank(snap, path, 6))
        self.assertEqual(before[1][-1]["stop"], "insufficient_time")
        self.assertEqual(prompt, exp.message(self.w))
        _, steps, reason = exp.advance(self.w, self.p, path[0], 6)
        self.assertEqual((steps, reason), (1, "state_changed"))

    def test_budget_and_cache(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            exp.main(["--live", "--reflect", "--max-calls", "11"])
        with tempfile.TemporaryDirectory() as tmp:
            a = SimpleNamespace(
                model="test",
                live=True,
                max_tokens=10,
                timeout=5,
                max_calls=1,
                out=Path(tmp),
            )
            dest = a.out / "1"
            dest.mkdir()
            with patch.object(
                exp, "query", return_value=([], {"status": "truncated", "seconds": 1})
            ) as mock:
                result = exp.ask(a, dest, "low", "low", [])
                self.assertEqual(exp.ask(a, dest, "low", "low", []), result)
                with self.assertRaises(RuntimeError):
                    exp.ask(a, dest, "max", "max", [])
                mock.assert_called_once()

    def test_response_format_and_effort(self):
        path = [[[1, 1, 3]]]
        data = {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"plans": path})},
                }
            ],
            "usage": {"completion_tokens_details": {"reasoning_tokens": 15}},
        }
        with (
            patch.dict(os.environ, {"TONGJI_API_KEY": "dummy"}),
            patch("s11_effort_pilot.request.build_opener") as opener,
        ):
            opener.return_value.open.return_value = io.BytesIO(
                json.dumps(data).encode()
            )
            plans, meta = exp.query(
                {"reasoning_effort": "max"}, 8, 5, parse=exp.parse_paths
            )
            self.assertEqual(plans, path)
            self.assertEqual(meta["reasoning_tokens"], 15)
            self.assertEqual(
                json.loads(opener.return_value.open.call_args.args[0].data)[
                    "reasoning_effort"
                ],
                "max",
            )
