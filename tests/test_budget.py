import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import s11_budget as b
from s11_budget_replay import aggregate


class Budget(unittest.TestCase):
    def test_controls(self):
        for s, msgs in b.prompts().items():
            for l in b.LEVELS:
                orig = b.read(b.SOURCE / str(s) / (l + ".json"))["body"]
                for g, target in b.SOFT.items():
                    req = b.payload(msgs, b.MODEL, g, l, 32768)
                    if target:
                        suffix = f"\nTarget at most {target} reasoning tokens before returning the JSON."
                        self.assertTrue(req["messages"][0]["content"].endswith(suffix))
                        req["messages"][0]["content"] = req["messages"][0][
                            "content"
                        ].removesuffix(suffix)
                    if g == "B1":
                        self.assertNotIn("max_tokens", req)
                    else:
                        self.assertEqual(
                            req["max_tokens"], 8192 if g == "B0" else 32768
                        )
                    req["max_tokens"] = 8192
                    self.assertEqual(orig, req)

    def test_resume(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, TONGJI_API_KEY="mock-secret"),
            patch.object(
                b,
                "query",
                return_value=(
                    [[[1, 9, 1]]],
                    {"status": "ok", "seconds": 5, "reasoning_tokens": 1200},
                ),
            ) as q,
        ):
            root = Path(tmp)
            args = [
                "--seeds",
                "1001",
                "--levels",
                "low",
                "--live",
                "--out",
                tmp,
                "--interval",
                "0",
                "--max-calls",
            ]
            b.main(args + ["2"])
            jobs = b.schedule(b.read(root / "settings.json"))
            self.assertEqual(len(set(jobs)), 7)
            b.filename(root, jobs[-1]).with_suffix(".reserved").touch()
            b.main(args + ["3"])
            self.assertEqual(q.call_count, 2)
            b.main(args + ["7"])
            b.main(args + ["7"])
            self.assertEqual(q.call_count, 6)
            self.assertIn(
                "unknown", (root / "requests.csv").read_text(encoding="utf-8-sig")
            )
            for path in root.rglob("*"):
                if path.is_file():
                    self.assertNotIn(b"mock-secret", path.read_bytes())
            with self.assertRaises(SystemExit):
                b.main(args + ["7", "--large", "16384"])

    def test_failure(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, TONGJI_API_KEY="dummy"),
            patch.object(
                b, "query", return_value=([], {"status": "http_400", "seconds": 1})
            ) as q,
        ):
            with self.assertRaises(SystemExit):
                b.main(["--live", "--out", tmp, "--max-calls", "10"])
            q.assert_called_once()
            self.assertIn(
                "http_400", (Path(tmp) / "requests.csv").read_text(encoding="utf-8-sig")
            )

    def test_rates(self):
        body = b.payload([], b.MODEL, "B2", "low", 32768)
        rows = []
        for status, tokens in [("ok", 700), ("truncated", 32768), ("timeout", None)]:
            rows.append(
                b.item(
                    (1, 1001, "B3", "low"),
                    body,
                    {
                        "request_sha": b.digest(body),
                        "start": None,
                        "meta": {"status": status, "reasoning_tokens": tokens},
                        "paths": [[[1, 9, 1]]] if status == "ok" else [],
                    },
                )
            )
        stats = b.summarize(rows)[0]
        self.assertEqual(stats["soft_rate"], 0.5)
        self.assertEqual(stats["ok_soft_rate"], 1)
        self.assertEqual(stats["reasoning_n"], 2)
        vals = {
            "screen": "multi",
            "accepted": 0,
            "met_pct": 80,
            "lost_boat_s": 0,
            "blackout_s": 0,
            "mean_fill": 1,
            "energy_kj": 0,
            "delta_met": 0,
            "delta_lost": 0,
            "screen_and_replay_s": 1,
        }
        self.assertIsNone(
            aggregate([dict(r, **vals) for r in rows])[0]["delta_met_per_1k_tokens"]
        )
