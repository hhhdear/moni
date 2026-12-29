import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import s11_strategy as st


class StrategyTests(unittest.TestCase):
    def test_weights(self):
        for bad in (
            None,
            [1, 1],
            [-1, 1, 1],
            [True, 0, 0],
            [float("nan"), 0, 1],
            [0.1, 0.1, 0.1],
            [[1, 2, 3]],
        ):
            self.assertEqual(st.parse_strategy(bad, 3), [])
        self.assertAlmostEqual(sum(st.parse_strategy([0.2, 0.3, 0.499], 3)), 1)

    def test_delay(self):
        s = np.zeros(6)
        self.assertEqual(st.fusion(600, 600, s, s, True), 0)
        self.assertEqual(st.fusion(-1, 600, s, s, False), 0)
        self.assertLess(
            st.fusion(5, 600, s, s + 1, True), st.fusion(5, 600, s, s, True)
        )
        self.assertLess(st.fusion(60, 600, s, s, True), st.fusion(5, 600, s, s, True))
        self.assertEqual(st.effort(s), "high")
        self.assertEqual(st.effort(np.ones(6)), "local")

    def test_heads(self):
        with torch.random.fork_rng():
            torch.manual_seed(11)
            heads = st.Heads(4)
            x = torch.randn(9, 6)
            base = SimpleNamespace(actor=torch.nn.Linear(6, 1))
            for kind in st.METHODS:
                ctrl = st.Guided(base, heads, kind, [0, 1, 0])
                self.assertTrue(torch.equal(ctrl.actor(x), base.actor(x)))
                ctrl.beta = 1
                one = ctrl.actor(x).softmax(0)
                ctrl.z = torch.tensor([[1.0, 0, 0]])
                self.assertFalse(torch.allclose(one, ctrl.actor(x).softmax(0)))
            if kind == "hyper":
                one[0].backward()
                self.assertGreater(
                    float(heads.generator[-1].weight.grad.abs().sum()), 0
                )

    def test_cache(self):
        with (
            TemporaryDirectory() as tmp,
            patch.object(st, "request_body", return_value={"model": "example"}),
            patch.object(
                st.sim,
                "query",
                return_value=([0.2, 0.3, 0.5], {"status": "ok", "seconds": 10}),
            ) as query,
        ):
            args = SimpleNamespace(out=Path(tmp), timeout=2, live=False)
            self.assertIsNone(st.ask(args, 1, None, "low", [3]))
            args.live = True
            cap = [1]
            r = st.ask(args, 1, None, "low", cap)
            self.assertEqual(st.ask(args, 1, None, "low", cap), r)
            self.assertIsNone(st.ask(args, 1, None, "high", cap))
            (args.out / "1_high.reserved").touch()
            self.assertEqual(
                st.ask(args, 1, None, "high", [1])["meta"]["status"], "unknown"
            )
            query.assert_called_once()

    def test_request(self):
        c = st.sim.config()
        w = st.world(c, 1001)
        a = SimpleNamespace(ttl=600, model="example", max_tokens=8192)
        body = st.request_body(a, (w, None, []), "low")
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertNotIn("action_dxyz", body["messages"][1]["content"])

    def test_paired_calls_and_controls(self):
        import csv
        import os

        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, TONGJI_API_KEY="dummy"),
            patch.object(
                st.sim,
                "query",
                return_value=([0.2, 0.7, 0.1], {"status": "ok", "seconds": 17}),
            ) as query,
            patch.object(st, "fit", return_value=(st.Heads(4), 0)),
            patch.object(
                st.sim, "load_model", return_value={"seed": 11, "episodes": 8}
            ),
        ):
            root = Path(tmp)
            (root / "cfppo.pt").touch()
            args = [
                "--models",
                tmp,
                "--out",
                str(root / "out"),
                "--seeds",
                "1001",
                "--live",
                "--max-calls",
                "1",
            ]
            w = st.world(st.sim.config(), 1001)
            row = {"action": "[]", "met": 0, "lost": 0}
            totals = {"met_boat_s": 0, "lost_boat_s": 0, "energy_kj": 1}
            with (
                patch.object(st, "snapshot", return_value=(w, None, [])),
                patch.object(st.sim, "finish", return_value=(None, [row])),
                patch.object(st.sim, "totals", return_value=totals),
                patch.object(st, "play", return_value=([row], 0.5)),
            ):
                st.main(args)
            query.assert_called_once()
            with (root / "out" / "paired.csv").open(encoding="utf-8-sig") as f:
                data = list(csv.DictReader(f))
            live = [r for r in data if r["source"] == "low"]
            self.assertEqual(len(live), 4)
            self.assertTrue(
                all(
                    r["versus"] == "low_matched_rule" and r["seconds"] == "17"
                    for r in live
                )
            )
